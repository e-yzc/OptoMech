"""Solid models: one body per optic and hardware part, STEP export and solid collisions.

Every body is first made in its part frame (parts.audit.FRAMES) and then placed. Hardware uses
the vendor STEP body when it is in the cache (`optomech fetch`) and falls back to a model
built from the catalog dimensions. Optics always use the model, because that is the geometry
the tracer sees. build123d is imported inside the functions: loading OpenCascade takes seconds.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

from .. import mechanics
from .._native import native
from ..parts import catalog, vendor
from ..scene import Scene, SceneError
from .cad_assembly import _COLORS, _HARDWARE_COLOR, _Item, _items, _may_overlap
from .cad_assembly import Body as Body
from .cad_assembly import build_bodies as build_bodies
from .cad_hardware import _ADJUSTABLE, _box_solid, _volume
from .cad_hardware import cell_body as cell_body
from .cad_hardware import mesh as mesh
from .cad_hardware import model_body as model_body
from .cad_hardware import part_body as part_body
from .cad_hardware import seat_radial_screw as seat_radial_screw
from .cad_hardware import seated_mount as seated_mount
from .cad_hardware import vendor_mesh as vendor_mesh
from .cad_optics import _spline_bounds as _spline_bounds
from .cad_optics import _wrap
from .cad_optics import optic_solid as optic_solid
from .primitives import _checked as _checked
from .shapes import describe as _describe

_MATED = mechanics.MATED

# build123d logs at INFO each builder context requested outside a builder (make_face, revolve): noise on stderr
# wherever logging is configured at INFO (the MCP server)
logging.getLogger("build123d").setLevel(logging.WARNING)

MIN_OVERLAP_MM3 = 1.0  # smaller overlaps are touching faces, not collisions


def _label(b: Body) -> str:
    if b.role == "table":
        assert b.part is not None  # the table is always a catalog part
        return b.part
    if b.role == "optic":
        return f"{b.owner} {b.part}" if b.part else b.owner
    piece = (f" {b.piece} plate" if b.piece in ("front", "back") else f" {b.piece}") if b.piece else ""
    number = f" {b.number}" if b.number else ""  # one of several alike: every body its own name
    return f"{b.owner} {mechanics._ROLE_WORDS[b.role]}{number}{piece}" + (f" {b.part}" if b.part else "")


def _freeform(*solids) -> bool:
    import build123d as bd

    kinds = {bd.GeomType.BSPLINE, bd.GeomType.REVOLUTION, bd.GeomType.BEZIER}
    # A small spline patch may be lettering on a threaded adapter. Perturbing
    # such a part invents interference at exactly mating cylindrical faces.
    for solid in solids:
        threshold = None
        for face in solid.faces():
            if face.geom_type not in kinds:
                continue
            if threshold is None:
                threshold = .01 * solid.area
            if face.area >= threshold:
                break
        else:
            return False
    return True


def _boxes_meet(a, b) -> bool:
    p, q = a.bounding_box(), b.bounding_box()
    return all(lo_a < hi_b and lo_b < hi_a for lo_a, hi_a, lo_b, hi_b in zip(p.min, p.max, q.min, q.max))


def _convex_common(a, b) -> tuple[float, float, float]:
    """Volume, horizontal depth and lowest z of the intersection of two OpenCascade solids."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBndLib import BRepBndLib

    common = BRepAlgoAPI_Common(a, b).Shape()
    volume = _volume(common)
    if volume <= 0:
        return 0.0, 0.0, 0.0
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(common, bounds)
    depth = min(bounds.GetXMax() - bounds.GetXMin(), bounds.GetYMax() - bounds.GetYMin())
    return volume, depth, bounds.GetZMin()


def _overlap(a, b) -> tuple[float, float]:
    """Shared volume of two bodies and how deep it is: the smaller horizontal size of the shared
    region. A vendor body can be several solids."""
    from OCP.TopoDS import TopoDS_Solid

    if isinstance(a, TopoDS_Solid) and isinstance(b, TopoDS_Solid):
        volume, depth, _ = _convex_common(a, b)
        return volume, depth
    # Mixed pairs already loaded build123d for the other body.
    a, b = _wrap(a), _wrap(b)
    total, lo, hi = 0.0, [math.inf, math.inf], [-math.inf, -math.inf]
    for sa in a.solids():
        for sb in b.solids():
            common = sa.intersect(sb)
            if not common and _boxes_meet(sa, sb) and _freeform(sa, sb):
                # OpenCascade finds nothing where two spline faces nearly coincide (an asphere against its
                # vendor body). Moved by 1 um they intersect cleanly; the volume changes by under area x 1 um.
                import build123d as bd

                common = sa.intersect(bd.Pos(0, 0, 0.001) * sb)
            for shape in ([] if common is None else (list(common) if isinstance(common, (list, tuple)) else [common])):
                volume = getattr(shape, "volume", 0.0)
                if volume > 0:
                    total += volume
                    box = shape.bounding_box()
                    lo = [min(lo[0], box.min.X), min(lo[1], box.min.Y)]
                    hi = [max(hi[0], box.max.X), max(hi[1], box.max.Y)]
    return total, (min(hi[0] - lo[0], hi[1] - lo[1]) if total > 0 else 0.0)


def _who(i) -> dict:
    """A body in a collision entry: its element, role and part, and its number where several are alike."""
    return {"element": i.owner, "role": i.role, "part": i.part, **({"number": i.number} if i.number else {})}


def _collision(a, b, solid_a, solid_b) -> dict | None:
    volume, depth = _overlap(solid_a, solid_b)
    if volume <= MIN_OVERLAP_MM3:
        return None
    return {"a": _who(a), "b": _who(b),
            "overlap_mm3": round(volume, 1), "depth_mm": round(depth, 2),
            "message": f"T{_describe(a)[1:]} and {_describe(b)} overlap by {volume:.0f} mm3, about {depth:.1f} mm deep."}


def collisions(bodies: list[Body]) -> list[dict]:
    """Overlap between every pair of built bodies that should not touch (see _checked). The table is left out."""
    def extent(solid):
        box = solid.bounding_box()
        return tuple(box.min), tuple(box.max)

    items = [(b, extent(b.solid)) for b in bodies if b.role != "table"]
    found = []
    for i, (a, box_a) in enumerate(items):
        for b, box_b in items[i + 1:]:
            if not _checked(a, b):
                continue
            if any(lo_a > hi_b or lo_b > hi_a for lo_a, hi_a, lo_b, hi_b in zip(*box_a, *box_b)):
                continue
            hit = _collision(a, b, a.solid, b.solid)
            if hit:
                found.append(hit)
    return found


def missing_vendor_bodies(scene: Scene, built: dict | None = None) -> list[str]:
    """The hardware parts of a scene that the collision check would draw from a vendor body, but whose body is not
    in the cache."""
    out = set()
    mech = mechanics.build(scene) if built is None else built
    from ..scene.fiber_ports import hardware_scene

    for el in hardware_scene(scene).elements:
        if el.part and el.type in ("detector", "ideal_lens"):
            record = vendor.barrel_record(catalog.load_part(el.part))
            if record["kind"] in ("fiber_mount", "objective") and not vendor.has_body(record):
                out.add(el.part)
    for s in mech["shapes"]:
        if s.part is None or s.role in _ADJUSTABLE:  # an adjustable mount's pieces are their boxes
            continue
        record = catalog.load_part(s.part)
        housing = record["kind"] not in catalog.OPTIC_KINDS or "axis_height" in record["mechanical"]
        clamp = record["mechanical"].get("style") == "clamp"  # drawn as its boxes, which open to the optic
        if housing and not clamp and not vendor.has_body(record) and not record["source"].get("synthetic"):  # a generated part's model is its body
            out.add(s.part)
    return sorted(out)


def scene_collisions(scene: Scene, use_vendor: bool = True, items: list[_Item] | None = None, solids: dict | None = None,
                     strict: bool = False, *, built: dict | None = None) -> dict:
    """The collision check of the report, the viewer and the STEP export.

    Bodies are compared as solids: vendor bodies where they are cached, models from the catalog dimensions
    otherwise. With strict, a check asked to use vendor bodies refuses (CatalogError) rather than fall back to a
    model for a part whose body is not cached, so its verdict does not depend on what this machine has fetched. Every pair is checked except parts of one element that are made to touch (_MATED), and every
    body is checked against the breadboard, taken as a plain slab: what stands on it touches, what reaches
    into it collides. A box around each body rules out most pairs first, so a layout with room between its
    parts never loads the CAD kernel.
    """
    if built is None and (items is None or (use_vendor and strict)):
        built = mechanics.build(scene)
    if use_vendor and strict:
        missing = missing_vendor_bodies(scene, built)
        if missing:
            raise catalog.CatalogError(
                f"the collision check was asked to use vendor bodies, but these parts have none cached: "
                f"{', '.join(missing)}. Run 'optomech fetch --scene <scene>' first, or check against the models "
                "(the default with CAD installed)")
    if items is None:
        # Keep public and caller-owned caches uniform for STEP export.
        items = _items(scene, False, use_vendor, built, raw_convex=solids is None)
    items = [i for i in items if i.bounds is not None]
    solids = {} if solids is None else solids

    def solid(i: _Item):
        key = mechanics.instance(i)  # (element, role, plate), and the number of one of several alike
        if key not in solids:
            solids[key] = i.make()
        return solids[key]

    found = []
    schedule = native.CollisionSchedule(items)
    for n, a in enumerate(items):
        for j in schedule.following(n):
            b = items[j]
            if _may_overlap(a, b):
                hit = _collision(a, b, solid(a), solid(b))
                if hit:
                    found.append(hit)
    found += _table_collisions(scene, items, solid, schedule)
    hardware = [i for i in items if i.part and i.role != "fiber_cable"
                and (i.role != "optic" or catalog.load_part(i.part)["kind"] in ("fiber_mount", "objective"))]
    return {"collisions": found,
            "bodies": {"vendor": sum(i.source == "vendor" for i in hardware), "modelled": sum(i.source == "model" for i in hardware),
                       "modelled_parts": sorted({i.part for i in hardware if i.source == "model"})}}


def _table_collisions(scene: Scene, items: list[_Item], solid, schedule) -> list[dict]:
    t = mechanics.table_geometry(scene)
    slab = mechanics.table_slab({"table": t})
    if slab is None or t is None:
        return []
    found = []
    slab_solid = None
    for index in schedule.against(slab):
        i = items[index]
        if not _may_overlap(i, slab):
            continue
        from OCP.TopoDS import TopoDS_Solid

        body = solid(i)
        if slab_solid is None:
            slab_solid = _box_solid(slab)
        if isinstance(body, TopoDS_Solid):
            volume, _, bottom = _convex_common(body, slab_solid)
        else:
            import build123d as bd

            common = body.intersect(bd.Solid(slab_solid))
            shapes = [] if common is None else (list(common) if isinstance(common, (list, tuple)) else [common])
            volume = sum(getattr(c, "volume", 0.0) for c in shapes)
            bottom = min((c.bounding_box().min.Z for c in shapes if getattr(c, "volume", 0.0) > 0), default=0.0)
        if volume <= MIN_OVERLAP_MM3:
            continue
        depth = t["top_z"] - bottom
        found.append({"a": _who(i),
                      "b": {"element": "table", "role": "table", "part": t["part"]},
                      "overlap_mm3": round(volume, 1), "depth_mm": round(depth, 2),
                      "message": f"T{_describe(i)[1:]} reaches {depth:.1f} mm into the breadboard ({t['part']}), "
                                 f"{volume:.0f} mm3. Raise it or lower what it stands on."})
    return found


def export_step(scene: Scene, path: str | Path, table_holes: bool = True, use_vendor: bool = True) -> dict:
    """Write the whole setup as one STEP assembly with a named body per part."""
    path = Path(path)
    if path.suffix.lower() not in (".step", ".stp"):
        raise SceneError(f"'output_path' must end in .step or .stp, got {str(path)!r}")
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        raise SceneError(f"choose a separate STEP output file. {path} is a link")
    import build123d as bd

    items = _items(scene, table_holes, use_vendor)
    bodies = [Body(i.owner, i.role, i.part, i.kind, i.make(), i.source, i.piece, i.number) for i in items]
    children, rows = [], []
    for b in bodies:
        label = _label(b)
        solids = list(b.solid.solids())
        if b.source == "vendor":  # keep the vendor's own solids and colours, grouped under one name
            child = bd.Compound(label=label, children=solids)
        else:
            child = b.solid
            child.label = label
            child.color = bd.Color(*_COLORS.get(b.kind, _HARDWARE_COLOR))
        children.append(child)
        rows.append({"name": label, "source": b.source, "volume_mm3": round(sum(s.volume for s in solids), 1)})
    if not bd.export_step(bd.Compound(label=scene.name, children=children), str(path)):
        raise RuntimeError(f"could not write the STEP file to {path}")
    hits = scene_collisions(scene, use_vendor, items, {mechanics.instance(b): b.solid for b in bodies})["collisions"]
    missing = sorted({b.part for b in bodies if b.source == "model" and b.part and b.role != "fiber_cable"
                      and (b.role != "optic" or catalog.load_part(b.part)["kind"] in ("fiber_mount", "objective"))})
    return {
        "step": str(path),
        "bodies": rows,
        "collisions": hits,
        "diagnostics": [h["message"] for h in hits],
        "modelled_hardware": missing,
        "note": "Optics are built from the catalog prescription. Hardware uses the vendor STEP body when it is cached "
                "(optomech fetch); parts listed under modelled_hardware fell back to a simplified model. "
                "Cable jackets follow the specified route. Only the installed end is included.",
    }
