"""Position optical and mechanical bodies in the bench frame."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, cast

from .. import mechanics
from ..geometry import Frame
from ..parts import catalog, vendor
from ..scene import Element, Scene, SceneError
from . import objectives
from .cad_hardware import (
    _ADJUSTABLE,
    _convex_solid,
    _drilled_box,
    _jacket_solid,
    _mount_model,
    _piece,
    _plug,
    _turned_profile,
    cell_body,
    part_body,
    seat_radial_screw,
    seated_mount,
)
from .cad_optics import _optic_reach, _spline_bounds, _wrap, optic_solid
from .primitives import _THIN

_COLORS = {"lens": (0.62, 0.83, 1.0, 0.45), "prism": (0.62, 0.83, 1.0, 0.45), "mirror": (0.85, 0.87, 0.89, 1.0), "beamsplitter": (0.7, 0.55, 1.0, 0.5),
           "detector": (0.18, 0.62, 0.38, 1.0), "block": (0.14, 0.15, 0.18, 1.0), "ideal_lens": (1.0, 0.82, 0.48, 0.45), "post": (0.73, 0.75, 0.8, 1.0),
           "polarizer": (0.25, 0.27, 0.32, 0.8), "waveplate": (0.8, 0.9, 0.7, 0.5), "faraday_rotator": (0.55, 0.2, 0.15, 1.0),
           "table": (0.29, 0.31, 0.36, 1.0), "laser": (0.17, 0.23, 0.33, 1.0)}
_COLORS["aom"] = (0.75, 0.7, 0.35, 1.0)
_COLORS.update(fiber_cable=(1., .79, .02, 1.), fiber_plug=(.5, .53, .57, 1.))
_HARDWARE_COLOR = (0.23, 0.25, 0.29, 1.0)


@dataclass
class Body:
    owner: str  # element name, or 'table'
    role: str  # optic | mount | post | post_holder | base | table
    part: str | None
    kind: str  # colour key
    solid: Any  # a build123d shape
    source: str = "model"  # model | vendor
    piece: str | None = None  # 'front' or 'back' plate of a kinematic mount whose optic is tilted, or another piece
    number: int = 0  # which of several bodies alike (shapes.Shape.number); with the rest, its identity (`instance`)

# ---------------------------------------------------------------- assembly


@dataclass
class _Item:
    """A body before it is built: whose it is, a box that surely contains it, and how to make it."""
    owner: str
    role: str
    part: str | None
    kind: str
    source: str
    bounds: mechanics.Shape | None  # upright box around the body, for a cheap first collision pass; None for the table
    make: Callable[..., Any]  # called without arguments; the lambdas bind theirs as defaults
    piece: str | None = None
    number: int = 0  # see Body
    optic: Element | None = None

    @cached_property
    def refined_bounds(self) -> mechanics.Shape | None:
        return _spline_bounds(self.optic) if self.optic is not None else None


def _may_overlap(a: _Item, b: _Item | mechanics.Shape) -> bool:
    """Only fit spline profiles for pairs that pass the inexpensive envelope check."""
    first = cast(mechanics.Shape, a.bounds)
    second = cast(mechanics.Shape, b.bounds) if isinstance(b, _Item) else b
    left = a.refined_bounds
    right = b.refined_bounds if isinstance(b, _Item) else None
    if left is None and right is None:
        return True
    return mechanics._collide(left or first, right or second)


def _optic_bounds(el: Element) -> mechanics.Shape:
    """An upright box enclosing the complete solid, before importing the CAD kernel."""
    first, last = el.surfaces[0], el.surfaces[-1]
    if el.type == "detector" and first.aperture is not None:
        # A rectangular chip rests on its edges. Its circumscribed circle would enter the cage jaws.
        ap = first.aperture
        w, h = ap.size if ap.shape in ("rectangle", "ellipse") else (ap.radius, ap.radius)
        return mechanics.upright(mechanics.rear_box(el.name, Frame.from_surface(first), (2 * w, 2 * h),
                                                    _THIN["detector"], side=1, role="optic"))

    # Flat bodies use the same axial span as optic_solid. Aperture cuts only
    # shrink the cylinder. Keep the loose bound where optic_envelope rounds
    # a nearly vertical axis's yaw to zero.
    if el.type in ("ideal_lens", "block", *mechanics.PLATES, *mechanics.CENTRED):
        use_envelope = not (0 < math.hypot(*el.axis[:2]) <= 1e-9) and not any(s.curvature for s in el.surfaces)
    else:
        use_envelope = el.type in ("prism", "lens", "mirror", "beamsplitter", "detector")

    # A spherical cap reaches its axial extrema at the vertex and rim. The primitive
    # envelope includes both, but a sampled rim cannot bound a spline between samples.
    if (not use_envelope
            or (el.edge is not None and any(el.edge.edge_slope))
            or (el.type == "lens" and el.edge is None)
            or any(s.cylinder or s.curvature_y is not None or s.conic or s.asphere for s in (first, last))):
        size = 2 * _optic_reach(el)
        return mechanics.Shape(el.name, "optic", el.part, el.position, (size, size, size), 0.0)

    bounds = mechanics.optic_envelope(el)
    assert bounds is not None  # monitors have no solid
    return bounds


def _vendor_bounds(s: mechanics.Shape, yaw: float, ring_end: float | None = None) -> mechanics.Shape:
    """The upright box around a placed vendor body (or the plate of it a piece keeps), from its extent in the part
    frame."""
    assert s.part is not None  # only a catalog part has a vendor body
    lo, hi = (list(v) for v in vendor.extent(catalog.load_part(s.part)))
    if ring_end is not None:
        hi[0] = max(hi[0], ring_end)
    if s.piece == "front":
        lo[0] = max(lo[0], s.split)
    elif s.piece == "back":
        hi[0] = min(hi[0], s.split)
    mid = [(lo[i] + hi[i]) / 2 for i in range(3)]
    axes = mechanics.frame(mechanics.Shape(s.owner, s.role, s.part, s.anchor, (0, 0, 0), yaw, pitch=s.pitch))
    centre = cast(tuple[float, float, float], tuple(s.anchor[i] + sum(mid[k] * axes[k][i] for k in range(3)) for i in range(3)))
    size = cast(tuple[float, float, float], tuple(hi[i] - lo[i] for i in range(3)))
    return mechanics.upright(mechanics.Shape(s.owner, s.role, s.part, centre, size, yaw, pitch=s.pitch))


def _items(scene: Scene, table_holes: bool = True, use_vendor: bool = True, built: dict | None = None,
           *, raw_convex: bool = False) -> list[_Item]:
    # One template per part within this assembly. Placement returns a new
    # shape so STEP labels, colours and instance transforms are independent.
    templates = {}

    radii = {el.name: el.outer_radius for el in scene.elements if el.type == "lens"}

    def template(record, source, face, radius):
        key = record["part_number"], source, face, radius
        if key not in templates:
            local = part_body(record, source == "vendor")[0]
            if face is not None:
                local = seated_mount(local, record["mechanical"], face, vendor_body=source == "vendor")
            if radius is not None:
                local = seat_radial_screw(local, record["mechanical"], radius)
            templates[key] = local
        return templates[key]

    def placed(s, yaw, local):
        import build123d as bd

        if getattr(s, "pitch", 0.0):  # turned out of the table plane: the part frame's x and z axes in the world
            ex, _, ez = mechanics.frame(s)
            return bd.Plane(origin=s.anchor, x_dir=ex, z_dir=ez).location * _piece(s, local)
        return bd.Pos(*s.anchor) * bd.Rot(0, 0, math.degrees(yaw)) * (_piece(s, local) if hasattr(s, "piece") else local)

    def box(s):
        shape = (_drilled_box(s, mech["shapes"]) if s.bore_radius or s.role == "cage_clamp"
                 else _convex_solid(s))
        return shape if raw_convex else _wrap(shape)

    mech = mechanics.build(scene) if built is None else built
    from ..scene.fiber_ports import hardware_scene

    scene = hardware_scene(scene)
    items = []
    threaded = set()

    def axial_body(record, source, origin, x, z):
        import build123d as bd

        return bd.Plane(origin=origin, x_dir=x, z_dir=z).location * part_body(record, source == "vendor")[0]

    def barrel(el, record, source):
        from ..scene.values import _offset

        m = record["mechanical"]
        center = objectives.shoulder(el) + (m["shoulder_to_nose"] - m["thread_length"])/2
        return axial_body(record, source, _offset(el.position, el.axis, center), el.surfaces[0].frame[0], el.axis)

    def fc_body(el, record, source):
        import build123d as bd

        plane = bd.Plane(origin=el.position, x_dir=el.axis, z_dir=el.surfaces[0].frame[1])
        return plane.location * part_body(record, source == "vendor")[0]

    for el in scene.elements:
        if el.type == "lens" and el.part and "cell_thread" in catalog.load_part(el.part)["mechanical"]:
            record = catalog.load_part(el.part)
            if "cell" not in record["mechanical"]:
                raise SceneError(f"{el.part}: CAD requires the mounted cell geometry. This part models glass only.")
            from ..parts import audit

            if audit.lens_tier(record) != "cell":
                raise SceneError(f"{el.part}: stale cell evidence")
            if el.mount:
                threaded.add(el.name)
            assembly = vendor.cell_record(record)
            source = "vendor" if use_vendor and vendor.has_body(assembly) else "model"
            path = vendor.step_path(assembly)
            if source == "vendor" and path and vendor.file_sha256(path) != record["source"]["step_sha256"]:
                raise SceneError(f"{el.part}: cell STEP revision changed")
            bounds = mechanics.optic_envelope(el)
            assert bounds is not None
            items.append(_Item(el.name, "optic", el.part, "lens", source, bounds,
                               lambda el=el, rec=assembly, src=source: cell_body(el, rec, src == "vendor")))
            continue
        if objectives.is_objective(el):
            assert el.part is not None
            record = vendor.barrel_record(catalog.load_part(el.part))
            source = "vendor" if use_vendor and vendor.has_body(record) else "model"
            if el.mount:
                threaded.add(el.name)
            bounds = mechanics.optic_envelope(el)
            assert bounds is not None
            items.append(_Item(el.name, "optic", el.part, "objective", source, bounds,
                               lambda el=el, rec=record, src=source: barrel(el, rec, src)))
            continue
        if el.type == "detector" and el.part and catalog.load_part(el.part)["kind"] == "fiber_mount":
            record = catalog.load_part(el.part)
            source = "vendor" if use_vendor and vendor.has_body(record) else "model"
            threaded.add(el.name)
            items.append(_Item(el.name, "optic", el.part, "detector", source, _optic_bounds(el),
                               lambda el=el, rec=record, src=source: fc_body(el, rec, src)))
            continue
        if el.type == "monitor":  # a plane in the beam, not a thing on the table
            continue
        bounds = _optic_bounds(el)
        items.append(_Item(el.name, "optic", el.part, el.type, "model", bounds,
                           lambda el=el: optic_solid(el, raw=raw_convex), optic=el))
    for s in mech["shapes"]:
        if s.role == "lens_cell":  # already included with the glass
            continue
        if s.part is None:  # generic placeholder, such as a laser box: the shape is the body (turned with its source
            # where it is pitched: the first pass takes the upright box around it)
            items.append(_Item(s.owner, s.role, None, s.role, "model", mechanics.upright(s), lambda s=s: box(s), s.piece,
                               s.number))
            continue
        if s.role in _ADJUSTABLE:  # a piece of an adjustable mount: its own box and bore
            items.append(_Item(s.owner, s.role, s.part, s.role, "model", mechanics.upright(s), lambda s=s: box(s),
                               s.piece, s.number))
            continue
        record = catalog.load_part(s.part)
        if record["mechanical"].get("style") == "clamp":  # its arms open to the optic: each piece is its box
            items.append(_Item(s.owner, s.role, s.part, s.role, "model", mechanics.upright(s), lambda s=s: box(s),
                               s.piece, s.number))
            continue
        yaw = s.yaw if s.role not in ("post", "adapter") else 0.0
        housing = record["kind"] not in catalog.OPTIC_KINDS or "axis_height" in record["mechanical"]  # hardware, or a camera body
        source = "vendor" if use_vendor and housing and vendor.has_body(record) else "model"
        if s.role in ("objective_adapter", "cell_adapter"):
            axis, transverse, _ = mechanics.frame(s)
            items.append(_Item(s.owner, s.role, s.part, s.role, source, mechanics.upright(s),
                               lambda rec=record, src=source, origin=s.anchor, x=transverse, z=axis:
                               axial_body(rec, src, origin, x, z)))
            continue
        if s.role == "fiber_plug":
            def plug_body(s=s, yaw=yaw, rec=record, src=source):
                key = rec["part_number"], src
                if key not in templates:
                    templates[key] = _plug(rec, src == "vendor")
                return placed(s, yaw, templates[key])

            items.append(_Item(s.owner, s.role, s.part, s.role, source, mechanics.upright(s), plug_body))
            continue
        if s.role == "fiber_cable":
            # The jacket follows the user's route even with a cached vendor plug.
            radius = record["mechanical"]["jacket_diameter"] / 2
            items.append(_Item(s.owner, s.role, s.part, s.role, "model", mechanics.upright(s),
                               lambda s=s, r=radius: _jacket_solid(s, r), number=s.number))
            continue
        if s.role == "mount" and s.owner in threaded:
            # The threaded adapter replaces the loose retaining ring.
            cell_mount = "cell_fit" in mech["assemblies"].get(s.owner, {})
            def carrier(s=s, yaw=yaw, rec=record, src=source, mounted_cell=cell_mount):
                if src == "vendor":
                    solids = vendor.load_body(rec).solids()
                    if len(solids) != 2:
                        raise ValueError("Expected the threaded carrier and its loose retaining ring")
                    local = max(solids, key=lambda solid: solid.volume)
                else:
                    m = rec["mechanical"]
                    if mounted_cell:
                        import build123d as bd

                        socket = m["cell_socket"]
                        radius = {"SM05": 13.589, "SM1": 26.289, "SM2": 51.689}[socket["thread"]]/2
                        front, stop = socket["front"], socket["seat"]
                        local = _mount_model(dict(m, thickness=2*front, optic_diameter=radius*2))
                        aperture = socket["aperture"]/2
                        lip = _turned_profile([(aperture,-front), (radius,-front), (radius,stop), (aperture,stop)])
                        local += bd.Rot(0,90,0)*lip
                    else:
                        local = _mount_model(dict(m, optic_diameter=m["thread_diameter"]))
                return placed(s, yaw, local)

            bounds = _vendor_bounds(s, yaw) if source == "vendor" else mechanics.upright(s)
            items.append(_Item(s.owner, s.role, s.part, s.role, source, bounds, carrier))
            continue
        # A model fits inside the shape mechanics laid out for it; a vendor body can stick out of it (knobs, screws).
        face = mech["assemblies"].get(s.owner, {}).get("ring_face_x_mm") if s.role == "mount" else None
        radius = radii.get(s.owner) if source == "vendor" and "radial_screw" in record["mechanical"] else None
        end = face + record["mechanical"]["ring_thickness"] if face is not None else None
        if source == "vendor":
            bounds = _vendor_bounds(s, yaw, end)
        elif end is not None and end > record["mechanical"]["thickness"] / 2:
            # Include an exposed end of the ring in the conservative collision shortlist.
            extra = end - record["mechanical"]["thickness"] / 2
            bounds = mechanics.upright(replace(s, size=(s.size[0] + 2*extra, *s.size[1:])))
        else:
            bounds = mechanics.upright(s)
        items.append(_Item(s.owner, s.role, s.part, s.role, source, bounds,
                           lambda s=s, yaw=yaw, record=record, source=source, face=face, radius=radius:
                           placed(s, yaw, template(record, source, face, radius)),
                           s.piece, s.number))
    table = mech["table"]
    if table:
        import types

        record = catalog.load_part(table["part"])
        # without its holes: the simplified board, since a vendor body has them all
        source = "vendor" if use_vendor and table_holes and vendor.has_body(record) else "model"
        at = types.SimpleNamespace(anchor=(*table["corner"], table["top_z"]))
        items.append(_Item("table", "table", table["part"], "table", source, None,
                           lambda: placed(at, 0.0, part_body(record, source == "vendor", table_holes)[0])))
    return items


def build_bodies(scene: Scene, table_holes: bool = True, use_vendor: bool = True) -> list[Body]:
    return [Body(i.owner, i.role, i.part, i.kind, i.make(), i.source, i.piece, i.number) for i in _items(scene, table_holes, use_vendor)]
