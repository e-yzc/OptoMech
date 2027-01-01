"""Solid models: one body per optic and hardware part, STEP export and solid collisions.

Every body is first made in its part frame (parts.audit.FRAMES) and then placed. Hardware uses
the vendor STEP body when it is in the cache (`optomech fetch`) and falls back to a model
built from the catalog dimensions. Optics always use the model, because that is the geometry
the tracer sees. build123d is imported inside the functions: loading OpenCascade takes seconds.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, cast

from .. import mechanics
from .._native import native
from ..geometry import Frame
from ..parts import catalog, vendor
from ..scene import Element, Scene, SceneError, Surface, _build_element, sag, surface_sag
from . import objectives
from .fiber import Bend
from .primitives import _MIRROR_THICKNESS, _THIN
from .primitives import _checked as _checked
from .shapes import describe as _describe

_MATED = mechanics.MATED

# build123d logs at INFO each builder context requested outside a builder (make_face, revolve): noise on stderr
# wherever logging is configured at INFO (the MCP server)
logging.getLogger("build123d").setLevel(logging.WARNING)

MIN_OVERLAP_MM3 = 1.0  # smaller overlaps are touching faces, not collisions
_STEM_WIDTH = 14.0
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


# ---------------------------------------------------------------- optics (part frame: z is the axis)


def _cap_points(a: float, z0: float, surface: Surface, outward: bool):
    radii = (a * i / 16 for i in (range(17) if outward else range(16, -1, -1)))
    return [(r, 0.0, z0 + surface_sag(surface, r)) for r in radii]


def _cap_curve(points):
    """Use the same non-periodic interpolation as build123d.Spline for both bounds and solid."""
    try:
        from OCP.collections import HArray1_gp_Pnt
        from OCP.GeomAPI import GeomAPI_Interpolate
        from OCP.gp import gp_Pnt

        array = HArray1_gp_Pnt(1, len(points))
        for i, point in enumerate(points, 1):
            array.SetValue(i, gp_Pnt(*point))
        fit = GeomAPI_Interpolate(array, False, 1e-6)
        fit.Perform()
        return fit.Curve() if fit.IsDone() else None
    except Exception:  # Optional kernel or interpolation unavailable. Defer to build123d.
        return None


def _spline_bounds(el: Element) -> mechanics.Shape | None:
    """Enclose the revolved cap profiles, including overshoot between interpolation points."""
    if (el.type not in ("lens", "mirror") or el.footprint is not None or el.cube_side is not None
            or (el.edge is not None and any(el.edge.edge_slope))
            or any(s.cylinder or s.curvature_y is not None for s in el.surfaces)):
        return None
    first, last = el.surfaces[0], el.surfaces[-1]
    if not (first.conic or first.asphere or (el.type == "lens" and (last.conic or last.asphere))):
        return None
    caps: tuple[tuple[float, Surface | None], ...]
    if el.type == "lens":
        half = math.dist(first.origin, last.origin) / 2
        caps = ((-half, first), (half, last))
    else:
        caps = ((-mechanics.optic_thickness(el, _MIRROR_THICKNESS), None), (0.0, first))

    a = radius = el.outer_radius
    heights = [z for z, _ in caps]
    for i, (z, s) in enumerate(caps):
        if s is None:
            continue
        if not (s.conic or s.asphere):  # a spherical cap is monotone from axis to rim
            if abs(s.curvature) * a > 1:
                return None
            heights.append(z + surface_sag(s, a))
            continue
        curve = _cap_curve(_cap_points(a, z, s, outward=i == 0))
        # A polynomial B-spline lies in the convex hull of its control points.
        try:
            if curve is None or curve.IsRational():
                return None
            for j in range(1, curve.NbPoles() + 1):
                p = curve.Pole(j)
                r = math.hypot(p.X(), p.Y())
                if not math.isfinite(r):
                    return None
                radius = max(radius, r)
                heights.append(p.Z())
        except (AttributeError, TypeError, RuntimeError):
            return None  # Kernel cannot expose the control polygon.
    if not all(map(math.isfinite, heights)):
        return None
    lo, hi = min(heights), max(heights)
    x, y, axis = first.frame
    # Project the enclosing cylinder onto each world axis with 5 µm clearance per side.
    centre = cast(tuple[float, float, float], tuple(v + (lo + hi) / 2 * u for v, u in zip(el.position, axis)))
    size = cast(tuple[float, float, float], tuple(abs(u) * (hi - lo) + 2 * math.hypot(v, w) * radius + 0.01
                                                  for v, w, u in zip(x, y, axis)))
    return mechanics.Shape(el.name, "optic", el.part, centre, size, 0.0)


def _revolved(a: float, z_back: float, c_back, z_front: float, c_front, flat_rim: float = 0.):
    """Solid of revolution about z, radius a, between two caps. A cap is a curvature (sphere or flat)
    or a Surface, whose conic and aspheric terms are then followed with a spline."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeRevol
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopoDS import TopoDS

    def flat(c):
        if isinstance(c, Surface):
            return not (c.curvature or c.conic or c.asphere or c.curvature_y is not None)
        return not c

    z_axis = gp_Dir(0, 0, 1)
    if flat(c_back) and flat(c_front):
        base = gp_Ax2(gp_Pnt(0, 0, z_back), z_axis)
        return BRepPrimAPI_MakeCylinder(base, a, z_front - z_back).Solid()

    def cap(z0, c, outward: bool):
        surface = c if isinstance(c, Surface) else None
        profile = (lambda r: surface_sag(surface, r)) if surface else (lambda r: sag(c, r))
        p_axis, p_rim = gp_Pnt(0, 0, z0), gp_Pnt(a, 0, z0 + profile(a))
        start, stop = (p_axis, p_rim) if outward else (p_rim, p_axis)
        # a toroid's cap follows its larger sag at each radius (surface_sag): the body of revolution around it
        if surface is not None and (surface.conic or surface.asphere or surface.curvature_y is not None):
            pts = _cap_points(a, z0, surface, outward)
            curve = _cap_curve(pts)
            if curve is not None:
                try:
                    return BRepBuilderAPI_MakeEdge(curve).Edge(), p_rim
                except (AttributeError, TypeError):
                    pass  # Let build123d select the binding for this version of OCP.
            import build123d as bd

            return bd.Spline(*pts).edge().wrapped, p_rim
        curvature = surface.curvature if surface else c
        if curvature == 0 or abs(profile(a)) < 1e-6:  # a sag under 1 nm at the rim: no arc the kernel can make
            return BRepBuilderAPI_MakeEdge(start, stop).Edge(), p_rim
        r = a / math.sqrt(2)
        curve = GC_MakeArcOfCircle(start, gp_Pnt(r, 0, z0 + profile(r)), stop).Value()
        return BRepBuilderAPI_MakeEdge(curve).Edge(), p_rim

    a -= flat_rim
    back, lower = cap(z_back, c_back, True)
    front, upper = cap(z_front, c_front, False)
    edge = [lower, upper]
    if flat_rim:
        edge = [lower, gp_Pnt(a + flat_rim, 0, lower.Z()), gp_Pnt(a + flat_rim, 0, upper.Z()), upper]
    builder = BRepBuilderAPI_MakeWire(back)
    for p, q in zip(edge, edge[1:]):
        builder.Add(BRepBuilderAPI_MakeEdge(p, q).Edge())
    builder.Add(front)
    builder.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(0, 0, z_front), gp_Pnt(0, 0, z_back)).Edge())
    wire = builder.Wire()
    face = BRepBuilderAPI_MakeFace(wire, True).Face()
    return TopoDS.Solid(BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(), z_axis)).Shape())


def _cylindrical(el: Element):
    """The glass of a cylindrical lens in its frame (local x the curved direction): its profile in x-z between the
    two outer faces, drawn along y, then cut to its outline (a rectangle, or the round of its diameter)."""
    import build123d as bd

    s1, s2 = el.surfaces[0], el.surfaces[-1]
    half = math.dist(s1.origin, s2.origin) / 2
    ap = s1.aperture
    a, b = (ap.size[0], ap.size[1]) if ap is not None else (el.outer_radius, el.outer_radius)

    def cap(s, z0, forward: bool):  # from x = -a to x = a, or back
        xs = [a * (2 * i / 32 - 1) for i in range(33)]
        pts = [(x, 0, z0 + surface_sag(s, abs(x))) for x in (xs if forward else xs[::-1])]
        if s.curvature == 0 and not s.asphere:
            return bd.Line(pts[0], pts[-1])
        if s.conic or s.asphere:
            return bd.Spline(*pts)
        return bd.ThreePointArc(pts[0], (0, 0, z0), pts[-1])

    back, front = cap(s1, -half, True), cap(s2, half, False)
    face = bd.make_face([back, bd.Line(back @ 1, front @ 0), front, bd.Line(front @ 1, back @ 0)])
    body = bd.extrude(face, amount=b, both=True)
    if ap is None:
        return body & bd.Cylinder(a, 2 * _optic_reach(el))
    return body


def _extruded(points, direction):
    """Extrude the same planar polygon used by ray tracing."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopoDS import TopoDS

    polygon = BRepBuilderAPI_MakePolygon()
    for p in points:
        polygon.Add(gp_Pnt(*p))
    polygon.Close()
    face = BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face()
    return TopoDS.Solid(BRepPrimAPI_MakePrism(face, gp_Vec(*direction)).Shape())


def _wrap(solid):
    """Wrap OpenCascade solids for STEP, tessellation and mixed booleans."""
    from OCP.TopoDS import TopoDS_Solid

    if not isinstance(solid, TopoDS_Solid):
        return solid
    import build123d as bd

    return bd.Solid(solid)


def optic_solid(el: Element, *, raw: bool = False):
    """The glass (or body) of one element, placed in world coordinates."""
    from OCP.TopoDS import TopoDS, TopoDS_Solid

    record = catalog.load_part(el.part) if el.part else None
    mech = record["mechanical"] if record else {}
    a = el.outer_radius
    if el.type == "prism":  # its outline at the bottom end, drawn up the element's local y: already in the world
        from ..scene import prism_corners, prism_frame

        corners = prism_corners(el)
        bottom, up = corners[len(corners) // 2:], prism_frame(el)[1]
        height = math.dist(corners[0], bottom[0])
        prism = _extruded(bottom, [height * v for v in up])
        return prism if raw else _wrap(prism)
    if el.edge is not None and any(el.edge.edge_slope):
        import build123d as bd

        # The wedge stays within a blank twice the central thickness (positive thickness all
        # around the rim). Its midplane passes through the centre of the tilted rear surface.
        front, rear = el.surfaces
        blank = bd.Plane(origin=rear.origin, x_dir=front.frame[0], z_dir=front.frame[2])
        cylinder = blank.location * bd.Cylinder(a, 2 * math.dist(front.origin, rear.origin))
        cut = bd.Plane(origin=rear.origin, x_dir=rear.frame[0], z_dir=rear.frame[2])
        return bd.split(cylinder, bisect_by=cut, keep=bd.Keep.BOTTOM if el.type == "filter" else bd.Keep.TOP)
    toroid = el.type == "lens" and any(s.curvature_y is not None for s in el.surfaces)
    if el.type == "lens" and el.surfaces[0].cylinder and not toroid:
        local = _cylindrical(el)
    elif el.type == "lens":
        s1, s2 = el.surfaces[0], el.surfaces[-1]  # a cemented lens is one body: its outer faces
        half = math.dist(s1.origin, s2.origin) / 2
        local = _revolved(a, -half, s1, half, s2, mech.get("flat_rim_width", 0.))
        if s1.aperture is not None:  # a rectangular lens: the round lens of its diagonal cut to the rectangle
            reach = _optic_reach(el)
            local = _wrap(local) & _wrap(_shaped(s1.aperture, -reach, reach))
    elif el.cube_side is not None:
        import build123d as bd

        side = el.cube_side
        local = bd.Rot(0, 45, 0) * bd.Box(side, side, side)  # local y is up; the splitting plane is z = 0
    elif el.type == "detector" and el.surfaces[0].aperture:  # a shaped sensor: a thin plate behind the sensitive face
        local = _shaped(el.surfaces[0].aperture, 0.0, _THIN["detector"])
    elif el.footprint is not None:  # a plane mirror whose physical face is wider than its coating
        import build123d as bd

        depth = mechanics.optic_thickness(el, _MIRROR_THICKNESS)
        local = bd.Pos(0, 0, -depth / 2) * bd.Box(*el.footprint, depth)
    elif el.type == "mirror" or el.type == "beamsplitter" or mechanics.reflecting_plate(el):
        # a plate beamsplitter or a reflecting grating has its substrate behind the coated face, like a mirror
        depth = mechanics.optic_thickness(el, _MIRROR_THICKNESS if el.type == "mirror" else _THIN[el.type])
        local = _revolved(a, -depth, 0.0, 0.0, el.surfaces[0])  # the face's conic and aspheric terms followed
    elif el.type in mechanics.CENTRED:  # a Faraday rotator's housing, about its plane
        half = mechanics.optic_thickness(el, _THIN[el.type]) / 2
        local = _revolved(a, -half, 0.0, half, 0.0)
    else:  # detector, block, filter, transmitting grating or phase plate: the body lies behind the face at +z
        depth = mechanics.body_depth(el, mech)
        local = _revolved(a, 0.0, el.surfaces[0].curvature, depth, 0.0)
    ap = el.surfaces[0].aperture
    if (ap is not None and el.type in ("mirror", "beamsplitter", "block", *mechanics.PLATES)
            and el.cube_side is None and el.footprint is None):
        reach = _optic_reach(el)
        local = _wrap(local) & _wrap(_shaped(ap, -reach, reach))  # the round body cut to the opening
    frame = el.surfaces[0].frame
    if isinstance(local, TopoDS_Solid):
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf
        from OCP.TopLoc import TopLoc_Location

        placement = gp_Trsf()
        placement.SetTransformation(gp_Ax3(gp_Pnt(*el.position), gp_Dir(*frame[2]), gp_Dir(*frame[0])), gp_Ax3())
        placed = TopoDS.Solid(local.Moved(TopLoc_Location(placement)))
        # Keep spline pairs on the freeform intersection path below.
        if raw and not any(s.asphere or s.conic or s.curvature_y is not None for s in el.surfaces):
            return placed
        return _wrap(placed)
    import build123d as bd

    return bd.Plane(origin=el.position, x_dir=frame[0], z_dir=frame[2]).location * local


def _shaped(ap, z0: float, z1: float):
    """A prism with the outline of an aperture between two local z, with the hole of an annulus cut out."""
    pts = [(x, y, z0) for x, y in ap.outline()]
    prism = _extruded(pts, (0, 0, z1 - z0))
    if ap.hole_radius:
        import build123d as bd

        return _wrap(prism) - bd.Pos(0, 0, (z0 + z1) / 2) * bd.Cylinder(ap.hole_radius, z1 - z0 + 2)
    return prism


# ---------------------------------------------------------------- hardware models (part frame)


def _mount_model(m: dict):
    """x is the optical axis, z is up, the origin is on the axis at mid thickness."""
    import build123d as bd

    if m.get("style") == "clamp":  # opened to its largest optic: the arms, and the rods beside the optic between them
        (x0, x1), (y0, y1), h = m["body_x"], m["body_y"], m["max_optic_height"]
        (rx0, rx1), (ry0, ry1) = m["rods"]["x"], m["rods"]["y"]
        b = m["base_height"]
        return (bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, -b / 2) * bd.Box(x1 - x0, y1 - y0, b)
                + bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, h + m["top_height"] / 2) * bd.Box(x1 - x0, y1 - y0, m["top_height"])
                + bd.Pos((rx0 + rx1) / 2, (ry0 + ry1) / 2, h / 2) * bd.Box(rx1 - rx0, ry1 - ry0, h))
    if m.get("style") == "platform":  # a slab under the optic; the origin is the centre of the optic it carries
        return bd.Pos(0, 0, m["height"] / 2 - m["axis_height"]) * bd.Box(m["thickness"], m["width"], m["height"])
    ri, ro, t, ah = m["optic_diameter"] / 2, m["width"] / 2, m["thickness"], m["axis_height"]
    if "seat_depth" in m:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.gp import gp_Pnt

        # The optic loads from +x. Continue the minimum clear opening
        # behind its seat, conservatively through both nominal plates.
        clear = m.get("shoulder_aperture", m.get("clear_aperture", 2*ri)) / 2
        shoulder, end = m.get("shoulder_x", t/2 - m["seat_depth"]), t/2 + 1
        if 0 < clear < ri and 0 < m["seat_depth"] < t:
            tool = _turned_profile(((0, -end), (clear, -end), (clear, shoulder),
                                    (ri, shoulder), (ri, end), (0, end)))
        else:
            tool = bd.Cylinder(ri, t + 2)
        bore = bd.Rot(0, 90, 0) * tool
        body = BRepPrimAPI_MakeBox(gp_Pnt(-t/2, -ro, -ah), t, 2*ro, 2*ro).Solid()
        return _wrap(_cut_result(BRepAlgoAPI_Cut(body, bore.wrapped).Shape()))
    bore = bd.Rot(0, 90, 0) * bd.Cylinder(ri, t + 2)
    body = bd.Rot(0, 90, 0) * bd.Cylinder(ro, t)
    if ah > ro:
        body += bd.Pos(0, 0, -(ah + ro) / 2 + 0.5) * bd.Box(t, _STEM_WIDTH, ah - ro + 1)
    return body - bore


def _breadboard_model(m: dict, holes: bool = True):
    """The origin is the corner with the smallest x and y, on the top face."""
    import build123d as bd

    (sx, sy), t = m["size"], m["thickness"]
    slab = bd.Pos(sx / 2, sy / 2, -t / 2) * bd.Box(sx, sy, t)
    if holes:
        nx, ny = (int((s - 2 * m["hole_inset"]) // m["pitch"]) + 1 for s in (sx, sy))
        slab -= [bd.Pos(m["hole_inset"] + i * m["pitch"], m["hole_inset"] + j * m["pitch"], -t / 2) * bd.Cylinder(2.5, t + 2)
                 for i in range(nx) for j in range(ny)]
    return slab


def _model_settings(record: dict) -> dict:
    """What a scene must set on such a part, at a neutral value: a part alone has no order, axis or opening, and its
    solid does not depend on the first three. An iris is taken fully open, its largest hole."""
    kind, optical = record["kind"], record.get("optical", {})
    if kind == "grating":
        return {"order": 1}
    if kind == "waveplate":
        return {"fast_axis_deg": 0.0}
    if kind == "polarizer":
        return {"transmission_axis_deg": 0.0}
    if "hole_range" in optical:
        return {"opening": optical["hole_range"][1]}
    return {}


def _turned_profile(section):
    """Revolve an ordered section of (radius, z) pairs about the z axis."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    from OCP.TopoDS import TopoDS

    profile = BRepBuilderAPI_MakePolygon()
    for radius, z in section:
        profile.Add(gp_Pnt(radius, 0, z))
    profile.Close()
    face = BRepBuilderAPI_MakeFace(profile.Wire(), True).Face()
    axis = gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1))
    return _wrap(TopoDS.Solid(BRepPrimAPI_MakeRevol(face, axis).Shape()))


def cell_body(el, record, use_vendor):
    """Place a complete cell about the glass midpoint, including a flipped singlet."""
    import build123d as bd

    c = record["mechanical"]["cell"]
    axis = tuple(-v if el.lens_flipped else v for v in el.axis)
    location = bd.Plane(origin=el.position, x_dir=el.surfaces[0].frame[0], z_dir=axis).location
    if use_vendor:
        local = vendor.load_body(record)
        pieces = list(local.solids())
        glass, = [s for s in pieces if any(f.geom_type == bd.GeomType.SPHERE for f in s.faces())]
        ring, housing = sorted((s for s in pieces if s is not glass), key=lambda s: s.bounding_box().size.Z)
        return location * bd.Compound(children=[glass, housing, ring.translate((0, 0, c["ring_shift"]))])
    outer, thread, exit_radius = c["diameter"]/2, c["thread_diameter"]/2, c["exit_bore"]/2
    front, rear, seat, start = (c[k] for k in ("front", "back", "seat", "thread_start"))
    shell = _turned_profile([(thread, front), (outer, front), (outer, start), (thread, start),
                             (thread, rear), (exit_radius, rear), (exit_radius, seat), (thread, seat)])
    a, b, bore = c["ring_front"], c["ring_back"], c["ring_bore"]/2
    profile = [(bore, a), (thread, a), (thread, b), (c["ring_land"]/2, b)]
    if c["ring_bevel"]:
        profile.append((bore, b-c["ring_bevel"]))
    return bd.Compound(children=[optic_solid(el), location * shell, location * _turned_profile(profile)])


def _holder(m: dict):
    height, outer = m["height"], m["diameter"]/2
    bore, floor = m.get("bore_diameter", 12.8)/2, height - m["bore_depth"]
    return _turned_profile(((0, 0), (outer, 0), (outer, height), (bore, height), (bore, floor), (0, floor)))


def _slotted_base(m: dict, open_end: bool):
    """Model the nominal M6 shank sweep. No thread, clearance or head recess is inferred."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
    from OCP.TopoDS import TopoDS

    left, half = -m["hole_from_end"], m["width"]/2
    right, near, far, r = left + m["length"], m["reach_min"], m["reach_max"], 3.

    def wire(points):
        edges = BRepBuilderAPI_MakeWire()
        for p, q in zip(points, points[1:] + points[:1], strict=True):
            a, b = gp_Pnt(*p, 0), gp_Pnt(*q, 0)
            if p == (near, -r) and q == (near, r):
                edge = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(a, gp_Pnt(near-r, 0, 0), b).Value())
            elif p == (far, r) and q == (far, -r):
                edge = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(a, gp_Pnt(far+r, 0, 0), b).Value())
            else:
                edge = BRepBuilderAPI_MakeEdge(a, b)
            edges.Add(edge.Edge())
        return edges.Wire()

    slot = [(near, -r), (near, r)]
    notch = [(right, -r), *slot, (right, r)] if open_end else []
    outline = [(left, -half), (right, -half), *notch, (right, half), (left, half)]
    face = BRepBuilderAPI_MakeFace(wire(outline), True)
    if not open_end:
        face.Add(wire([*slot, (far, r), (far, -r)]))
    hole = gp_Circ(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, -1)), r)
    face.Add(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(hole).Edge()).Wire())
    return _wrap(TopoDS.Solid(BRepPrimAPI_MakePrism(face.Face(), gp_Vec(0, 0, m["thickness"])).Shape()))


def _plug(record: dict, use_vendor: bool):
    """One keyed FC termination in the ferrule frame, from optical tip to boot exit."""
    import build123d as bd

    m = record["mechanical"]
    rear, front = m["plug_length"], m["plug_front_x"]
    if use_vendor:
        # The original cord path and far-end hardware do not belong in this installation.
        step = m["step"]
        path = vendor.step_path(record)
        if path is None or vendor.file_sha256(path) != step["audit"]["sha256"]:
            raise ValueError("Unexpected patch cable STEP revision. Verify the plug frame before placement.")
        solids = [s for s in vendor.load_body(record).solids() if s.bounding_box().max.X <= rear + .001]
        if len(solids) != 4:
            raise ValueError("Expected a ferrule, coupling nut, barrel and boot at the near end")
        return bd.Compound(solids)

    # Outer envelope of the common P1/P3 hardware in 22555-E0W and TTN172568-E0W.
    # Stations in those files are measured from the forward extreme of the ferrule.
    tip = .762 if m["connector"] == "FC/APC" else .254
    nut = m["plug_diameter"] / 2
    outline = [(0., 0.), (0., 1.25 - tip), (tip, 1.25), (4.064, 1.25), (4.064, 2.9845),
               (7.0612, 2.9845), (7.0612, 4.5085), (10.4902, 4.5085), (10.795, nut),
               (19.0754, nut), (19.3802, 4.5085), (19.3802, 3.048), (32.507, 3.048),
               (rear - front, 2.12725), (rear - front, 0.)]
    profile = bd.Wire.make_polygon([(x + front, 0, r) for x, r in outline])
    plug = bd.Solid.revolve(profile, 360, bd.Axis.X)
    if m["connector"] == "FC/APC":
        tilt = math.radians(record["optical"]["polish_angle_deg"])
        normal = (-math.cos(tilt), 0, -math.sin(tilt))
        face = bd.Plane(origin=(0, 0, 0), x_dir=(0, 1, 0), z_dir=normal)
        plug = plug - face.location * bd.Pos(0, 0, 1) * bd.Box(10, 10, 2)
    return plug


def _jacket_solid(s: mechanics.Shape, radius: float):
    """Exact cylinders and toroidal sections, joined at common tangent planes."""
    import build123d as bd

    if isinstance(s, Bend):
        normal = bd.Vector(*s.bend_normal)
        tangent = normal.cross(bd.Vector(*s.anchor) - bd.Vector(*s.bend_center))
        circle = bd.Wire.make_circle(radius, plane=bd.Plane(origin=s.anchor, z_dir=tangent))
        return bd.Solid.revolve(circle, math.degrees(s.sweep), bd.Axis(s.bend_center, normal))
    return bd.Solid.make_cylinder(radius, s.size[0], bd.Plane(origin=s.anchor, z_dir=mechanics.frame(s)[0]))


def model_body(record: dict, table_holes: bool = True):
    """A body built from the record's dimensions, in the part frame."""
    import build123d as bd

    kind, m = record["kind"], record["mechanical"]
    if kind == "detector" and "axis_height" in m:  # a camera body: x along the light, z up, origin at the sensor
        return bd.Pos(m.get("body_offset", 0.0), 0, m["height"] / 2 - m["axis_height"]) * bd.Box(m["thickness"], m["width"], m["height"])
    if kind == "cell_adapter":
        bore, outer = m["thread_diameter"]/2, m["diameter"]/2
        z = m["body_front_z"]
        end = z + m["length"]
        if m["recess_depth"]:
            shank, cavity = m["shank_diameter"]/2, m["recess_diameter"]/2
            return _turned_profile([(bore, z), (shank, z), (shank, 0), (outer, 0),
                                    (outer, end), (cavity, end), (cavity, 0), (bore, 0)])
        return _turned_profile([(bore,z), (outer,z), (outer,end), (bore,end)])
    if kind in ("objective", "objective_adapter"):
        from .objective_cad import model_body as housing_body

        return housing_body(record)
    if kind == "fiber_cable":
        # Catalog preview shows both terminations and the nominal straight cord.
        plug = _plug(record, False)
        far = bd.Pos(m["length"], 0, 0) * bd.Rot(0, 0, 180) * plug
        jacket = bd.Solid.make_cylinder(m["jacket_diameter"]/2, m["length"] - 2*m["plug_length"],
                                        bd.Plane(origin=(m["plug_length"], 0, 0), z_dir=(1, 0, 0)))
        return bd.Compound([plug, jacket, far])
    if kind == "fiber_mount":
        # Conservative connector envelope with the verified plate and clear through bore.
        t, front, depth = m["plate_thickness"], m["plate_front_x"], m["thickness"]
        plate = bd.Pos(front + t/2, 0, 0) * bd.Cylinder(m["diameter"]/2, t, rotation=(0, 90, 0))
        center = m["body_front_x"] + depth/2
        shank = bd.Pos(center, 0, 0) * bd.Cylinder(m["connector_diameter"]/2, depth, rotation=(0, 90, 0))
        bore = bd.Pos(center, 0, 0) * bd.Cylinder(m["clear_aperture"]/2, depth+2, rotation=(0, 90, 0))
        return (plate + shank) - bore
    if kind == "adapter":  # a sleeve, the origin at the centre of its lower end
        return bd.Pos(0, 0, m["length"] / 2) * bd.Cylinder(m.get("diameter", 6.0) / 2, m["length"])
    if kind in catalog.OPTIC_KINDS:
        return optic_solid(_build_element({"name": record["part_number"], "part": record["part_number"],
                                           "position": [0, 0, 0], "axis": [0, 0, 1], **_model_settings(record)}))
    if kind == "mount":
        return _mount_model(m)
    if kind == "post":  # the origin is the bottom end
        return bd.Pos(0, 0, m["length"] / 2) * bd.Cylinder(m["diameter"] / 2, m["length"])
    if kind == "post_holder":  # the origin is the centre of the bottom face
        return _holder(m)
    if kind == "base":  # the origin is under the holder hole, x points along the slot
        if record["part_number"] in ("BA1S/M", "GB-60"):
            return _slotted_base(m, open_end=record["part_number"] == "BA1S/M")
        end = m.get("hole_from_end", m["width"] / 2)
        return bd.Pos(m["length"] / 2 - end, 0, m["thickness"] / 2) * bd.Box(m["length"], m["width"], m["thickness"])
    if kind == "breadboard":
        return _breadboard_model(m, table_holes)
    raise catalog.CatalogError(f"no body model for a {kind}")


def part_body(record: dict, use_vendor: bool = True, table_holes: bool = True) -> tuple[object, str]:
    """(body in the part frame, 'vendor' or 'model')."""
    record = vendor.barrel_record(record)
    housing = record["kind"] == "objective" or record["kind"] not in catalog.OPTIC_KINDS or "axis_height" in record["mechanical"]  # hardware, or a camera body
    if use_vendor and housing and vendor.has_body(record):
        return vendor.load_body(record), "vendor"
    return model_body(record, table_holes), "model"


def mesh(shape, tolerance: float) -> dict:
    """Triangles for drawing: flat lists of vertex coordinates and vertex indices."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    shape.mesh(tolerance, 0.3)
    positions: list[float] = []
    indices: list[int] = []
    for face in shape.faces():
        place = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, place)
        if poly is None:  # a degenerate face in a vendor file; nothing to draw for it
            continue
        move, first = place.Transformation(), len(positions) // 3
        for i in range(1, poly.NbNodes() + 1):
            x, y, z = poly.Node(i).Transformed(move).Coord()
            positions.extend((round(x, 3), round(y, 3), round(z, 3)))
        flipped = face.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for t in poly.Triangles():
            a, b, c = t.Get()
            if flipped:
                b, c = c, b
            indices.extend((first + a - 1, first + b - 1, first + c - 1))
    return {"positions": positions, "indices": indices}


def vendor_mesh(part_number: str) -> dict:
    """The vendor body of a part, in its part frame, as triangles. Tessellating a breadboard takes
    seconds, so the result is kept in the vendor cache."""
    record = catalog.load_part(part_number)

    def tessellate():
        body = vendor.load_body(record)
        lo, hi = vendor._extent(body, main_only=False)
        return mesh(body, max(0.04, max(hi[i] - lo[i] for i in range(3)) / 2500))

    return vendor.derived(record, "mesh", tessellate)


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


def _optic_reach(el: Element) -> float:
    """Radius of a sphere around the element position that contains the optic."""
    from ..engine.packing import _sag_bound

    a = el.outer_radius
    # Bound the entire profile out to the glass rim, including turns between the vertex and the rim.
    if el.type == "lens":
        first, last = el.surfaces[0], el.surfaces[-1]
        half = math.dist(first.origin, last.origin) / 2
        return a + half + max(_sag_bound(first, a), _sag_bound(last, a))
    if el.type == "mirror":
        return a + max(mechanics.optic_thickness(el, _MIRROR_THICKNESS), _sag_bound(el.surfaces[0], a))
    if el.type == "prism":
        from ..scene import prism_corners

        return max(math.dist(p, el.position) for p in prism_corners(el))
    if el.cube_side is not None:
        return el.cube_side * math.sqrt(3) / 2
    return a + mechanics.optic_thickness(el, _THIN[el.type])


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


_FAR = 1000.0  # half the size of the box that keeps one side of a cut
# The pieces of an adjustable mount (mechanics.xy, and the axial rail and carriage in mechanics.build): each has its own
# centre, size and bore, so each is built as its box with that bore, never cut from the mount's whole body.
_ADJUSTABLE = frozenset({"xy_back", "xyz_back", "xy_foot", "xy_carriage", "axial_rail", "axial_carriage"})


def _piece(s: mechanics.Shape, local):
    """The plate of a part body (in its part frame) that a kinematic-mount piece keeps; the body itself otherwise (the
    pieces of an adjustable mount are their own boxes, `_ADJUSTABLE`, and never reach here)."""
    if s.piece not in ("front", "back"):
        return local
    import build123d as bd

    side = 1.0 if s.piece == "front" else -1.0
    return local & bd.Pos(s.split + side * _FAR, 0, 0) * bd.Box(2 * _FAR, 2 * _FAR, 2 * _FAR)


def seat_radial_screw(local, m: dict, radius: float):
    """Retract the two-piece radial clamp to the lens cylinder in the audited part frame."""
    import build123d as bd

    screw = m["radial_screw"]
    solids = list(local.solids())
    travel = radius - screw["tip_radius"]
    direction = math.radians(screw["angle_deg"])
    for index, volume in zip(screw["solid_indices"], screw["volumes"], strict=True):
        if index >= len(solids) or abs(solids[index].volume - volume) > .001:
            raise ValueError("Unexpected radial screw geometry. Verify the STEP revision.")
        solids[index] = solids[index].translate((0, math.cos(direction)*travel, math.sin(direction)*travel))
    return bd.Compound(solids)


def seated_mount(local, m: dict, face: float, *, vendor_body: bool):
    """Set the forward retaining ring's contact plane in the mount frame, without mutating the template."""
    import build123d as bd

    width = m["ring_thickness"]
    if vendor_body:
        solids = list(local.solids())
        # A two-ring carrier keeps the rear ring as its fixed shoulder.
        candidates = []
        for i, solid in enumerate(solids):
            box = solid.bounding_box()
            if (abs(box.size.X - width) < 0.01 and box.size.Y >= m["ring_aperture"]
                    and box.size.Z >= m["ring_aperture"] and abs(box.center().Y) < 0.1
                    and abs(box.center().Z) < 0.1):
                candidates.append((box.min.X, i))
        if not candidates:
            raise ValueError("Cannot identify retaining ring in vendor STEP. Check the model revision.")
        start, i = max(candidates)
        solids[i] = solids[i].translate((face - start, 0, 0))
        return bd.Compound(solids)
    radius = m["optic_diameter"] / 2

    def annulus(x, end, opening):
        r = opening / 2
        return bd.Rot(0, 90, 0) * _turned_profile(((r, x), (radius, x), (radius, end), (r, end)))

    pieces = [local, annulus(face, face + width, m["ring_aperture"])]
    if "seat_depth" not in m:
        pieces.append(annulus(-m["thickness"]/2, m["shoulder_x"], m["shoulder_aperture"]))
    return bd.Compound(pieces)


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


def _box_solid(s: mechanics.Shape):
    """Exact rectangular solid in the part's frame, independent of its upright shortlist bounds."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    axes = mechanics.frame(s)
    corner = [s.center[i] - sum(axis[i] * length for axis, length in zip(axes, s.size)) / 2 for i in range(3)]
    frame = gp_Ax2(gp_Pnt(*corner), gp_Dir(*axes[2]), gp_Dir(*axes[0]))
    return BRepPrimAPI_MakeBox(frame, *s.size).Solid()


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return properties.Mass()


def _fixture_solid(s: mechanics.ConvexShape):
    """Sew the validated, outward-facing polygon loops shared with the ray blocker."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.gp import gp_Pnt
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.Standard import Standard_Failure
    from OCP.TopoDS import TopoDS

    try:
        shell = BRepBuilderAPI_Sewing()
        points = [gp_Pnt(*v) for v in s.vertices]
        for face in s.faces:
            polygon = BRepBuilderAPI_MakePolygon()
            for vertex in face:
                polygon.Add(points[vertex])
            polygon.Close()
            shell.Add(BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face())
        shell.Perform()
        solid = ShapeFix_Solid().SolidFromShell(TopoDS.Shell(shell.SewedShape()))
    except (Standard_Failure, ValueError, RuntimeError, TypeError) as exc:
        raise SceneError(f"convex blocker '{s.owner}': could not build a CAD solid") from exc
    if not BRepCheck_Analyzer(solid).IsValid() or _volume(solid) <= 0:
        raise SceneError(f"convex blocker '{s.owner}': CAD kernel produced an invalid solid")
    return solid


def _convex_solid(s: mechanics.Shape):
    if isinstance(s, mechanics.ConvexShape):
        return _fixture_solid(s)
    if s.role == "cage_rod":
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

        x, y, z = s.center
        axis = gp_Ax2(gp_Pnt(x, y, z - s.size[2] / 2), gp_Dir(0, 0, 1))
        return BRepPrimAPI_MakeCylinder(axis, s.size[0] / 2, s.size[2]).Solid()
    return _box_solid(s)


def _drilled_box(s: mechanics.Shape, shapes):
    """Machine the placed box in world coordinates, sharing the result between collision checks and STEP."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    body = _box_solid(s)

    def cut(origin, direction, radius, length):
        axis = gp_Ax2(gp_Pnt(*origin), gp_Dir(*direction))
        drill = BRepPrimAPI_MakeCylinder(axis, radius, length).Solid()
        return BRepAlgoAPI_Cut(body, drill).Shape()

    if s.role == "cage_clamp":
        for rod in shapes:
            if rod.owner == s.owner and rod.role == "cage_rod" and all(
                    abs(rod.center[i] - s.center[i]) < s.size[i] / 2 for i in (0, 1)):
                start = (*rod.center[:2], s.center[2] - s.size[2] / 2 - 1)
                body = cut(start, (0, 0, 1), rod.size[0] / 2, s.size[2] + 2)
    else:
        ex, _, ez = mechanics.frame(s)
        bz = sum((s.anchor[i] - s.center[i]) * ez[i] for i in range(3))
        x0 = -s.size[0] / 2 - 1
        origin = tuple(s.center[i] + bz * ez[i] + x0 * ex[i] for i in range(3))
        body = cut(origin, ex, s.bore_radius, s.size[0] + 2 if s.bore_end is None else s.bore_end - x0)

    return _cut_result(body)


def _cut_result(body):
    """Extract a machined solid, preserving disconnected pieces as a compound."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    solids = TopExp_Explorer(body, TopAbs_SOLID)
    if solids.More():
        first = TopoDS.Solid(solids.Current())
        solids.Next()
        if not solids.More():
            return first
    import build123d as bd

    return bd.Compound(body)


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
