"""Construct optical solids from traced profiles and apertures."""

from __future__ import annotations

import math
from typing import cast

from .. import mechanics
from ..parts import catalog
from ..scene import Element, Surface, sag, surface_sag
from .primitives import _MIRROR_THICKNESS, _THIN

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
