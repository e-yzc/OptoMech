"""Build vendor and catalog hardware bodies, meshes and fixtures."""

from __future__ import annotations

import math

from .. import mechanics
from ..parts import catalog, vendor
from ..scene import SceneError, _build_element
from .cad_optics import _wrap, optic_solid
from .fiber import Bend

_STEM_WIDTH = 14.0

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
