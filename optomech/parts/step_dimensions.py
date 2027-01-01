"""Extract dimensions and optical profiles from loaded STEP solids."""

from __future__ import annotations

import math
from typing import Any

from . import catalog


def _extent(shape, main_only: bool = True):
    """(min, max) corners. With main_only, small solids (screws, knobs, rings) are left out."""
    solids = sorted(shape.solids(), key=lambda s: -s.volume)
    if main_only:
        solids = [s for s in solids if s.volume >= 0.2 * solids[0].volume]
    boxes = [s.bounding_box() for s in solids]
    return (tuple(min(tuple(b.min)[i] for b in boxes) for i in range(3)),
            tuple(max(tuple(b.max)[i] for b in boxes) for i in range(3)))


def rim_lands(body, radius: float) -> list[list[float]]:
    """Axial intervals of the straight cylindrical rim, excluding bevels between elements."""
    import build123d as bd

    boxes = [face.bounding_box() for face in body.faces() if face.geom_type == bd.GeomType.CYLINDER
             and abs(face.radius - radius) < .001 and abs(face.axis_of_rotation.direction.Z) > .999999]
    lands: list[list[float]] = []
    for start, end in sorted((box.min.Z, box.max.Z) for box in boxes):
        if lands and start <= lands[-1][1] + 1e-6:
            lands[-1][1] = max(lands[-1][1], end)
        else:
            lands.append([start, end])
    return lands


def _measure_body(record: dict, body) -> dict[str, Any]:
    """Dimensions read off the vendor body, keyed like the record fields they correspond to. An aspheric lens face is
    `profileN`: (largest sag error or None, number of points compared). A kind with no rule here gives {}: nothing
    measured (polarizer, phase_plate, aom so far), which the audit reports as such."""
    import build123d as bd

    kind = record["kind"]
    lo, hi = _extent(body)
    size = [hi[i] - lo[i] for i in range(3)]
    if kind == "lens" and "cylinder_deg" in record.get("optical", {}) and "r1" in record["optical"]:
        return _measure_cylinder(body, lo, hi)
    if kind == "lens" and "radii" in record.get("optical", {}):
        return _measure_cemented(body, lo, hi)
    if kind == "lens":
        out = {"diameter": size[0], "thickness": size[2]}
        profiles = _profile_errors(record, body)
        out.update(profiles)
        vertex = {}  # z of each side's vertex, where the face is a sphere or the plane across the axis
        radius = {}  # and that face's signed radius (inf for the plane)
        flank = [math.inf, -math.inf]  # the round side along z, with the bevels that join it to the faces
        for f in body.faces():
            box = f.bounding_box()
            ball = _sphere(f)
            if ball is not None:
                first = (box.min.Z + box.max.Z) / 2 < 0  # r1 is the surface on the -z side
                radius[first], vertex[first] = ball
                out["r1" if first else "r2"] = radius[first]
            elif f.geom_type == bd.GeomType.PLANE and box.max.Z - box.min.Z < 1e-6:
                # STEP import may pad a plane's bounding box on both sides. Its lower bound can
                # miss the face. Test on the plane itself so a flat annular rim is still excluded.
                z = box.center().Z
                first = z < (lo[2] + hi[2]) / 2
                if first not in vertex and f.is_inside(bd.Vector(0, 0, z), 1e-6):
                    radius[first], vertex[first] = math.inf, z
            elif _on_rim(f, box, size[0]):  # the side may come in pieces (engraved text is cut into it)
                flank = [min(flank[0], box.min.Z), max(flank[1], box.max.Z)]
        if len(vertex) == 2:  # the centre thickness: a concave face's vertex lies inside the body's extent
            out["thickness"] = vertex[False] - vertex[True]
        out.update(_edges([_at_rim(radius[s], vertex[s], size[0] / 2) for s in (True, False) if s in vertex], flank))
        for side in ("1", "2"):
            if f"profile{side}" not in out:  # an aspheric face is checked by its profile, not a radius
                out.setdefault(f"r{side}", math.inf)
        return out
    if kind == "mirror":
        out = {"diameter": size[0], "thickness": size[2]}
        for f in body.faces():
            box = f.bounding_box()
            ball = _sphere(f) if max(box.max.X - box.min.X, box.max.Y - box.min.Y) > 0.5 * size[0] else None
            if ball is not None:  # a curved mirror: its thickness is the centre one, from the vertex to the back
                out["radius"], out["thickness"] = ball[0], ball[1] - lo[2]
        return out
    if kind in ("filter", "waveplate", "faraday_rotator"):  # the housing is the whole body: a ring round thick glass is
        lo, hi = _extent(body, main_only=False)               # the smaller solid of the two, a rotator's end caps small
        return {"diameter": hi[0] - lo[0], "thickness": hi[2] - lo[2]}
    if kind == "block":  # a pinhole or a beam dump is its disc; an iris's body also holds its lever and its post
        lo, hi = _extent(body, main_only=False)
        across, along_y = hi[0] - lo[0], hi[1] - lo[1]
        out = {"diameter": across}
        if abs(along_y - across) <= 0.01 * across:  # round, nothing beside it: its depth along z is the thickness
            out["thickness"] = hi[2] - lo[2]
        return out
    if kind == "grating":  # a ruled blank: across the grooves (x), along them (y), and its depth (z)
        lo, hi = _extent(body, main_only=False)
        out = {"thickness": hi[2] - lo[2]}
        if "size" in record.get("optical", {}):
            out["size"] = [hi[0] - lo[0], hi[1] - lo[1]]
        else:
            out["diameter"] = hi[0] - lo[0]
        return out
    if kind == "prism":  # its height only: a vendor bevels the corners, which shortens the outline's extent in x and z
        return {"height": size[1]}
    if kind == "beamsplitter" and "cube_side" not in record["mechanical"]:
        return {"diameter": size[0], "thickness": size[2]}
    if kind == "beamsplitter":
        return {"cube_side": size[1]}
    if kind == "mount" and record["mechanical"].get("style") == "clamp":  # part frame: origin where the optic rests
        return {"base_height": -lo[2], "width": size[1], "thickness": size[0], "body_x": [lo[0], hi[0]],
                "body_y": [lo[1], hi[1]]}
    if kind == "mount":
        return {"axis_height": -lo[2], "width": size[1], "thickness": size[0], "height": size[2]}
    if kind == "detector":  # a camera body, in the hardware frame: x along the light, z up
        return {"axis_height": -lo[2], "width": size[1], "thickness": size[0], "height": size[2], "body_offset": (lo[0] + hi[0]) / 2}
    if kind in ("cell_adapter", "objective_adapter"):
        lo, hi = _extent(body, main_only=False)
        return {"diameter": max(hi[i] - lo[i] for i in (0, 1)), "length": hi[2] - lo[2], "body_front_z": lo[2]}
    if kind == "objective":
        return {"diameter": max(size[:2]), "length": size[2]}
    if kind == "fiber_cable":
        # Isolate the seated end. The coiled STEP layout is not a cable length datum.
        boxes = [s.bounding_box() for s in body.solids() if s.bounding_box().max.X < 80]
        if not boxes:
            return {}
        return {"plug_length": max(b.max.X for b in boxes), "plug_front_x": min(b.min.X for b in boxes),
                "plug_diameter": max(b.max.Y for b in boxes) - min(b.min.Y for b in boxes)}
    if kind == "fiber_mount":
        lo, hi = _extent(body, main_only=False)
        return {"diameter": hi[1] - lo[1], "thickness": hi[0] - lo[0]}
    if kind == "adapter":
        return {"length": size[2], "diameter": size[0]}
    if kind == "post":
        if record["mechanical"].get("length_between_shoulders"):
            return _post_shoulders(body, size[0])
        return {"length": size[2], "diameter": size[0]}
    if kind == "post_holder":
        return {"height": size[2], "diameter": size[1]}
    if kind == "base":
        return {"thickness": size[2], "width": size[1], "length": size[0], "hole_from_end": -lo[0]}
    if kind == "breadboard":
        return {"size": [size[0], size[1]], "thickness": size[2]}
    return {}


def _post_shoulders(body, diameter: float) -> dict[str, float]:
    """Measure between the outer seating faces, including any full-width removable collar.

    The studs project past these faces. Require axial planes spanning most of the barrel in
    both directions to exclude their tips, small bores and engraving. Use the measured OD,
    independent of the catalog length and diameter.
    """
    import build123d as bd

    lower, upper = math.inf, -math.inf
    for face in body.faces():
        if face.geom_type != bd.GeomType.PLANE:
            continue
        normal = face.normal_at().Z
        if abs(normal) < 1 - 1e-6:
            continue
        box = face.bounding_box()
        if min(box.size.X, box.size.Y) < 0.7 * diameter:
            continue
        z = box.center().Z
        if normal < 0:
            lower = min(lower, z)
        else:
            upper = max(upper, z)
    if lower >= upper:
        raise catalog.CatalogError("could not identify both post shoulders in the STEP body")
    return {"length": upper - lower, "diameter": diameter}


def _sphere(f) -> tuple[float, float] | None:
    """A face that is part of a sphere about the axis, as (signed radius, z of its vertex): positive where the centre
    of curvature lies toward +z. Some files state a long sphere as a torus whose tube is centred on its axis (a major
    radius of a micrometre under a minor one of 400 mm); any other face gives None."""
    import build123d as bd

    if f.geom_type == bd.GeomType.SPHERE:
        p, r = f.position_at(0.5, 0.5), f.radius
        n = f.normal_at(p)  # outward from the glass
        centre_z = min((p - n * r, p + n * r), key=lambda c: abs((f.vertices()[0].center() - c).length - r)).Z
    elif f.geom_type == bd.GeomType.TORUS:
        from OCP.BRepAdaptor import BRepAdaptor_Surface

        torus = BRepAdaptor_Surface(f.wrapped).Torus()
        p, r = f.position_at(0.5, 0.5), torus.MinorRadius()
        if torus.MajorRadius() > 1e-5 * r:
            return None
        centre_z = torus.Location().Z()
    else:
        return None
    return math.copysign(r, centre_z - p.Z), centre_z + math.copysign(r, p.Z - centre_z)


def _on_rim(f, box, diameter: float) -> bool:
    """A face of a round lens's side: the cylinder of its diameter, or a bevel (a cone) that reaches it."""
    import build123d as bd

    return (f.geom_type == bd.GeomType.CYLINDER and abs(f.radius - diameter / 2) < 0.01) or (
        f.geom_type == bd.GeomType.CONE and abs(max(-box.min.X, box.max.X) - diameter / 2) < 0.01)


def _at_rim(radius: float, vertex: float, rho: float) -> float | None:
    """z of a face (its signed radius, inf for a plane, and its vertex) continued to the distance rho from the axis;
    None for a sphere that does not reach it."""
    if math.isinf(radius):
        return vertex
    if abs(radius) <= rho:
        return None
    return vertex + radius - math.copysign(math.sqrt(radius * radius - rho * rho), radius)


def _edges(ends: list[float | None], side: list[float]) -> dict[str, float]:
    """A round lens's edge thickness as its body has it, in the two ways a vendor states one: between the outer faces
    continued to the full diameter (the sharp edge, `edge_thickness`, which is also what the generated catalog
    states), and along the round side with the bevels that join it to those faces (`edge_with_bevels`). Without a
    bevel the two are one number. A face that is neither sphere nor plane has no sharp edge to read: the side stands
    for it."""
    sharp = ends[1] - ends[0] if len(ends) == 2 and ends[0] is not None and ends[1] is not None else None
    bevelled = side[1] - side[0] if side[1] > side[0] else None
    if sharp is None:
        return {} if bevelled is None else {"edge_thickness": bevelled}
    return {"edge_thickness": sharp} if bevelled is None else {"edge_thickness": sharp, "edge_with_bevels": bevelled}


def _measure_cylinder(body, lo, hi) -> dict[str, float | list[float]]:
    """A cylindrical singlet in its part frame (z the optical axis, r1 on the -z side, y along the curve, x along the
    cylinder axis): each face's radius (a cylinder's, inf for a plane across the axis), the centre thickness between
    the vertices, the edge (between the two faces where they meet the sides across the curve) and the outline [along the curve, along the
    cylinder axis]."""
    import build123d as bd

    out = {"size": [hi[1] - lo[1], hi[0] - lo[0]], "thickness": hi[2] - lo[2]}
    vertex, rim = {}, {}
    for f in body.faces():
        box = f.bounding_box()
        if f.geom_type == bd.GeomType.CYLINDER and box.max.X - box.min.X > 0.9 * (hi[0] - lo[0]):
            first = (box.min.Z + box.max.Z) / 2 < (lo[2] + hi[2]) / 2
            p = f.position_at(0.5, 0.5)
            n = f.normal_at(p)
            centre = min((p - n * f.radius, p + n * f.radius), key=lambda c: abs((f.vertices()[0].center() - c).length - f.radius))
            out["r1" if first else "r2"] = math.copysign(f.radius, centre.Z - p.Z)
            vertex[first] = centre.Z + math.copysign(f.radius, p.Z - centre.Z)
            ends = (box.min.Z, box.max.Z)
            rim[first] = max(ends, key=lambda z: abs(z - vertex[first]))
        elif f.geom_type == bd.GeomType.PLANE and box.max.Z - box.min.Z < 1e-6 and box.max.X - box.min.X > 0.9 * (hi[0] - lo[0]) \
                and box.max.Y - box.min.Y > 0.5 * (hi[1] - lo[1]):
            vertex.setdefault(box.min.Z < (lo[2] + hi[2]) / 2, box.min.Z)
            rim.setdefault(box.min.Z < (lo[2] + hi[2]) / 2, box.min.Z)
    if len(rim) == 2:  # the faces where they meet the sides across the curve (a bevel there is not counted)
        out["edge_thickness"] = rim[False] - rim[True]
    if len(vertex) == 2:
        out["thickness"] = vertex[False] - vertex[True]
    for side in ("1", "2"):
        out.setdefault(f"r{side}", math.inf)
    return out


def _measure_cemented(body, lo, hi) -> dict[str, float | list[float]]:
    """A cemented lens (round, spheres and planes): its faces in order along +z, each a radius (inf for a plane) at its
    vertex, the centre thicknesses between them, and the edge both ways (`_edges`): between the two outer faces
    continued to the full diameter, and as the span of the round side of all its glasses with the bevels that join
    it to the outer faces. A face cut in halves, or shared by the two glasses at a cemented interface, counts once."""
    import build123d as bd

    diameter = hi[0] - lo[0]
    faces: dict[float, float] = {}  # vertex z, rounded -> signed radius
    edge = [math.inf, -math.inf]
    for f in body.faces():
        box = f.bounding_box()
        ball = _sphere(f)
        if ball is not None:
            faces.setdefault(round(ball[1], 3), ball[0])
        elif f.geom_type == bd.GeomType.PLANE and box.max.Z - box.min.Z < 1e-6 and f.is_inside(bd.Vector(0, 0, box.min.Z), 1e-6):
            faces.setdefault(round(box.min.Z, 3), math.inf)
        elif _on_rim(f, box, diameter):
            edge = [min(edge[0], box.min.Z), max(edge[1], box.max.Z)]  # the side and its bevels to the outer faces
    zs = sorted(faces)
    out: dict[str, float | list[float]] = {"diameter": diameter, "radii": [faces[z] for z in zs],
                                           "thicknesses": [b - a for a, b in zip(zs, zs[1:])]}
    if len(zs) >= 2:
        out.update(_edges([_at_rim(faces[z], z, diameter / 2) for z in (zs[0], zs[-1])], edge))
    return out


PROFILE_TOLERANCE_MM = 0.002
MEASUREMENT_DECIMALS = 6  # storage precision, independent of STEP accuracy


def _profile_errors(record: dict, body) -> dict[str, tuple[float | None, int]]:
    """For each aspheric lens face: the largest distance along the axis between the vendor face and the
    record's sag, over points spread across the face (part frame, r1 on the -z side), and how many points that was.
    No freeform face on that side, or no point of one within the aperture, gives (None, 0): not measured."""
    import build123d as bd

    from ..scene import _build_element, surface_sag

    el = _build_element({**catalog.optic_params(record), "name": "p", "position": [0, 0, 0], "axis": [0, 0, 1]})
    out = {}
    for side, s in zip(("1", "2"), el.surfaces):
        if not (s.conic or s.asphere):
            continue
        worst, samples = 0.0, 0
        for f in body.faces():
            if f.geom_type not in (bd.GeomType.BSPLINE, bd.GeomType.REVOLUTION, bd.GeomType.BEZIER):
                continue
            box = f.bounding_box()
            if ((box.min.Z + box.max.Z) / 2 < 0) != (side == "1"):
                continue
            for u in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
                for v in (0.05, 0.5, 0.95):
                    p = f.position_at(u, v)
                    r = math.hypot(p.X, p.Y)
                    if r <= s.aperture_radius:
                        worst = max(worst, abs(p.Z - (s.origin[2] + surface_sag(s, r))))
                        samples += 1
        out[f"profile{side}"] = (worst if samples else None, samples)
    return out
