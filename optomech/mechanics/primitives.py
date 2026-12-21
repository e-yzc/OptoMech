"""The collision check without a CAD kernel (the quick one, for a search): optics as boxes around their glass, the hardware
shapes of the stacks, keep-outs and the breadboard, compared as upright boxes and cylinders by penetration depth;
what leaves the table; chief rays that pass through hardware."""

from __future__ import annotations

import math
from typing import cast, overload

import numpy as np

from ..parts import catalog
from .shapes import _TOL, TOUCH_MM, PartRef, Shape, _corners, _segment_hits, describe, penetration, upright

# Parts of one element that are made to touch, shared by the primitive and CAD collision checks: the optic
# sits in its mount (or camera), the post screws into the mount and slides in its holder, the holder stands on its
# base, a laser box on its stand. A thread adapter sits inside what it joins.
MATED = {frozenset(p) for p in [("cage_rod", "cage_clamp"),  # rods pass through fitted holes
                                ("optic", "mount"), ("optic", "camera"), ("post", "mount"), ("post", "camera"),
                                ("optic", "axial_carriage"), ("post", "axial_rail"), ("axial_rail", "axial_carriage"),
                                ("xyz_back", "xy_foot"),
                                ("optic", "xy_carriage"), ("post", "xy_foot"), ("xy_back", "xy_foot"),
                                ("post", "post_holder"), ("post_holder", "base"), ("laser", "stand"),
                                ("mount", "mount"),  # the two plates of a kinematic mount
                                ("optic", "placeholder"), ("post", "placeholder")]}
_THIN = {"beamsplitter": 1.0, "detector": 1.5, "block": 3.0, "ideal_lens": 1.0, "filter": 2.0, "grating": 6.0,
         "phase_plate": 3.0, "polarizer": 2.0, "waveplate": 2.0, "faraday_rotator": 2.0}
_THIN["aom"] = 2.0  # an acousto-optic cell's housing, centred on its plane
_MIRROR_THICKNESS = 6.0  # default for mirrors without a catalog part
# Elements given by a thickness behind one flat face: a plate (filter, transmitting grating or phase plate) lies on
# the side the light leaves to, a reflecting grating or phase plate (an SLM) on the side away from the light.
PLATES = ("filter", "grating", "phase_plate", "polarizer", "waveplate")
# The polarization elements (thin ideal planes in the trace) and their bodies: a polarizer's or waveplate's is a plate
# (PLATES), a Faraday rotator's its housing, centred on its plane (CENTRED). Without a part each is 2 mm thick.
POLARIZATION_BODIES = ("polarizer", "waveplate", "faraday_rotator")
CENTRED = ("faraday_rotator", "aom")  # an acousto-optic cell's housing too
# A detector or beam dump in a housing that an optic mount holds (a photodiode): its body is the record's `thickness`
# behind the face. A camera (a record with its own `axis_height`) is drawn as its own body, and its sensor stays thin.
HOUSED = ("detector", "block")


@overload
def optic_thickness(el) -> float | None: ...
@overload
def optic_thickness(el, default: float) -> float: ...


def optic_thickness(el, default: float | None = None) -> float | None:
    """A flat optic's body along its axis (mm): the element's own `thickness` (given inline), else its record's
    `mechanical.thickness`, else default. The one reading of it: the fit in a mount's bore, the seat in a
    front-loaded mount and the collision box all use the full axial extent. A wedged plate's stated
    thickness is at its centre, so include the extra depth at its thickest rim point."""
    if el.body_thickness is not None:
        if el.edge is not None and any(el.edge.edge_slope):
            return el.body_thickness + el.outer_radius * math.hypot(*el.edge.edge_slope)
        return el.body_thickness
    if el.part:
        t = catalog.load_part(el.part)["mechanical"].get("thickness")
        if t is not None:
            return t
    return default


def body_depth(el, mech: dict) -> float:
    """How deep the body of a plate, detector or block lies behind its face (mm): its thickness (optic_thickness)
    where it gives one for a plate or a housed detector or dump, else the kind's thin default."""
    housed = el.type in HOUSED and "axis_height" not in mech
    return optic_thickness(el, _THIN[el.type]) if el.type in PLATES or housed else _THIN[el.type]


def reflecting_plate(el) -> bool:
    """A grating or phase plate that reflects: its substrate lies behind the face, as a mirror's."""
    return el.type in ("grating", "phase_plate") and el.surfaces[0].kind == "phase_mirror"


def _checked(a: PartRef, b: PartRef) -> bool:
    """Whether a pair of bodies should not overlap."""
    if a.owner != b.owner:
        return True
    return "adapter" not in (a.role, b.role) and frozenset((a.role, b.role)) not in MATED


def optic_envelope(el) -> Shape | None:
    """An upright box around the glass (or body) of an element, None for a monitor. The glass is a cylinder about the
    element axis between two planes; the box is that cylinder's exact bounding box in the frame turned by the axis
    yaw, so it is tight for an axis in the table plane. A cube uses its actual corners."""
    from ..scene import surface_sag

    if el.type == "monitor":
        return None
    if el.footprint is not None:
        from . import _mirror_backing

        return upright(_mirror_backing(el))
    u = el.axis
    flat = math.hypot(u[0], u[1])
    yaw = math.atan2(u[1], u[0]) if flat > 1e-9 else 0.0
    if el.type == "prism":  # its corners' bounding box in the frame turned by the axis yaw
        return _prism_box(el, yaw)
    if el.cube_side is not None:
        side = el.cube_side
        if u[2] == 0:  # the faces are at 45 deg to the splitting plane's normal
            return Shape(el.name, "optic", el.part, el.position, (side, side, side), yaw + math.pi / 4)
        return _tilted_cube_box(el, side)
    mech = catalog.load_part(el.part)["mechanical"] if el.part else {}
    a = el.outer_radius
    s0 = el.surfaces[0]
    if el.type == "lens":
        s1, s2 = el.surfaces[0], el.surfaces[-1]
        t = math.dist(s1.origin, s2.origin)
        z0, z1 = el.edge.edge_span
        z0, z1 = min(-t / 2, z0), max(t / 2, z1)
    elif el.type in ("mirror", "beamsplitter") or reflecting_plate(el):
        depth = optic_thickness(el, _MIRROR_THICKNESS if el.type == "mirror" else _THIN[el.type])
        # the face's sag over its radius (a conic's grows to the rim; aspheric terms may turn it back before)
        sags = [surface_sag(s0, a * i / 16) for i in range(17)] if s0.asphere else [surface_sag(s0, a)]
        z0, z1 = min(0.0, *sags) - depth, max(0.0, *sags)
    elif el.type in CENTRED:  # a housing about its plane
        z1 = optic_thickness(el, _THIN[el.type]) / 2
        z0 = -z1
    else:  # detector, block, filter, transmitting grating or phase plate, ideal lens: the body lies behind the face
        z0, z1 = 0.0, body_depth(el, mech)
    half, mid = (z1 - z0) / 2, (z0 + z1) / 2
    centre = tuple(p + c * mid for p, c in zip(el.position, u))
    up, along = abs(u[2]), flat  # the axis in the yawed frame is (flat, 0, u_z)
    size = (2 * (along * half + a * up), 2 * a, 2 * (up * half + a * along))
    return Shape(el.name, "optic", el.part, centre, size, yaw)


def _tilted_cube_box(el, side: float) -> Shape:
    """Minimum-area upright envelope. A side of its footprint follows a projected cube edge."""
    x, y, z = np.asarray(el.surfaces[0].frame)
    edges = side * np.array([(z + x) / math.sqrt(2), (z - x) / math.sqrt(2), y])
    # The extent on each box axis is the sum of absolute projections of the three edge vectors.
    candidates = []
    for a, b, _ in edges:
        if a == b == 0:
            continue
        yaw = math.atan2(b, a)
        c, s = math.cos(yaw), math.sin(yaw)
        size = np.abs(edges @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]).sum(axis=0)
        candidates.append((size[0] * size[1], yaw, size))
    _, yaw, size = min(candidates, key=lambda item: item[0])
    return Shape(el.name, "optic", el.part, el.position, tuple(size.tolist()), yaw)


def _prism_box(el, yaw: float) -> Shape:
    """The upright box, turned by yaw, around a prism's corners."""
    from ..scene import prism_corners

    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(p[0] * c + p[1] * s, -p[0] * s + p[1] * c, p[2]) for p in prism_corners(el)]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    u, v, w = ((a + b) / 2 for a, b in zip(lo, hi))
    size = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    return Shape(el.name, "optic", el.part, (u * c - v * s, u * s + v * c, w), size, yaw)


def prism_footprint(el) -> tuple[tuple[float, float], float]:
    """Where a prism table sits under a prism: the middle of the prism's outline (its area centroid at the element's
    position, in the table plane) and the height of the prism's lowest corner, which rests on the table."""
    from ..scene import prism_corners, prism_frame

    pts = [p for p in el.surfaces[-2].aperture.points]  # the top end: (b, a), the outline in the element frame
    area = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        w = x0 * y1 - x1 * y0
        area, cx, cy = area + w, cx + (x0 + x1) * w, cy + (y0 + y1) * w
    b, a = cx / (3 * area), cy / (3 * area)
    ex, _, ez = prism_frame(el)
    middle = [el.position[i] + b * ex[i] + a * ez[i] for i in range(3)]
    return (middle[0], middle[1]), min(p[2] for p in prism_corners(el))


def table_slab(built: dict) -> Shape | None:
    t = built["table"]
    if not t:
        return None
    (cx, cy), (sx, sy) = t["corner"], t["size"]
    return Shape("table", "table", t["part"], (cx + sx / 2, cy + sy / 2, t["top_z"] - t["thickness"] / 2),
                 (sx, sy, t["thickness"]), 0.0)


def _keepout_shapes(keepouts) -> list[Shape]:
    out = []
    for i, k in enumerate(keepouts or []):
        c, s = k["center"], k["size"]
        out.append(Shape(k.get("name", f"keepout{i + 1}"), "obstacle", None,
                         cast(tuple[float, float, float], tuple(float(v) for v in c)),
                         cast(tuple[float, float, float], tuple(float(v) for v in s)),
                         math.radians(float(k.get("yaw_deg", 0.0)))))
    return out


def primitive_bodies(scene, built: dict | None = None, keepouts=()) -> list[Shape]:
    """Every body the primitive collision check compares: the optic envelopes, the hardware shapes of the mount stacks
    (thread adapters left out: they sit inside what they join), laser boxes, the scene's obstacles and any extra
    keep-out boxes. The breadboard is separate (table_slab)."""
    from . import build

    built = build(scene) if built is None else built
    bodies = [e for e in (optic_envelope(el) for el in scene.elements) if e is not None]
    if scene.cages:
        # A rectangular chip rests on its edges. Its circumscribed circle would penetrate both jaws.
        chips = {el.name: el.aperture.size for el in scene.elements if el.type == "detector"
                 and any(el.name in members for members in scene.cages.values())}
        for body in bodies:
            if body.owner in chips:
                w, h = chips[body.owner]
                body.size = (body.size[0], 2 * w, 2 * h)
    bodies += [upright(s) for s in built["shapes"] if s.role != "adapter"]
    names = {s.owner for s in bodies if s.role == "obstacle"}
    bodies += [k for k in _keepout_shapes(keepouts) if k.owner not in names]
    return bodies


# The prefilter's slack (mm): a pair is dropped only when its bounds miss by more than this, far above the rounding
# of the bound arithmetic (about 1e-13 mm on a bench of a metre), so it never drops a pair the full test reports.
_PREFILTER_SLACK = 1e-6


def _near_pairs(bodies: list[Shape], touch_mm: float) -> list[tuple[int, int]]:
    """The pairs (i < j, in the order of the pairwise loop) whose penetration could exceed touch_mm: their heights
    overlap by more than touch_mm and (for touch_mm >= 0) their bounding circles in the table plane meet. A dropped
    pair cannot collide: penetration is at most the height overlap, and two footprints whose bounding circles are
    apart are apart, so their penetration is < 0 (separating axes for rectangles, the distance for discs). A negative
    touch_mm (near misses asked for) keeps every pair the heights keep."""
    n = len(bodies)
    if n < 2:
        return []
    z0 = np.array([b.center[2] - b.size[2] / 2 for b in bodies])
    z1 = np.array([b.center[2] + b.size[2] / 2 for b in bodies])
    near = np.minimum(z1[:, None] - z0[None, :], z1[None, :] - z0[:, None]) > touch_mm - _PREFILTER_SLACK
    if touch_mm >= 0:
        cx = np.array([b.center[0] for b in bodies])
        cy = np.array([b.center[1] for b in bodies])
        r = np.array([b.size[0] / 2 if b.round else math.hypot(b.size[0] / 2, b.size[1] / 2) for b in bodies])
        reach = r[:, None] + r[None, :] + _PREFILTER_SLACK
        near &= (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2 <= reach * reach
    i, j = np.nonzero(np.triu(near, 1))  # row by row: the order of the pairwise loop
    return list(zip(i.tolist(), j.tolist()))


def primitive_collisions(scene, built: dict | None = None, keepouts=(), touch_mm: float = TOUCH_MM) -> dict:
    """The collision check without a CAD kernel: every pair of bodies (primitive_bodies) that should not touch
    (MATED pairs of one element may), and every body against the breadboard slab, compared as upright boxes and
    cylinders. Hardware shapes are the boxes and cylinders the layout gives them (a ring mount is its bounding box);
    optics are the boxes around their glass. Exact for those shapes: each collision gives the penetration depth, the
    shortest move that parts the two. Depths up to touch_mm are faces that touch.

    keepouts: extra upright boxes [{name, center: [x, y, z], size: [x, y, z], yaw_deg}] that nothing may enter.
    Returns {'collisions': [...], 'bodies': count, 'max_depth_mm': deepest or 0}."""
    from . import build

    built = build(scene) if built is None else built
    bodies = primitive_bodies(scene, built, keepouts)
    found = []

    def entry(a: Shape, b: Shape, depth: float, text: str) -> dict:
        return {"a": {"element": a.owner, "role": a.role, "part": a.part},
                "b": {"element": b.owner, "role": b.role, "part": b.part},
                "overlap": True, "depth_mm": round(depth, 3), "message": text}

    # Only the pairs the prefilter keeps are tested in full (_near_pairs: it drops none that could collide), in the
    # order of the pairwise loop, so the result is that loop's.
    for i, j in _near_pairs(bodies, touch_mm):
        a, b = bodies[i], bodies[j]
        if a.role == "obstacle" and b.role == "obstacle":
            continue
        if not _checked(a, b):
            continue
        depth = penetration(a, b)
        if depth > touch_mm:
            found.append(entry(a, b, depth, f"{describe(a)[0].upper()}{describe(a)[1:]} and {describe(b)} overlap, "
                                            f"{depth:.2f} mm deep. Move one of them by at least that much."))
    slab = table_slab(built)
    if slab is not None:
        top = slab.center[2] + slab.size[2] / 2
        for a in bodies:
            if a.role == "obstacle":  # a keep-out marks space to stay out of; it may reach into the table
                continue
            if a.center[2] - a.size[2] / 2 > top - touch_mm + _PREFILTER_SLACK:  # in the slab less than touch_mm deep
                continue
            depth = penetration(a, slab)
            if depth > touch_mm:
                low = top - (a.center[2] - a.size[2] / 2)
                found.append(entry(a, slab, depth, f"{describe(a)[0].upper()}{describe(a)[1:]} reaches {low:.2f} mm into "
                                                   f"the breadboard ({slab.part}). Raise it or lower what it stands on."))
    return {"collisions": found, "bodies": len(bodies),
            "max_depth_mm": round(max((c["depth_mm"] for c in found), default=0.0), 3)}


def off_table(scene, built: dict | None = None) -> list[str]:
    """Elements and sources with a body whose footprint leaves the breadboard, by name (empty without a table)."""
    from . import build

    built = build(scene) if built is None else built
    t = built["table"]
    if not t:
        return []
    (tx, ty), (sx, sy) = t["corner"], t["size"]
    out = []
    shapes = [upright(s) for s in built["shapes"] if s.role not in ("obstacle", "adapter")]
    shapes += [e for e in (optic_envelope(el) for el in scene.elements if el.mount is not None) if e is not None]
    for s in shapes:
        pts = ([(s.center[0] + s.size[0] / 2 * math.cos(a), s.center[1] + s.size[0] / 2 * math.sin(a))
                for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2)] if s.round else _corners(s))
        if not all(tx - _TOL <= x <= tx + sx + _TOL and ty - _TOL <= y <= ty + sy + _TOL for x, y in pts):
            if s.owner not in out:
                out.append(s.owner)
    return out


def blocked_chief_rays(scene, shapes: list[Shape], segments) -> list[str]:
    """segments: (start xyz, end xyz, name of the element reached or None)."""
    positions = {el.name: el.position for el in scene.elements}
    exits = {src.name: src.position for src in scene.sources}
    out, seen = [], set()
    for start, end, target in segments:
        for s in shapes:
            # The beam leaves a laser box through its own front face.
            if s.role in ("laser", "stand") and math.dist(exits[s.owner], start) < 1e-6:
                continue
            # A ray arriving at or leaving an optic passes through that optic's own mount ring.
            if s.role in ("mount", "camera", "adapter") and min(math.dist(positions[s.owner], start), math.dist(positions[s.owner], end)) < s.size[1]:
                continue
            key = (s.owner, s.role, target)
            if key not in seen and _segment_hits(s, start, end):
                seen.add(key)
                where = f"on its way to '{target}'" if target else "leaving the setup"
                out.append(f"The chief ray {where} passes through {describe(s)}.")
    return out
