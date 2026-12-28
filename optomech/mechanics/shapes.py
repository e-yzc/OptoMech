"""The bodies of the bench as simple shapes, and their geometry: `Shape` (an upright box or cylinder, or a turned
plate), its frame, the breadboard's holes, and the tests on shapes (overlap, segment hits, penetration depth) that
the base placement, the ray blockers and the primitive collision check share."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from .._native import native
from ..geometry import Frame, Vec
from ..parts import catalog

_ROLE_WORDS = {"cage_rod": "cage rod", "cage_clamp": "cage clamp", "cage_base": "cage base", "cage_pad": "cage seating pad",
               "xyz_back": "axially sliding XY guide",
               "xy_back": "fixed XY backing", "xy_foot": "fixed XY foot", "xy_carriage": "moving XY carriage",
               "axial_rail": "fixed axial rail", "axial_carriage": "moving axial carriage",
               "fixture": "fixture body",
               "mount": "optic mount", "post": "post", "post_holder": "post holder", "base": "base",
               "placeholder": "placeholder holder", "laser": "laser box", "stand": "laser stand",
               "camera": "camera body", "adapter": "thread adapter",
               "table": "breadboard", "optic": "optic", "obstacle": "keep-out obstacle"}
_TOL = 0.05
# Depth below which two bodies only touch (faces that meet, a post standing on the table).
TOUCH_MM = _TOL


@dataclass
class Shape:
    owner: str
    role: str  # mount | camera | placeholder | adapter | post | post_holder | base | laser | stand
    part: str | None  # None for generic bodies that are not catalog parts
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # along local x, local y, z
    yaw: float  # radians, rotation of local x from world x
    round: bool = False
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)  # where the part frame origin sits (see parts.audit.FRAMES)
    # An opening for the beam: a round bore along local x through the box centre, at the height of the anchor.
    # `bore_end` closes it at that local x (measured from the box centre), as the sensor closes a camera's aperture.
    bore_radius: float = 0.0
    bore_end: float | None = None
    # A box turned out of the table plane: local x raised by `pitch` (radians) about local y, after the yaw. Only the
    # front plate of a kinematic mount is; `upright` gives the upright box around it for the primitive checks.
    pitch: float = 0.0
    # One plate of a kinematic mount whose optic is tilted: 'front' or 'back', cut from the part's body at part-frame
    # x = `split` (the front plate keeps x > split). None for a whole part.
    piece: str | None = None
    split: float = 0.0
    # Which of the bodies that share an owner, role and piece this one is (the four rods of a cage): 1, 2, ... in the
    # order `build` made them, 0 where it is the only one. `instance` is the identity this gives each body.
    number: int = 0


def instance(s) -> tuple:
    """A body's identity in its scene: (owner, role, piece), and its `number` where several share those. Distinct for
    every body of one `build`, optics and the table included (their roles are their own)."""
    key = (s.owner, s.role, s.piece)
    n = getattr(s, "number", 0)
    return (*key, n) if n else key


def number_instances(shapes: list) -> None:
    """Number the shapes that share an owner, role and piece (1, 2, ... in list order), so `instance` tells them
    apart; a shape alone keeps 0."""
    groups: dict[tuple, list] = {}
    for s in shapes:
        groups.setdefault((s.owner, s.role, s.piece), []).append(s)
    for group in groups.values():
        for n, s in enumerate(group, 1):
            s.number = n if len(group) > 1 else 0


@dataclass
class PlacedShape(Shape):
    """A blocker carried by a rigid fixture, including rotations about all three axes."""

    axes: tuple = ()
    front_surface: str | None = None


@dataclass
class ConvexShape(Shape):
    """A convex fixture whose inherited box gives its world-axis bounds."""

    vertices: tuple[Vec, ...] = ()
    faces: tuple[tuple[int, ...], ...] = ()
    planes: tuple[tuple[float, float, float, float], ...] = ()


def convex_blocker(name: str, vertices: ArrayLike, faces: Iterable[Iterable[int]]) -> ConvexShape:
    """Build an opaque convex solid from world XYZ vertices in mm and zero-based face loops."""
    from ..scene.values import NUMBER_MAX

    if not isinstance(name, str) or not name.strip():
        raise ValueError("convex blocker needs a nonempty name")
    who = f"convex blocker '{name}'"
    raw = np.asarray(vertices)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 4 or raw.dtype.kind not in "iuf":
        raise ValueError(f"{who}: vertices must give at least four finite XYZ points in mm")
    points = np.asarray(raw, dtype=float)
    if not np.isfinite(points).all() or np.max(np.abs(points)) > NUMBER_MAX:
        raise ValueError(f"{who}: vertex coordinates must be finite and at most {NUMBER_MAX:g} mm in magnitude")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f"{who}: vertex coordinates must be distinct")
    try:
        loops = [tuple(face) for face in faces]
    except TypeError as exc:
        raise ValueError(f"{who}: faces must be loops of vertex indices") from exc
    if len(loops) < 4:
        raise ValueError(f"{who}: faces must enclose a three-dimensional solid")

    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    center = low + size / 2
    local = points - center
    interior = local.mean(axis=0)
    tol = max(1e-9, 4 * np.spacing(np.max(np.abs(points))))
    loops_out = []
    planes = []
    edges: Counter[tuple[int, int]] = Counter()
    used: set[int] = set()
    for i, loop in enumerate(loops):
        if (
            len(loop) < 3
            or not all(isinstance(j, Integral) and not isinstance(j, bool) and 0 <= j < len(points) for j in loop)
            or len(set(loop)) != len(loop)
        ):
            raise ValueError(f"{who}: face {i} needs at least three distinct zero-based vertex indices")
        polygon = local[list(loop)]
        shifted = polygon - polygon[0]
        normal = np.cross(shifted, np.roll(shifted, -1, axis=0)).sum(axis=0)
        length = np.linalg.norm(normal)
        if length <= tol * np.linalg.norm(np.ptp(polygon, axis=0)):
            raise ValueError(f"{who}: face {i} has no area")
        normal /= length
        offset = float(polygon[0] @ normal)
        if np.max(np.abs(polygon @ normal - offset)) > tol:
            raise ValueError(f"{who}: face {i} is not planar")
        depth = offset - interior @ normal
        if abs(depth) <= tol:
            raise ValueError(f"{who}: faces must enclose a nondegenerate solid")
        if depth < 0:
            loop = loop[::-1]
            polygon = polygon[::-1]
            normal = -normal
            offset = -offset
        if np.any(local @ normal > offset + tol):
            raise ValueError(f"{who}: face {i} does not bound a convex solid")
        for j, (start, end) in enumerate(zip(polygon, np.roll(polygon, -1, axis=0))):
            edge = end - start
            others = np.delete(polygon, [j, (j + 1) % len(polygon)], axis=0)
            if np.any(np.cross(edge, others - start) @ normal <= tol * np.linalg.norm(edge)):
                raise ValueError(f"{who}: face {i} must be a convex polygon in boundary order")
        edges.update(zip(loop, loop[1:] + loop[:1]))
        used.update(loop)
        loops_out.append(loop)
        planes.append((*normal.tolist(), offset))
    if len(used) != len(points) or any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise ValueError(f"{who}: faces must form a closed boundary using every vertex")

    origin = cast(Vec, tuple(center.tolist()))
    return ConvexShape(name, "fixture", None, origin, cast(Vec, tuple(size.tolist())), 0.0, anchor=origin,
                       vertices=tuple(map(tuple, points.tolist())), faces=tuple(loops_out), planes=tuple(planes))


def box_from_frame(owner: str, placement: Frame, size: Vec, *, role: str = "obstacle") -> PlacedShape:
    """A box centred at the frame origin, with full dimensions along its local x, y and z in mm."""
    if len(size) != 3 or not all(math.isfinite(v) and v > 0 for v in size):
        raise ValueError("box size must contain three positive finite full lengths in mm")
    return PlacedShape(owner, role, None, placement.origin, cast(Vec, tuple(size)), 0.0,
                       anchor=placement.origin, axes=placement.axes)


def rear_box(owner: str, face: Frame, footprint: tuple[float, float], thickness: float, *,
             side: int = -1, role: str = "obstacle", front_surface: str | None = None) -> PlacedShape:
    """A box with one face at local z = 0, extending along local -z (side=-1) or +z (side=1).

    Footprint gives full X and Y lengths in mm. A -z backing can name its coincident optical surface to give
    that face precedence over the box at the shared front boundary.
    """
    if side not in (-1, 1) or (front_surface is not None and side != -1):
        raise ValueError("rear box side must be -1 or 1; a named front surface requires side=-1")
    if len(footprint) != 2:
        raise ValueError("rear box footprint must be a width and height in mm")
    center = cast(Vec, tuple(face.point_to_world((0, 0, side * thickness / 2)).tolist()))
    box = box_from_frame(owner, Frame(center, face.axes), (*footprint, thickness), role=role)
    box.anchor = face.origin
    box.front_surface = front_surface
    return box


def frame(s: Shape) -> tuple[tuple[float, float, float], ...]:
    """The local x, y and z axes of a shape in world coordinates."""
    if isinstance(s, PlacedShape):
        return s.axes
    cy, sy, cp, sp = math.cos(s.yaw), math.sin(s.yaw), math.cos(s.pitch), math.sin(s.pitch)
    return (cp * cy, cp * sy, sp), (-sy, cy, 0.0), (-sp * cy, -sp * sy, cp)


def upright(s: Shape) -> Shape:
    """The shape itself when it is upright, else the upright box (same yaw and centre) around it."""
    if isinstance(s, ConvexShape):
        return Shape(s.owner, s.role, s.part, s.center, s.size, 0.0, anchor=s.anchor, piece=s.piece, number=s.number)
    if isinstance(s, PlacedShape):
        size = cast(Vec, tuple(sum(abs(a[i]) * d for a, d in zip(s.axes, s.size)) for i in range(3)))
        return Shape(s.owner, s.role, s.part, s.center, size, 0.0, anchor=s.anchor, piece=s.piece, number=s.number)
    if s.pitch == 0.0:
        return s
    cp, sp = abs(math.cos(s.pitch)), abs(math.sin(s.pitch))
    size = (cp * s.size[0] + sp * s.size[2], s.size[1], sp * s.size[0] + cp * s.size[2])
    return Shape(s.owner, s.role, s.part, s.center, size, s.yaw, s.round, s.anchor, s.bore_radius, s.bore_end,
                 piece=s.piece, split=s.split, number=s.number)


class PartRef(Protocol):
    """The fields shared by a primitive, a CAD item and its finished body."""
    owner: str
    role: str
    part: str | None
    piece: str | None


def describe(s: PartRef) -> str:
    if s.role == "table":
        return f"the breadboard ({s.part})"
    if s.role == "obstacle":
        return f"the keep-out obstacle '{s.owner}'"
    what = _ROLE_WORDS[s.role]
    n = getattr(s, "number", 0)
    if n:  # one of several alike (a cage's rods): which, and where it stands
        at = getattr(s, "center", None) or getattr(getattr(s, "bounds", None), "center", None)
        what += f" {n}" + (f" (at [{at[0]:.4g}, {at[1]:.4g}] mm)" if at is not None else "")
    if s.piece is not None:
        what = f"{s.piece}{' plate' if s.piece in ('front', 'back') else ''} of the {what}"
    return f"the {what} of '{s.owner}'" + (f" ({s.part})" if s.part else "")


# ---------------------------------------------------------------- table


def table_geometry(scene) -> dict | None:
    if scene.table is None:
        return None
    record = catalog.load_part(scene.table["part"], "breadboard")
    m = record["mechanical"]
    cx, cy = (float(v) for v in scene.table.get("corner", [0, 0]))
    nx = int((m["size"][0] - 2 * m["hole_inset"]) // m["pitch"]) + 1
    ny = int((m["size"][1] - 2 * m["hole_inset"]) // m["pitch"]) + 1
    return {
        "part": record["part_number"], "corner": [cx, cy], "size": list(m["size"]), "thickness": m["thickness"],
        "pitch": m["pitch"], "first_hole": [cx + m["hole_inset"], cy + m["hole_inset"]], "holes": [nx, ny], "top_z": 0.0,
    }


def _holes(t: dict):
    for i in range(t["holes"][0]):
        for j in range(t["holes"][1]):
            yield (t["first_hole"][0] + i * t["pitch"], t["first_hole"][1] + j * t["pitch"])


# ---------------------------------------------------------------- geometry tests


def _corners(s: Shape):
    c, sn, hx, hy = math.cos(s.yaw), math.sin(s.yaw), s.size[0] / 2, s.size[1] / 2
    return [(s.center[0] + c * a - sn * b, s.center[1] + sn * a + c * b) for a, b in ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy))]


def _collide(a: Shape, b: Shape) -> bool:
    """Whether two upright boxes overlap. Used as the first pass of the collision check."""
    # An optic's box can end exactly at the face. Even a sub-tolerance penetration
    # across that face can exceed the CAD volume threshold. Keep it for the solid check.
    tol = 0.0 if a.role == "optic" or b.role == "optic" else _TOL
    if not (a.center[2] - a.size[2] / 2 < b.center[2] + b.size[2] / 2 - tol
            and b.center[2] - b.size[2] / 2 < a.center[2] + a.size[2] / 2 - tol):
        return False
    ca, cb = _corners(a), _corners(b)
    for yaw in (a.yaw, a.yaw + math.pi / 2, b.yaw, b.yaw + math.pi / 2):
        ax = (math.cos(yaw), math.sin(yaw))
        pa = [p[0] * ax[0] + p[1] * ax[1] for p in ca]
        pb = [p[0] * ax[0] + p[1] * ax[1] for p in cb]
        if tol == 0.0:
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return False
        elif max(pa) < min(pb) + tol or max(pb) < min(pa) + tol:
            return False
    return True


def _segment_hits(s: Shape, p0, p1) -> bool:
    if isinstance(s, ConvexShape):
        px, py, pz = np.asarray(p0) - s.center
        dx, dy, dz = np.asarray(p1) - p0
        lo, hi = native.convex_span(px, py, pz, dx, dy, dz, np.asarray(s.planes, dtype=float))
        return max(lo, 0.0) < min(hi, 1.0)

    axes = frame(s)

    def local(p):
        d = [p[i] - s.center[i] for i in range(3)]
        return tuple(sum(a[i] * d[i] for i in range(3)) for a in axes)

    a, b = local(p0), local(p1)
    t0, t1 = 0.0, 1.0
    for i in range(3):
        half, d = s.size[i] / 2, b[i] - a[i]
        if abs(d) < 1e-12:
            if abs(a[i]) > half:
                return False
            continue
        lo, hi = sorted(((-half - a[i]) / d, (half - a[i]) / d))
        t0, t1 = max(t0, lo), min(t1, hi)
        if t0 > t1:
            return False
    return True


# ---------------------------------------------------------------- penetration depth


def _local_xy(s: Shape, x: float, y: float) -> tuple[float, float]:
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = x - s.center[0], y - s.center[1]
    return c * dx + sn * dy, -sn * dx + c * dy


def _interval_overlap(a0, a1, b0, b1) -> float:
    """The shortest move along a line that parts two intervals (one inside the other included); < 0: their gap."""
    return min(a1 - b0, b1 - a0)


def _xy_penetration(a: Shape, b: Shape) -> float:
    """How far the footprints of two upright bodies overlap: the shortest move in the table plane that parts them
    (<= 0 when they are apart). Exact for rectangles (separating axes) and circles."""
    if a.round and b.round:
        return a.size[0] / 2 + b.size[0] / 2 - math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])
    if a.round != b.round:
        box, disc = (b, a) if a.round else (a, b)
        lx, ly = _local_xy(box, disc.center[0], disc.center[1])
        hx, hy, r = box.size[0] / 2, box.size[1] / 2, disc.size[0] / 2
        dx, dy = abs(lx) - hx, abs(ly) - hy
        if dx <= 0 and dy <= 0:  # the centre is inside the rectangle: push out through the nearest side
            return r + min(-dx, -dy)
        return r - math.hypot(max(dx, 0.0), max(dy, 0.0))
    ca, cb = _corners(a), _corners(b)
    depth = math.inf
    for yaw in (a.yaw, a.yaw + math.pi / 2, b.yaw, b.yaw + math.pi / 2):
        ax = (math.cos(yaw), math.sin(yaw))
        pa = [p[0] * ax[0] + p[1] * ax[1] for p in ca]
        pb = [p[0] * ax[0] + p[1] * ax[1] for p in cb]
        depth = min(depth, _interval_overlap(min(pa), max(pa), min(pb), max(pb)))
    return depth


def penetration(a: Shape, b: Shape) -> float:
    """The penetration depth of two upright bodies (boxes turned about z, or upright cylinders), in mm: the shortest
    translation that parts them, <= 0 when they are apart. Both are prisms along z, so it is the smaller of the
    overlap of their heights and the overlap of their footprints."""
    dz = _interval_overlap(a.center[2] - a.size[2] / 2, a.center[2] + a.size[2] / 2,
                           b.center[2] - b.size[2] / 2, b.center[2] + b.size[2] / 2)
    if dz <= 0:
        return dz
    return min(dz, _xy_penetration(a, b))
