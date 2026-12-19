"""The bodies of the bench as simple shapes, and their geometry: `Shape` (an upright box or cylinder, or a turned
plate), its frame, the breadboard's holes, and the tests on shapes (overlap, segment hits, penetration depth) that
the base placement, the ray blockers and the primitive collision check share."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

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


def frame(s: Shape) -> tuple[tuple[float, float, float], ...]:
    """The local x, y and z axes of a shape in world coordinates."""
    if isinstance(s, PlacedShape):
        return s.axes
    cy, sy, cp, sp = math.cos(s.yaw), math.sin(s.yaw), math.cos(s.pitch), math.sin(s.pitch)
    return (cp * cy, cp * sy, sp), (-sy, cy, 0.0), (-sp * cy, -sp * sy, cp)


def upright(s: Shape) -> Shape:
    """The shape itself when it is upright, else the upright box (same yaw and centre) around it."""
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
    if not (a.center[2] - a.size[2] / 2 < b.center[2] + b.size[2] / 2 - _TOL and b.center[2] - b.size[2] / 2 < a.center[2] + a.size[2] / 2 - _TOL):
        return False
    ca, cb = _corners(a), _corners(b)
    for yaw in (a.yaw, a.yaw + math.pi / 2, b.yaw, b.yaw + math.pi / 2):
        ax = (math.cos(yaw), math.sin(yaw))
        pa = [p[0] * ax[0] + p[1] * ax[1] for p in ca]
        pb = [p[0] * ax[0] + p[1] * ax[1] for p in cb]
        if max(pa) < min(pb) + _TOL or max(pb) < min(pa) + _TOL:
            return False
    return True


def _segment_hits(s: Shape, p0, p1) -> bool:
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
