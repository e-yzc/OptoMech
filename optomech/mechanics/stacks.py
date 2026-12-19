"""Mount stacks, one element at a time: the scene's mount entries checked against the catalog (`validate`), what an
optic mount holds (cube platforms, retaining-ring bores, clamp holders), the reach of a post in its holder, the
offsets of a mount from its optic, and the shapes of the parts that are not plain boxes on the post (clamp holders,
the two plates of a tilted kinematic mount, laser boxes on their stands)."""

from __future__ import annotations

import math
from typing import cast

from ..parts import catalog
from .primitives import HOUSED, POLARIZATION_BODIES, optic_envelope, optic_thickness
from .shapes import _TOL, Shape, _corners, frame, upright

MIN_ENGAGEMENT_MM = 10.0  # least post length that must sit inside the holder
MOUNT_KEYS = {"optic_mount": "mount", "post": "post", "post_holder": "post_holder", "base": "base", "adapter": "adapter"}
_REQUIRED_MOUNT_KEYS = {"post", "post_holder"}


# ---------------------------------------------------------------- validation


def validate(scene) -> None:
    """Raise SceneError for mount and table mistakes that are visible without tracing."""
    from ..scene import SceneError

    table = scene.table
    if table is not None:
        unknown = set(table) - {"part", "corner"}
        if unknown or "part" not in table:
            raise SceneError(f"table: needs 'part' and optionally 'corner: [x, y]'; unknown keys {sorted(unknown)}")
        corner = table.get("corner", [0, 0])
        if not (isinstance(corner, (list, tuple)) and len(corner) == 2):
            raise SceneError(f"table: 'corner' must be [x, y] in mm, got {corner!r}")
        try:
            catalog.load_part(table["part"], "breadboard")
        except catalog.CatalogError as e:
            raise SceneError(f"table: {e}") from None

    for el in scene.elements:
        if getattr(el, "base_deg", None) is not None and "base" not in (el.mount or {}):
            raise SceneError(f"element '{el.name}': 'base_deg' turns the mounting base of its stack, and its mount has "
                             "no 'base'. Add one to 'mount' (such as BA1S/M) or drop 'base_deg'")
        if el.mount is None:
            continue
        who = f"element '{el.name}' mount"
        if table is None:
            raise SceneError(f"{who}: mounts need a 'table' in the scene")
        unknown = set(el.mount) - set(MOUNT_KEYS)
        missing = _REQUIRED_MOUNT_KEYS - set(el.mount)
        if unknown or missing:
            raise SceneError(f"{who}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}. Allowed: {sorted(MOUNT_KEYS)}")
        try:
            parts = {key: catalog.load_part(pn, MOUNT_KEYS[key]) for key, pn in el.mount.items()}
        except catalog.CatalogError as e:
            raise SceneError(f"{who}: {e}") from None
        if "optic_mount" in parts:
            _check_optic_mount(el, el.mount["optic_mount"], parts["optic_mount"]["mechanical"], who)
        elif not _self_mounting(el):
            held = holders(el)
            if held or el.part is None:
                such = f" {', '.join(held)} hold{'s' if len(held) == 1 else ''} it." if held else ""
                raise SceneError(f"{who}: needs an 'optic_mount'. Only a part with its own mounting tap, such as a "
                                 "camera, can sit on a post directly, and a catalog part that no mount of its vendor "
                                 f"holds stands on a placeholder holder.{such}")


def _check_optic_mount(el, pn: str, m: dict, who: str) -> None:
    """Raise SceneError where optic mount `pn` (record mechanical `m`) cannot hold the element."""
    from ..scene import SceneError

    if m.get("style") == "clamp":
        clamp_extent(el, pn, m, who)
        return
    if el.type == "lens" and el.surfaces[0].aperture is not None:
        raise SceneError(f"{who}: '{el.name}' is a rectangular lens, and {pn} takes round "
                         "optics. Hold it in a clamp holder ('style: clamp' in its record, such as CH1A), or drop "
                         "its 'mount' (the lens then stands unmounted)")
    if el.type == "prism" and m.get("style") != "platform":
        raise SceneError(f"{who}: '{el.name}' is a prism, which stands on a prism table: give it a platform mount "
                         f"('style: platform' in its record, such as GPT-25) instead of {pn}")
    holds = [m["optic_diameter"], *m.get("also_holds", [])]
    if el.type != "prism" and all(abs(d - el.diameter) > 0.1 for d in holds):
        sizes = " or ".join(f"{d:g}" for d in holds)
        raise SceneError(f"{who}: {pn} holds {sizes} mm optics, but '{el.name}' is {el.diameter:g} mm")
    _check_fit(el, pn, m, who)


def holders(el) -> list[str]:
    """The optic mounts of the vendor of the element's part that hold it (of the post holder's vendor for an element
    written out in the scene), by part number."""
    from ..scene import SceneError

    vendor = catalog.load_part(el.part or el.mount["post_holder"])["vendor"]
    found = []
    for rec in catalog.list_parts("mount", vendor):
        try:
            _check_optic_mount(el, rec["part_number"], rec["mechanical"], "")
        except SceneError:
            continue
        found.append(rec["part_number"])
    return sorted(found)


# ---------------------------------------------------------------- placeholder holder

PLACEHOLDER_HEIGHT_MM = 10.0  # the block under the body


def placeholder(el) -> bool:
    """Whether a mounted element stands on a placeholder holder: a catalog part given no 'optic_mount' that has no
    tap of its own and that no mount of its vendor holds (validate refuses any other element without one)."""
    return el.mount is not None and "optic_mount" not in el.mount and el.part is not None and not _self_mounting(el)


def placeholder_holder(el) -> dict:
    """The placeholder holder of an element (see `placeholder`) in the fields of a camera's record, which a stack reads
    the same way: a block PLACEHOLDER_HEIGHT_MM tall under the element's body (optic_envelope: its footprint, under
    its middle), with the post under the block's centre. Not a part: it claims the space a holder needs and lifts the
    body to the beam, and the report and the parts list say a holder must be chosen."""
    env = upright(cast(Shape, optic_envelope(el)))
    flat = math.hypot(el.axis[0], el.axis[1])
    hx, hy = (el.axis[0] / flat, el.axis[1] / flat) if flat > 1e-9 else (1.0, 0.0)
    mid = (env.center[0] - el.position[0]) * hx + (env.center[1] - el.position[1]) * hy
    below = el.position[2] - (env.center[2] - env.size[2] / 2)  # from the body's bottom up to the element's centre
    return {"thickness": env.size[0], "width": env.size[1], "height": PLACEHOLDER_HEIGHT_MM,
            "axis_height": PLACEHOLDER_HEIGHT_MM + below, "tap_offset": mid, "body_offset": mid, "yaw": env.yaw,
            "body_mm": [round(v, 3) for v in env.size]}


def cube_side(el) -> float | None:
    """The side of a beamsplitter cube in mm. A plate may have the same aperture as a cube's diagonal."""
    return el.cube_side


# The flat optics a retaining-ring mount holds by their whole thickness (held_thickness); all but a housed detector or
# dump take a `thickness` of their own when given inline (scene.elements._PARAMS).
HELD_FLAT = ("mirror", "beamsplitter", "filter", "grating", "phase_plate", "aom", *POLARIZATION_BODIES, *HOUSED)


def held_thickness(el, mount_mech: dict) -> tuple[float, str] | None:
    """How much of the optic a retaining-ring mount must take along its axis, and what that is, or None where the
    record does not say. A lens is clamped near its edge: what sits in the bore is the glass outside the mount's
    opening (its clear_aperture), so it is the lens's axial extent over that ring (for a plano-convex lens a little
    more than its edge thickness; a convex face bulges out through the opening). A flat optic (HELD_FLAT: a mirror, a
    plate beamsplitter, a filter, a photodiode's housing) is its whole thickness (optic_thickness: its own
    `thickness`, else mechanical.thickness in its record)."""
    from ..scene import surface_sag

    if el.type == "lens":
        s1, s2 = el.surfaces[0], el.surfaces[-1]
        t = math.dist(s1.origin, s2.origin)
        outer = el.outer_radius
        inner = min(outer, mount_mech.get("clear_aperture", mount_mech["optic_diameter"]) / 2)
        rs = [inner + (outer - inner) * i / 16 for i in range(17)]
        # a cylinder's (or a toroid's) faces reach every sag from its profile's at r down to the vertex's around the ring
        if s1.cylinder or s1.curvature_y is not None or s2.curvature_y is not None:
            rs = rs + [0.0]
        extent = max(t / 2 + surface_sag(s2, r) for r in rs) - min(-t / 2 + surface_sag(s1, r) for r in rs)
        return extent, f"its glass outside the mount's {2 * inner:g} mm opening spans {extent:.2f} mm"
    if el.type in HELD_FLAT:
        held = optic_thickness(el)
        return (float(held), f"it is {float(held):g} mm thick") if held else None
    return None


def _check_fit(el, mount_pn: str, m: dict, who: str) -> None:
    """A cube sits on a platform mount and a platform mount carries only a cube; an optic in a retaining-ring mount
    must fit its bore (max_optic_thickness, see held_thickness)."""
    from ..scene import SceneError

    side = cube_side(el)
    if m.get("style") == "platform":
        if side is None and el.type != "prism":
            raise SceneError(f"{who}: {mount_pn} is a platform mount that carries a beamsplitter cube or a prism on "
                             f"top, and '{el.name}' is a {el.type}, not a cube or a prism; give it a mount with a bore for it (a lens "
                             "ring or a kinematic mount that holds its diameter)")
        return
    if side is not None:
        raise SceneError(f"{who}: '{el.name}' is a {side:g} mm beamsplitter cube; it does not fit {mount_pn}'s bore. "
                         "Give it a platform mount (one with 'style: platform' in its record, such as BSH1/M)")
    limit = m.get("max_optic_thickness")
    held = held_thickness(el, m) if limit is not None else None
    if held is not None and limit is not None and held[0] > limit + 0.05:  # held is None where limit is
        raise SceneError(f"{who}: '{el.name}' does not fit {mount_pn}, which takes optics up to {limit:g} mm thick: "
                         f"{held[1]}. Choose a thinner optic or a mount that takes it")


# ---------------------------------------------------------------- assemblies


def _height_range(z0: float, base_t: float, holder: dict, post: dict, axis_height: float) -> tuple[float, float]:
    top = z0 + base_t + holder["height"] + post["length"] + axis_height
    return (top - min(holder["bore_depth"], post["length"]), top - MIN_ENGAGEMENT_MM)


def _alternatives(z_axis: float, z0: float, base_t: float, axis_height: float, vendor: str | None = None) -> list[str]:
    """Holders and posts that reach the height, of the vendor the stack is already built from: a bench of real
    parts is not offered generated ones, nor the other way round."""
    found = []
    for holder in catalog.list_parts("post_holder", vendor):
        for post in catalog.list_parts("post", vendor):
            lo, hi = _height_range(z0, base_t, holder["mechanical"], post["mechanical"], axis_height)
            if lo <= z_axis <= hi:
                found.append((abs((lo + hi) / 2 - z_axis), f"{holder['part_number']} with {post['part_number']}"))
    return [name for _, name in sorted(found)[:3]]


def _self_mounting(el) -> bool:
    """A part that carries its own mounting tap (a camera) takes the place of the optic mount."""
    return el.part is not None and "axis_height" in catalog.load_part(el.part)["mechanical"]


def _mount_offsets(el, mount: dict) -> tuple[float, float]:
    """Distances along the element axis from the element position to the centre of the mount
    body and to the post axis. A mount with `seat_depth` holds the optic in a bore at its front;
    a camera gives both offsets from its sensor."""
    if "tap_offset" in mount:
        return mount.get("body_offset", 0.0), mount["tap_offset"]
    if "seat_depth" not in mount:
        return 0.0, 0.0
    optic_t = optic_thickness(el)
    recess = max(0.0, mount["seat_depth"] - optic_t) if optic_t else 0.0  # optic face behind the mount face
    return recess - mount["thickness"] / 2, recess - mount.get("post_offset", mount["thickness"] / 2)


def clamp_extent(el, mount_pn: str, m: dict, who: str) -> tuple[float, float]:
    """The optic's outline across the beam in the table plane and up (mm), for a clamp holder (`style: clamp`), which
    holds a rectangular lens between two arms by its top and bottom edges: the lens must be rectangular, its sides
    level and upright, and no taller than the arms open."""
    from ..scene import SceneError

    ap = el.surfaces[0].aperture if el.type == "lens" else None
    if ap is None or ap.shape != "rectangle":
        raise SceneError(f"{who}: {mount_pn} is a clamp holder for rectangular lenses (given by 'size'), and "
                         f"'{el.name}' is not one; give it a mount with a bore for it (a lens ring)")
    ex, ey, _ = el.surfaces[0].frame
    hx, hy = ap.size
    if min(abs(ex[2]), abs(ey[2])) > 1e-6:
        raise SceneError(f"{who}: {mount_pn} holds a rectangular lens by its top and bottom edges, and '{el.name}' "
                         "is turned about its axis so that no side is level; set 'cylinder_deg' to 0 or 90")
    up = 2 * (hx * abs(ex[2]) + hy * abs(ey[2]))
    across = 2 * (hx * math.hypot(ex[0], ex[1]) + hy * math.hypot(ey[0], ey[1]))
    if up > m["max_optic_height"] + _TOL:
        raise SceneError(f"{who}: '{el.name}' is {up:g} mm tall and {mount_pn} opens to {m['max_optic_height']:g} "
                         "mm; turn it ('cylinder_deg') so its shorter side stands up, or choose a smaller lens")
    return across, up


def _clamp_shapes(el, pn: str, m: dict, across: float, up: float, z_bottom: float) -> tuple[list[Shape], tuple]:
    """A clamp holder as boxes about its optic (part frame of parts.audit.CLAMP_FRAME: x along the axis out of the front, y
    from the post toward the optic, z up, the origin on the post axis where the optic rests): the bottom arm under the
    optic down to the post, the top arm on it, the rods beside it between the arms. The optic's near side sits at
    `seat_y`, its mid-plane at `seat_x`; the post stands to the right of the beam (seen along the axis). Returns the
    shapes and the post axis (x, y)."""
    flat = math.hypot(el.axis[0], el.axis[1])
    ax, ay = (el.axis[0] / flat, el.axis[1] / flat) if flat > 1e-9 else (1.0, 0.0)
    lx, ly = -ay, ax  # left of the beam: from the post toward the optic
    yaw = math.atan2(ay, ax)
    oy = m["seat_y"] + across / 2  # the optic centre in the part frame

    def world(px, py):
        return (el.position[0] + (px - m["seat_x"]) * ax + (py - oy) * lx,
                el.position[1] + (px - m["seat_x"]) * ay + (py - oy) * ly)

    rest = el.position[2] - up / 2  # where the optic rests on the bottom arm: the part-frame origin's height
    (x0, x1), (y0, y1) = m["body_x"], m["body_y"]
    cx, cy = world((x0 + x1) / 2, (y0 + y1) / 2)
    post = world(0.0, 0.0)
    anchor = (post[0], post[1], rest)
    (rx0, rx1), (ry0, ry1) = m["rods"]["x"], m["rods"]["y"]
    rx, ry = world((rx0 + rx1) / 2, (ry0 + ry1) / 2)
    top = rest + up
    shapes = [Shape(el.name, "mount", pn, (cx, cy, (z_bottom + rest) / 2), (x1 - x0, y1 - y0, rest - z_bottom), yaw,
                    anchor=anchor, piece="bottom arm"),
              Shape(el.name, "mount", pn, (cx, cy, top + m["top_height"] / 2), (x1 - x0, y1 - y0, m["top_height"]), yaw,
                    anchor=anchor, piece="top arm"),
              Shape(el.name, "mount", pn, (rx, ry, rest + up / 2), (rx1 - rx0, ry1 - ry0, up), yaw, anchor=anchor,
                    piece="rods")]
    return shapes, post


def _laser_boxes(scene, table: dict | None, out: dict) -> None:
    """A source with a `body` is a plain box behind the beam exit, on a plain stand down to the table.
    Both are placeholders for a real laser and its mounting, so they claim space but are not parts.
    The box turns with the source (yaw and pitch): its front face is the plane the rays start on, so it never stops
    its own beam. The stand stays upright under it. Without a table the box is made alone: no stand, no table checks."""
    for src in scene.sources:
        if src.body is None:
            continue
        length, width, height = src.body
        axis = src.frame[2]
        n = math.sqrt(sum(a * a for a in axis))
        flat = math.hypot(axis[0], axis[1])
        hx, hy = (axis[0] / flat, axis[1] / flat) if flat > 1e-9 else (1.0, 0.0)
        yaw = math.atan2(hy, hx)
        pitch = math.asin(max(-1.0, min(1.0, axis[2] / n)))
        x, y, z = src.position
        centre = tuple(p - a / n * length / 2 for p, a in zip(src.position, axis))
        cx, cy = centre[0], centre[1]
        box = Shape(src.name, "laser", None, centre, (length, width, height), yaw, anchor=(x, y, z), pitch=pitch)
        out["shapes"].append(box)
        if table is None:
            continue
        z0 = table["top_z"]
        (tx, ty), (sx, sy) = table["corner"], table["size"]
        if not all(tx <= px <= tx + sx and ty <= py <= ty + sy for px, py in _corners(upright(box))):
            out["diagnostics"].append(f"'{src.name}': its {length:g} mm long laser box reaches past the edge of the table. "
                                      "Move the source onto the table or shorten 'body'.")
        bottom = centre[2] - upright(box).size[2] / 2
        if bottom < z0 - _TOL:
            out["diagnostics"].append(f"'{src.name}': its laser box is {height:g} mm tall, so at a beam height of {z - z0:g} mm it "
                                      f"reaches {z0 - bottom:g} mm below the table top. Raise the beam or reduce the box height.")
        elif bottom > z0 + _TOL:
            out["shapes"].append(Shape(src.name, "stand", None, (cx, cy, (z0 + bottom) / 2), (length / 2, width / 2, bottom - z0),
                                       yaw, anchor=(cx, cy, z0)))


def _kinematic_plates(whole: Shape, front_t: float, pitch: float, pivot, clearance: float = 0.) -> list[Shape]:
    """A kinematic mount's body as its back plate, upright on the post, and its front plate, which carries the optic
    and turns with it by `pitch` about the optic centre (`pivot`). The front plate is the front `front_t` of the body;
    both keep the bore. A modeled gimbal clearance recesses the front of the fixed plate.
    With zero clearance and pitch their union is the original body."""
    t = whole.size[0]
    split = t / 2 - front_t  # part-frame x of the cut: the front plate is x in [split, t / 2]
    ex0, ey, ez0 = frame(whole)
    tilted = Shape(**{**whole.__dict__, "pitch": pitch})
    ex, _, ez = frame(tilted)

    def along(p, d):
        return tuple(p[i] + d * ex0[i] for i in range(3))

    def turned(p):  # p turned about the horizontal line through the pivot along local y
        v = [p[i] - pivot[i] for i in range(3)]
        a, b, c = (sum(v[i] * w[i] for i in range(3)) for w in (ex0, ey, ez0))
        return tuple(pivot[i] + a * ex[i] + b * ey[i] + c * ez[i] for i in range(3))

    size = whole.size
    back = Shape(**{**whole.__dict__, "center": along(whole.center, -(front_t+clearance) / 2),
                    "size": (t - front_t - clearance, *size[1:]), "piece": "back", "split": split-clearance})
    front = Shape(**{**whole.__dict__, "center": turned(along(whole.center, (t - front_t) / 2)),
                     "size": (front_t, *size[1:]), "anchor": turned(whole.anchor), "pitch": pitch,
                     "piece": "front", "split": split})
    return [back, front]
