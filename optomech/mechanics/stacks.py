"""Mount stacks, one element at a time: the scene's mount entries checked against the catalog (`validate`), what an
optic mount holds (cube platforms, retaining-ring bores, clamp holders), the reach of a post in its holder, the
offsets of a mount from its optic, and the shapes of the parts that are not plain boxes on the post (clamp holders,
the two plates of a tilted kinematic mount, laser boxes on their stands)."""

from __future__ import annotations

import math
from typing import cast

from .._native import native
from ..parts import catalog
from ..parts.interfaces import (
    NOMINAL_MM,
    ROUNDING_MM,
    adapter_threads,
    attachment_thread,
    carrier_thread,
    post_thread,
    support_error,
)
from . import objectives
from .primitives import HOUSED, POLARIZATION_BODIES, optic_envelope, optic_thickness, profile_span
from .shapes import _TOL, Shape, upright

MIN_ENGAGEMENT_MM = 10.0  # least post length that must sit inside the holder
MOUNT_KEYS = {"optic_mount": "mount", "post": "post", "post_holder": "post_holder", "base": "base", "adapter": "adapter",
              "objective_adapter": "objective_adapter", "cell_adapter": "cell_adapter"}
_REQUIRED_MOUNT_KEYS = {"post", "post_holder"}


# ---------------------------------------------------------------- validation


def validate(scene) -> None:
    """Raise SceneError for mount and table mistakes that are visible without tracing."""
    from ..scene import SceneError
    from ..scene.fiber_ports import hardware_scene

    scene = hardware_scene(scene)
    table = scene.table
    if table is not None:
        unknown = set(table) - {"part", "corner"}
        if unknown or "part" not in table:
            raise SceneError(f"table: needs 'part' and optionally 'corner: [x, y]'; unknown keys {sorted(unknown)}")
        corner = table.get("corner", [0, 0])
        if not (isinstance(corner, (list, tuple)) and len(corner) == 2):
            raise SceneError(f"table: 'corner' must be [x, y] in mm, got {corner!r}")
        try:
            board = catalog.load_part(table["part"], "breadboard")
        except catalog.CatalogError as e:
            raise SceneError(f"table: {e}") from None

    for el in scene.elements:
        if getattr(el, "base_deg", None) is not None and "base" not in (el.mount or {}):
            raise SceneError(f"element '{el.name}': 'base_deg' turns the mounting base of its stack, and its mount has "
                             "no 'base'. Add one to 'mount' (such as BA1S/M) or drop 'base_deg'")
        if el.mount is None:
            continue
        who = f"element '{el.name}' mount"
        if cell_lens(el) and not el.mount.get("optic_mount"):
            raise SceneError(f"{who}: {el.part} is supplied in a cell and needs a threaded carrier.")
        if "cell_adapter" in el.mount and not cell_lens(el):
            raise SceneError(f"{who}: cell_adapter requires a threaded lens cell")
        if objectives.is_objective(el):
            if not {"objective_adapter", "optic_mount"} <= set(el.mount):
                raise SceneError(f"{who}: objective thread requires objective_adapter and optic_mount")
        elif "objective_adapter" in el.mount:
            raise SceneError(f"{who}: objective_adapter requires a catalog objective")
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
        issue = support_error(parts["post"], parts["post_holder"], parts.get("base"), board)
        if issue:
            raise SceneError(f"{who}: {issue}")
        if "optic_mount" in parts:
            top, stud = carrier_thread(parts["optic_mount"]), post_thread(parts["post"])
            if "adapter" in parts:
                inner, outer = adapter_threads(parts["adapter"])
                if (inner and stud and inner != stud) or (top and outer and top != outer):
                    raise SceneError(f"{who}: adapter threads do not match the mount and post.")
            elif top and stud and top != stud:
                raise SceneError(f"{who}: incompatible mount and post threads ({top} and {stud}).")
            _check_optic_mount(el, el.mount["optic_mount"], parts["optic_mount"]["mechanical"], who)
        elif not _self_mounting(el):
            held = holders(el)
            if held or el.part is None:
                such = f" {', '.join(held)} hold{'s' if len(held) == 1 else ''} it." if held else ""
                raise SceneError(f"{who}: needs an 'optic_mount'. Only a part with its own mounting tap, such as a "
                                 "camera, can sit on a post directly, and a catalog part that no compatible mount "
                                 f"holds stands on a placeholder holder.{such}")


def cell_lens(el) -> bool:
    return bool(el.type == "lens" and el.part and "cell_thread" in catalog.load_part(el.part)["mechanical"])


def _check_optic_mount(el, pn: str, m: dict, who: str) -> None:
    """Raise SceneError where optic mount `pn` (record mechanical `m`) cannot hold the element."""
    from ..scene import SceneError

    if cell_lens(el):
        from .cells import fit

        fit(el, m)
        return
    if objectives.is_objective(el):
        objectives.check_carrier(el, m, who)
        return
    if el.type == "detector" and el.part and catalog.load_part(el.part)["kind"] == "fiber_mount":
        plate = catalog.load_part(el.part)["mechanical"]
        if ("thread_ring_thickness" not in m or plate["external_thread"] != m.get("internal_thread") or "thread_seat_x" not in m
                or plate["plate_thickness"] > m["thickness"]/2 - m["thread_seat_x"] + ROUNDING_MM):
            raise SceneError(f"{who}: {pn} needs a verified {plate['external_thread']} thread and seat for {el.part}")
        return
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
    if "optic_diameter_range" in m:
        lo, hi = m["optic_diameter_range"]
        fits = lo - ROUNDING_MM - 1e-9 <= el.diameter <= hi + ROUNDING_MM + 1e-9
        sizes = f"{lo:g} to {hi:g}"
    else:
        fits = any(abs(d - el.diameter) <= NOMINAL_MM + 1e-9 for d in holds)
        sizes = " or ".join(f"{d:g}" for d in holds)
    if el.type != "prism" and not fits:
        raise SceneError(f"{who}: {pn} holds {sizes} mm optics, but '{el.name}' is {el.diameter:g} mm")
    _check_fit(el, pn, m, who)


def holders(el) -> list[str]:
    """Optic mounts of the correct size, keeping generated and commercial parts separate."""
    from ..scene import SceneError

    synthetic = catalog.is_synthetic(el.part or el.mount["post_holder"])
    found = []
    for rec in catalog.list_parts("mount"):
        if bool(rec["source"].get("synthetic")) != synthetic:
            continue
        try:
            _check_optic_mount(el, rec["part_number"], rec["mechanical"], "")
        except SceneError:
            continue
        found.append(rec["part_number"])
    return sorted(found)


# ---------------------------------------------------------------- placeholder holder

PLACEHOLDER_HEIGHT_MM = native.PLACEHOLDER_HEIGHT_MM  # the block under the body


def placeholder(el) -> bool:
    """Whether a mounted element stands on a placeholder holder: a catalog part given no 'optic_mount' that has no
    tap of its own and that no compatible mount holds (validate refuses any other element without one)."""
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


def lens_contacts(el, mount: dict) -> tuple[float, float]:
    """Signed contact planes from the lens midpoint, ordered along the optic axis."""
    front, back = el.surfaces[0], el.surfaces[-1]
    half = math.dist(front.origin, back.origin) / 2
    outer = el.outer_radius
    if el.part:
        outer -= catalog.load_part(el.part)["mechanical"].get("flat_rim_width", 0.)
    opening = mount.get("clear_aperture", mount["optic_diameter"])
    shoulder = min(outer, mount.get("shoulder_aperture", opening) / 2)
    ring = min(outer, mount.get("ring_aperture", opening) / 2)
    return (profile_span(front, shoulder, outer)[0] - half,
            profile_span(back, ring, outer)[1] + half)


def retention_warning(el, mount: dict) -> str | None:
    """Check axial overlap with the actual rim. This does not predict preload."""
    if el.type != "lens" or "shoulder_x" not in mount:
        return None
    if cell_lens(el):
        return None
    if "ring_thickness" in mount:
        front, rear = lens_contacts(el, mount)
        if mount["shoulder_x"] + rear - front + mount["ring_thickness"] > mount["thickness"]/2 + ROUNDING_MM:
            return "The retaining ring projects beyond the mount. Verify thread engagement."
    if "screw_tip_diameter" in mount:
        left, right = lens_contacts(el, dict(mount, shoulder_aperture=el.diameter, ring_aperture=el.diameter))
        centre = lens_contacts(el, mount)[0] + mount["screw_from_shoulder"]
        lands = catalog.load_part(el.part)["mechanical"].get("rim_lands") if el.part else None
        if lands and el.lens_flipped:
            lands = [(-b, -a) for a, b in reversed(lands)]
        margin = max(min(centre - a, b - centre) for a, b in (lands or [(left, right)]))
        if margin + mount["screw_tip_diameter"]/2 <= 0:
            return "The set screw has no overlap with the lens rim. Use a different carrier."
        if margin < -ROUNDING_MM:
            return "The set screw centre misses the lens rim. Choose another carrier or verify retention."
        if margin < mount["screw_tip_diameter"]/2 - ROUNDING_MM:
            return "The set screw tip only partly covers the lens rim. Check bevel clearance."
    return None


def held_thickness(el, mount_mech: dict) -> tuple[float, str] | None:
    """How much of the optic a retaining-ring mount must take along its axis, and what that is, or None where the
    record does not say. A lens is clamped near its edge: what sits in the bore is the glass outside the mount's
    opening (its clear_aperture), so it is the lens's axial extent over that ring (for a plano-convex lens a little
    more than its edge thickness; a convex face bulges out through the opening). A flat optic (HELD_FLAT: a mirror, a
    plate beamsplitter, a filter, a photodiode's housing) is its whole thickness (optic_thickness: its own
    `thickness`, else mechanical.thickness in its record)."""
    if el.type == "lens":
        front, rear = lens_contacts(el, mount_mech)
        extent = rear - front
        return extent, f"its glass between the contact planes spans {extent:.2f} mm"
    if el.type in HELD_FLAT:
        held = optic_thickness(el)
        return (float(held), f"it is {float(held):g} mm thick") if held else None
    return None


def contact_thickness(el) -> float | None:
    """The glass at the rim, distinct from the maximum axial extent inside the retaining annulus."""
    if el.type == "lens" and el.part:
        return catalog.load_part(el.part)["mechanical"].get("edge_thickness")
    return optic_thickness(el) if el.type in HELD_FLAT else None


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
    minimum = m.get("min_optic_thickness")
    held = held_thickness(el, m) if limit is not None or minimum is not None else None
    if minimum is not None:
        contact = contact_thickness(el)
        if contact is not None and contact < minimum - ROUNDING_MM - 1e-9:
            raise SceneError(f"{who}: {mount_pn} needs at least {minimum:g} mm thickness at the edge, "
                             f"but '{el.name}' has {contact:g} mm")
    if held is not None and limit is not None and held[0] > limit + 0.05:  # held is None where limit is
        raise SceneError(f"{who}: '{el.name}' does not fit {mount_pn}, which takes optics up to {limit:g} mm thick: "
                         f"{held[1]}. Choose a thinner optic or a mount that takes it")


# ---------------------------------------------------------------- assemblies


def _height_range(z0: float, base_t: float, holder: dict, post: dict, axis_height: float) -> tuple[float, float]:
    lo, hi = native.height_range(z0, base_t, holder["height"], holder["bore_depth"], post["length"], axis_height)
    return lo, hi


def _alternatives(z_axis: float, z0: float, base_t: float, axis_height: float, stack: dict) -> list[str]:
    """Preserve both interfaces when replacing a post and holder to reach a different height."""
    holder, post = stack["post_holder"], stack["post"]
    holders = [(r["part_number"], r["mechanical"]["height"], r["mechanical"]["bore_depth"])
               for r in catalog.list_parts("post_holder", holder["vendor"])
               if attachment_thread(r, "base_thread") == attachment_thread(holder, "base_thread")]
    posts = [(r["part_number"], r["mechanical"]["length"], 0.) for r in catalog.list_parts("post", post["vendor"])
             if post_thread(r) == post_thread(post)]
    return list(native.support_alternatives(z_axis, z0, base_t, axis_height, holders, posts))


def _self_mounting(el) -> bool:
    """A part that carries its own mounting tap (a camera) takes the place of the optic mount."""
    return el.part is not None and "axis_height" in catalog.load_part(el.part)["mechanical"]


def _mount_offsets(el, mount: dict) -> tuple[float, float]:
    """Distances along the element axis from the element position to the centre of the mount
    body and to the post axis. A mount with `seat_depth` holds the optic in a bore at its front;
    a camera gives both offsets from its sensor."""
    thickness = mount.get("thickness", 0.)
    if cell_lens(el):
        from .cells import carrier_offset

        body = carrier_offset(el, mount)
        return body, body
    if objectives.is_objective(el):
        body = objectives.carrier_offset(el, mount)
        return body, body + thickness/2 - mount.get("post_offset", thickness/2)
    if el.type == "detector" and el.part and "thread_seat_x" in mount:
        plate = catalog.load_part(el.part)
        if plate["kind"] == "fiber_mount":
            body = plate["mechanical"]["plate_front_x"] - mount["thread_seat_x"]
            return body, body + thickness/2 - mount.get("post_offset", thickness/2)
    if el.type == "lens" and "shoulder_x" in mount:
        front, _ = lens_contacts(el, mount)
        body = front - mount["shoulder_x"]
        return body, body + thickness / 2 - mount.get("post_offset", thickness / 2)
    optic = optic_thickness(el) if "seat_depth" in mount else None
    body, post = native.mount_offsets(thickness, mount.get("seat_depth", math.nan),
                                      mount.get("post_offset", thickness / 2), mount.get("tap_offset", math.nan),
                                      mount.get("body_offset", 0.), optic or 0.)
    return body, post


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
    bodies = native.clamp_bodies(m, el.position, el.axis, across, up, z_bottom)
    shapes = [Shape(el.name, "mount", pn, *body) for body in bodies]
    for shape, piece in zip(shapes, ("bottom arm", "top arm", "rods"), strict=True):
        shape.piece = piece
    return shapes, shapes[0].anchor[:2]


def _laser_boxes(scene, table: dict | None, out: dict) -> None:
    """A source with a `body` is a plain box behind the beam exit, on a plain stand down to the table.
    Both are placeholders for a real laser and its mounting, so they claim space but are not parts.
    The box turns with the source (yaw and pitch): its front face is the plane the rays start on, so it never stops
    its own beam. The stand stays upright under it. Without a table the box is made alone: no stand, no table checks."""
    for src in scene.sources:
        if src.body is None:
            continue
        box, support, notes = native.laser_support(src.name, src.position, src.frame[2], src.body, table)
        out["shapes"].append(Shape(src.name, "laser", None, *box))
        out["diagnostics"].extend(notes)
        if support is not None:
            out["shapes"].append(Shape(src.name, "stand", None, *support))


def _kinematic_plates(whole: Shape, front_t: float, pitch: float, pivot, clearance: float = 0.) -> list[Shape]:
    """A kinematic mount's body as its back plate, upright on the post, and its front plate, which carries the optic
    and turns with it by `pitch` about the optic centre (`pivot`). The front plate is the front `front_t` of the body;
    both keep the bore. A modeled gimbal clearance recesses the front of the fixed plate.
    With zero clearance and pitch their union is the original body."""
    split = whole.size[0] / 2 - front_t
    back, front = native.kinematic_plates(whole, front_t, pitch, pivot, clearance)
    fixed = Shape(whole.owner, whole.role, whole.part, *back)
    moving = Shape(whole.owner, whole.role, whole.part, *front)
    fixed.piece, fixed.split = "back", split - clearance
    moving.piece, moving.split = "front", split
    return [fixed, moving]
