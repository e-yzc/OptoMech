"""Mount settings measured from the installed (unadjusted) optical pose."""

from __future__ import annotations

import math
from dataclasses import replace

from ..parts import catalog
from .model import Element
from .values import SceneError, Vec, _number

ADJUSTMENT_FIELDS = frozenset({
    "adjust_yaw_deg", "adjust_pitch_deg", "adjust_post_deg", "adjust_height_mm",
    "adjust_x_mm", "adjust_y_mm", "adjust_axial_mm", "adjust_roll_deg",
})


def _pitch(axis: Vec) -> float:
    return math.atan2(axis[2], math.hypot(*axis[:2]))


def adjustment_limits(el: Element, z0: float = 0.) -> dict[str, tuple[float, float]]:
    """Absolute adjuster readings in mm and degrees, with zero at installation.

    A full-turn control uses one canonical interval, not a physical hard stop.
    Height is the change in post extension, independent of a vertical carriage.
    """
    from ..mechanics.articulation import height_range

    if not el.mount:
        return {}
    heights = height_range(el, z0)
    if heights is None:
        return {}
    z = (el.install_position or el.position)[2]
    limits = {"adjust_post_deg": (-180., 180.)}
    if heights[1] >= heights[0]:
        limits["adjust_height_mm"] = (heights[0]-z, heights[1]-z)
    if "optic_mount" not in el.mount:
        return limits
    m = catalog.load_part(el.mount["optic_mount"])["mechanical"]
    if m.get("front_plate_thickness") and m.get("adjust_range_deg"):
        tilt = m["adjust_range_deg"]
        pitch = math.degrees(_pitch(el.install_axis or el.axis))
        limits["adjust_yaw_deg"] = (-tilt, tilt)
        limits["adjust_pitch_deg"] = (-tilt-pitch, tilt-pitch)
    if xy := m.get("xy_travel"):
        x, y = xy["transverse_mm"], xy["vertical_mm"]
        limits.update(adjust_x_mm=(-x, x), adjust_y_mm=(-y, y))
    if slide := m.get("axial_travel"):
        reach = slide["axial_mm"]
        limits["adjust_axial_mm"] = (-reach, reach)
    if m.get("rotates") and (el.type in ("polarizer", "waveplate") or el.turn_deg is not None):
        limits["adjust_roll_deg"] = (-180., 180.)
    return limits


def articulated(el: Element, spec: dict, z0: float, *, seat: Element | None = None) -> Element:
    """Move the post, then the carriage in its own frame, then the optic.

    The front plate's modeled pivot is the optic center. A post rotation,
    unlike tip and tilt, also moves a decentered optic around the post axis.
    """
    from ..mechanics.articulation import post_axis
    from .derive import reposed

    who = f"element '{el.name}'"
    if not el.mount:
        raise SceneError(f"{who}: adjustment requires a mounted element")
    # Installation errors affect optical pose but leave the actuator stops fixed.
    limits = adjustment_limits(seat or el, z0)
    settings = {}
    for key in sorted(ADJUSTMENT_FIELDS.intersection(spec)):
        if key not in limits:
            raise SceneError(f"{who}: '{key}' is unavailable on the installed mount")
        v = _number(spec, key, who, 0.)
        lo, hi = limits[key]
        if not lo-1e-9 <= v <= hi+1e-9:
            raise SceneError(f"{who}: '{key}' must be between {lo:g} and {hi:g}, got {v:g}")
        settings[key.removeprefix("adjust_")] = v

    x, y, z = el.position
    post = math.radians(settings.get("post_deg", 0.))
    yaw = math.atan2(el.axis[1], el.axis[0]) + post
    if post:
        px, py = post_axis(el)
        c, s = math.cos(post), math.sin(post)
        x, y = px + c*(x-px) - s*(y-py), py + s*(x-px) + c*(y-py)
    transverse, axial = settings.get("x_mm", 0.), settings.get("axial_mm", 0.)
    x += axial*math.cos(yaw) - transverse*math.sin(yaw)
    y += axial*math.sin(yaw) + transverse*math.cos(yaw)
    z += settings.get("height_mm", 0.) + settings.get("y_mm", 0.)

    axis = el.axis
    if post or settings.get("yaw_deg") or settings.get("pitch_deg"):
        yaw += math.radians(settings.get("yaw_deg", 0.))
        pitch = _pitch(el.axis) + math.radians(settings.get("pitch_deg", 0.))
        axis = (math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch))
    roll = settings.get("roll_deg", 0.)
    if roll and el.turn_deg is not None:
        el = replace(el, turn_deg=el.turn_deg + roll)
    moved = reposed(el, (x, y, z), axis)
    if roll and el.type in ("polarizer", "waveplate"):
        moved.surfaces[0].pol_axis_deg += roll
    moved.install_position, moved.install_axis = el.position, el.axis
    moved.adjustment = settings
    return moved
