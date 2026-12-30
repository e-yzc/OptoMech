"""Hardware frames for an installed optical stack.

The placement search sees the original stack. A round post can slide and
turn in its fixed holder. A kinematic front plate or translation carriage
moves in the frame on top of the post. Shape anchors transform with their
centres so bores, optical blockers and CAD instances remain coincident.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from ..parts import catalog
from .placement import _post_axis
from .shapes import Shape
from .stacks import _height_range, placeholder

if TYPE_CHECKING:
    from ..scene.model import Element, Scene


def hardware_reference(reference: Scene, trial: Scene) -> Scene:
    """Keep the installation independent of optical errors, including on full rebuilds."""
    from ..scene.articulation import articulated
    from ..scene.values import SceneError

    if (reference.table != trial.table or reference.cages != trial.cages
            or len(reference.elements) != len(trial.elements)):
        raise SceneError("An installed trial cannot replace the table, cages or element list")
    elements = []
    for fixed, actual in zip(reference.elements, trial.elements, strict=True):
        if (fixed.name, fixed.part, fixed.mount, fixed.base_deg) != (actual.name, actual.part, actual.mount, actual.base_deg):
            raise SceneError(f"An installed trial cannot replace hardware for '{fixed.name}'")
        if fixed.adjustment != actual.adjustment:
            # Actuate from the original seat. The trial's optical pose may also
            # include a decentring or wedge error, independent of this motion.
            controls = {f"adjust_{k}": v for k, v in (actual.adjustment or {}).items()}
            fixed = articulated(installed(fixed), controls, 0.)
        elements.append(fixed)
    return replace(reference, elements=elements)


def installation_report(scene: Scene, reference: Scene, assemblies: dict) -> None:
    """Describe optical errors relative to the actuated seat and remaining knob travel."""
    from ..scene.articulation import adjustment_limits

    for el, seat in zip(scene.elements, reference.elements, strict=True):
        if el.name not in assemblies:
            continue
        row = assemblies[el.name]
        row["optic_offset_mm"] = [a-b for a, b in zip(el.position, seat.position, strict=True)]
        chord = math.dist(el.axis, seat.axis)
        row["axis_error_deg"] = math.degrees(2*math.asin(min(1., chord/2)))
        travel = {}
        for key, (lo, hi) in adjustment_limits(seat).items():
            value = (seat.adjustment or {}).get(key.removeprefix("adjust_"), 0.)
            travel[key] = {"value": value, "limits": [lo, hi], "remaining": [value-lo, hi-value]}
        row["adjusters"] = travel


def installed(el: Element) -> Element:
    """Recover the mounting reference, ignoring adjusters and post movement."""
    if el.install_position is None or el.install_axis is None:
        return el
    return replace(el, position=el.install_position, axis=el.install_axis)


def post_axis(el: Element) -> tuple[float, float]:
    """World XY of the installed post, including the carrier's seat offset."""
    return _post_axis(installed(el))


def height_range(el: Element, z0: float) -> tuple[float, float] | None:
    """Absolute optic-centre Z at the limits of the post, carriage centred."""
    if not el.mount or placeholder(el):
        return None
    parts = {role: catalog.load_part(pn)["mechanical"] for role, pn in el.mount.items()}
    carrier = parts.get("optic_mount")
    if not carrier:
        if not el.part:
            return None
        carrier = catalog.load_part(el.part)["mechanical"]
    if carrier.get("style") in ("clamp", "platform"):
        return None
    thickness = parts.get("base", {}).get("thickness", 0.)
    return _height_range(z0, thickness, parts["post_holder"], parts["post"], carrier["axis_height"])


def _swivel(s: Shape, pivot: tuple[float, float], angle: float) -> Shape:
    c, t = math.cos(angle), math.sin(angle)
    x, y = pivot

    def turn(p):
        dx, dy = p[0]-x, p[1]-y
        return x + c*dx - t*dy, y + t*dx + c*dy, p[2]

    return replace(s, center=turn(s.center), anchor=turn(s.anchor), yaw=s.yaw + angle)


def moving_body(s: Shape, post: tuple[float, float], el: Element) -> Shape:
    """Transform a mounted body after post height and pitch have been applied.

    The rotation carrier's housing is static under roll. The scene rotates
    the optic inside it. There is no distinct rotor solid in these records.
    """
    a = el.adjustment
    if not a or s.role in ("base", "post_holder"):
        return s
    if post_deg := a.get("post_deg"):
        s = _swivel(s, post, math.radians(post_deg))
    if s.piece == "front" and a.get("yaw_deg"):
        # The existing pitch operation has already placed the moving plate
        # about the same optical pivot. Yaw turns the pitched body as a unit.
        return _swivel(s, el.position[:2], math.radians(a["yaw_deg"]))
    if s.role not in ("xy_carriage", "axial_carriage", "xyz_back"):
        return s
    # The rear guide on an XYZ carrier rides the axial slide but does not
    # move in the transverse plane. The fixed foot never follows the slide.
    longitudinal = a.get("axial_mm", 0.)
    transverse = a.get("x_mm", 0.) if s.role == "xy_carriage" else 0.
    vertical = a.get("y_mm", 0.) if s.role == "xy_carriage" else 0.
    c, t = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = longitudinal*c - transverse*t, longitudinal*t + transverse*c

    def move(p):
        return p[0]+dx, p[1]+dy, p[2]+vertical

    return replace(s, center=move(s.center), anchor=move(s.anchor))
