"""FC plug bounds and jacket routing. Positions are in mm in the world frame.

Only one termination of the patch cord is installed. A route starts at the boot,
follows the ferrule axis, then rounds the specified corners with tangent arcs.
Each bend is divided into conservative boxes for ray blocking and broad-phase
collision checks. The solid uses the circular arcs themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import Vec
from ..parts import catalog
from .shapes import Shape

_EPS = 1e-6


@dataclass
class Bend(Shape):
    bend_center: Vec = (0., 0., 0.)
    bend_normal: Vec = (0., 0., 1.)
    sweep: float = 0.  # radians


def _angles(axis):
    return math.atan2(axis[1], axis[0]), math.atan2(axis[2], math.hypot(*axis[:2]))


def _jacket(owner, part, diameter, start, end, bend=None):
    yaw, pitch = _angles(end - start)
    args = owner, "fiber_cable", part, tuple((start + end) / 2)
    length = math.dist(start, end)
    if bend is None:
        return Shape(*args, (length, diameter, diameter), yaw, pitch=pitch, anchor=tuple(start))
    center, normal, sweep = bend
    # Sections normal to the end tangents project past the chord ends. In
    # either transverse direction include the full centreline sagitta.
    width = diameter + 2 * math.dist(center, start) * (1 - math.cos(sweep / 2))
    size = length + diameter * math.sin(sweep / 2), width, width
    return Bend(*args, size, yaw, pitch=pitch, anchor=tuple(start),
                bend_center=tuple(center), bend_normal=tuple(normal), sweep=sweep)


def _route(cable, start, axis, m):
    """Yield (start, end, arc data or None, true centreline length) for each span."""
    from ..scene.values import SceneError, _positive, _vec

    who = "fibre cable"
    if ("length_mm" in cable) == ("route_mm" in cable):
        raise SceneError("fibre cable needs exactly one of length_mm or route_mm")
    if "length_mm" in cable:
        if "bend_radius_mm" in cable:
            raise SceneError("bend_radius_mm requires route_mm")
        length = _positive(cable, "length_mm", who)
        yield start, start + length * axis, None, length
        return

    route = cable["route_mm"]
    if not isinstance(route, list) or not route:
        raise SceneError("route_mm needs at least one world point after the boot")
    points = [np.array(_vec({"point": p}, "point", who)) for p in route]
    radius = _positive(cable, "bend_radius_mm", who) if "bend_radius_mm" in cable else 30.
    if radius <= m["jacket_diameter"] / 2:
        raise SceneError("bend_radius_mm must exceed the cable radius")
    first = (points[0] - start) @ axis
    if first <= _EPS or math.dist(points[0], start + first * axis) > .001:
        raise SceneError("route_mm must start on the forward cable axis beyond the boot")
    points[0] = start + first * axis
    for corner, after in zip(points, points[1:]):
        span = math.dist(corner, after)
        if span <= _EPS:
            raise SceneError("route_mm contains duplicate waypoints")
        outgoing = (after - corner) / span
        cross = np.cross(axis, outgoing)
        sine = math.hypot(*cross)
        angle = math.atan2(sine, axis @ outgoing)
        if math.pi - angle < 1e-7:
            raise SceneError("route_mm cannot reverse at a waypoint")
        if angle < 1e-7:
            continue
        normal = cross / sine
        tangent = corner - radius * math.tan(angle / 2) * axis
        length = (tangent - start) @ axis
        if length < -_EPS:
            raise SceneError("route_mm has insufficient space for bend_radius_mm")
        if length > _EPS:
            yield start, tangent, None, length
        inward = np.cross(normal, axis)
        center = tangent + radius * inward
        start = tangent
        count = max(1, math.ceil(angle / (math.pi / 12) - 1e-10))
        sweep = angle / count
        for i in range(1, count + 1):
            a = i * sweep
            end = tangent + radius * (math.sin(a) * axis + (1 - math.cos(a)) * inward)
            yield start, end, (center, normal, sweep), radius * sweep
            start = end
        axis = outgoing
    length = (points[-1] - start) @ axis
    if length < -_EPS:
        raise SceneError("route_mm ends before the last bend can finish")
    if length > _EPS:
        yield start, points[-1], None, length


def port_shapes(owner: str, port) -> list[Shape]:
    """Enclose the selected plug and exposed jacket. A bare adapter has no plug."""
    from ..scene.values import SceneError

    if port is None or not port.cable:
        return []
    cable = port.cable
    record = catalog.load_part(cable["part"], "fiber_cable")
    part, m = record["part_number"], record["mechanical"]
    front, rear, diameter = m["plug_front_x"], m["plug_length"], m["plug_diameter"]
    axis = -np.asarray(port.end.axis)
    tip = np.asarray(port.tip)
    yaw, pitch = _angles(axis)
    mid = (front + rear) / 2
    # Let rays leave or reach the fibre within the adapter stop opening.
    aperture = catalog.load_part(port.part)["mechanical"]["clear_aperture"]
    plug = Shape(owner, "fiber_plug", part, tuple(tip + mid * axis), (rear - front, diameter, diameter),
                 yaw, pitch=pitch, anchor=tuple(tip), bore_radius=aperture / 2, bore_end=.5 - mid)
    shapes = [plug]
    available = m["length"] - 2 * rear
    for start, end, bend, length in _route(cable, tip + rear * axis, axis, m):
        available -= length
        if available < -_EPS:
            raise SceneError(f"{part}: exposed jacket exceeds the cable length after allowing for both plugs")
        shapes.append(_jacket(owner, part, m["jacket_diameter"], start, end, bend))
    return shapes


def validate_cable(port) -> None:
    """Apply the same radius, tangent and length checks as placement."""
    port_shapes("", port)
