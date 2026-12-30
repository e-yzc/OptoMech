"""A prism (`type: prism`): a convex outline (`profile`) drawn in the plane of the prism's axis and its local x,
extruded by `height` along its local y, as one piece of glass closed on every side.

The element frame is that of any element (frame_from_axis, turned by `roll_deg` about the axis): a profile point
[a, b] lies a mm along the axis and b mm along local x (to the left of the axis, in the table plane at roll 0), and
the glass runs from -height / 2 to +height / 2 along local y (up at roll 0). The `position` is the profile's origin at
mid height.

Each side of the outline is a plane face between corner k and corner k + 1 (the last to the first), surface
`NAME.sK`, with a rectangle aperture the size of the face; the two ends are faces with the outline as their
polygon aperture (`NAME.top`, `NAME.bottom`). A face's local z points into the glass (air on its -z side, glass on its
+z side), so a ray crossing it from either side refracts by the tracer's own rule for a plane face; no kernel knows
of prisms. A polished side refracts (Fresnel reflection, total internal reflection, or an AR coating's residual
reflectance in its band, as a lens face); a ground side (`ground_faces`) and both ends absorb what reaches them, from
inside or outside: they are frosted glass, which scatters the light out of the beam.

`Element.face_local` keeps each surface's origin and frame in the element frame, and `place_face` puts one in the
world: the builder and scene.derive (a tolerance copy that moves the prism) go through the same function, so a moved
copy equals a fresh build float for float."""

from __future__ import annotations

import math

from ..parts import materials
from .model import Aperture, Element, Surface
from .values import SceneError, Vec, _is_number, _number, _positive, _turned

_PROFILE_FORM = "a list of corners [[a, b], ...] in mm (a along the axis, b along the element's local x), at least three"


def place_face(pos: Vec, frame, origin: Vec, rows) -> tuple[Vec, tuple[Vec, Vec, Vec]]:
    """A face's origin and frame in the world, from its origin and frame rows in the element frame (rows of
    element-local vectors)."""
    from .._native import native

    return native.place_face(pos, frame, origin, rows)


def _profile(spec: dict, who: str) -> list[tuple[float, float]]:
    """The outline as corners (a, b), checked: at least three, no two the same, convex, enclosing an area."""
    v = spec["profile"]
    if not (isinstance(v, (list, tuple)) and len(v) >= 3 and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_number(c) and math.isfinite(c) for c in p)
            for p in v)):
        raise SceneError(f"{who}: 'profile' must be {_PROFILE_FORM}; got {v!r}")
    return [(float(p[0]), float(p[1])) for p in v]


def _ground(spec: dict, n: int, who: str) -> set[int]:
    v = spec.get("ground_faces", [])
    if not (isinstance(v, (list, tuple)) and all(isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= n
                                                 for k in v)):
        raise SceneError(f"{who}: 'ground_faces' lists the sides of the profile that are ground (frosted), as numbers "
                         f"1 to {n}: side k runs from corner k to corner k + 1, side {n} from the last corner to the "
                         f"first; got {v!r}")
    if len(set(v)) >= n:
        raise SceneError(f"{who}: 'ground_faces' grinds every side; light could neither enter nor leave. Leave the "
                         "faces the light crosses polished")
    return set(v)


def _prism(spec: dict, el: Element, frame, coat: float | None, band, who: str) -> None:
    """Fill a prism Element's surfaces (see the module)."""
    mat = spec["material"]
    if not materials.is_known(mat) or not (isinstance(mat, str) or _is_number(mat)):
        if isinstance(mat, (int, float)) and not isinstance(mat, bool):
            raise SceneError(f"{who}: a constant index must be a positive finite number, not {mat}")
        raise SceneError(f"{who}: {materials.unknown_message(str(mat))}")
    pts = _profile(spec, who)
    height = _positive(spec, "height", who)
    ground = _ground(spec, len(pts), who)
    if "roll_deg" in spec:
        el.turn_deg = _number(spec, "roll_deg", who, 0.0)
        frame = _turned(frame, el.turn_deg)
    from .._native import native

    try:
        local = native.prism_faces(pts, height)
    except ValueError as exc:
        raise SceneError(f"{who}: 'profile': {exc}") from None
    el.face_local = tuple((origin, rows) for origin, rows, *_ in local)
    for i, (origin, rows, size, polygon) in enumerate(local):
        if polygon:
            ap = Aperture("polygon", points=tuple((x, y) for x, y in polygon))
            frosted = True
            name = f"{el.name}.top" if i == len(pts) else f"{el.name}.bottom"
        else:
            ap = Aperture("rectangle", tuple(size))
            frosted = i + 1 in ground
            name = f"{el.name}.s{i + 1}"
        o, f = place_face(el.position, frame, origin, rows)
        if frosted:
            el.surfaces.append(Surface(name, el.name, "absorber", o, f, ap.radius, aperture=ap))
        else:
            el.surfaces.append(Surface(name, el.name, "refract", o, f, ap.radius, material_before="air",
                                       material_after=mat, aperture=ap, coating_reflectance=coat,
                                       coating_band_nm=band))


def prism_corners(el: Element) -> list[Vec]:
    """The prism's corners in the world: those of its top end, then of its bottom end."""
    out: list[Vec] = []
    for s in el.surfaces[-2:]:
        assert s.aperture is not None
        o, (fx, fy, _) = s.origin, s.frame
        out += [(o[0] + x * fx[0] + y * fy[0], o[1] + x * fx[1] + y * fy[1], o[2] + x * fx[2] + y * fy[2])
                for x, y in s.aperture.points]
    return out


def prism_frame(el: Element):
    """The element frame (rows: local x, y, z in the world) of a prism, from its top end: its x is the element's x,
    its y the element's z, its z the element's -y."""
    top = el.surfaces[-2]
    x, y, z = top.frame
    return x, tuple(-c for c in z), y


__all__ = ["place_face", "prism_corners", "prism_frame"]
