"""Lens prescriptions, curvature and outline checks."""

from __future__ import annotations

import math

from ..parts import materials
from .values import (
    SceneError,
    _coefficients,
    _curvature,
    _is_number,
    _number,
    _positive,
    sag,
    toroid_reaches,
    toroid_sag,
)

_ASPHERE = {"conic1", "conic2", "asphere1", "asphere2"}


_SINGLET = ("r1", "r2", "thickness", "material")
_GROUP = ("radii", "thicknesses", "materials")


def _lens_prescription(spec: dict, who: str):
    """A lens as its faces in order: curvatures, conics, asphere terms (one each per face), and the centre thickness
    and material of each glass between them. One glass is written r1, r2, thickness, material; glasses cemented
    face to face (an achromatic doublet) are written radii, thicknesses, materials."""
    group = [k for k in _GROUP if k in spec]
    single = [k for k in _SINGLET if k in spec]
    form = ("a lens is one glass (r1, r2, thickness, material) or glasses cemented face to face (radii: [r1, r2, r3], "
            "thicknesses: [t1, t2], materials: [glass1, glass2])")
    if group and single:
        raise SceneError(f"{who}: has both {single} and {group}; {form}: give one of the two forms")
    if isinstance(spec.get("radii"), (list, tuple)):
        for i, r in enumerate(spec["radii"]):
            if isinstance(r, (list, tuple)):
                raise SceneError(f"{who}: 'radii[{i}]' is {r!r}: the faces of a cemented lens are spheres or planes "
                                 "here. A toroidal face ([radius_x, radius_y]) is on a lens of one glass: give it "
                                 "as 'r1' or 'r2'")
    coeffs: list[tuple[float, ...]]
    if group:
        missing = [k for k in _GROUP if k not in spec]
        if missing:
            raise SceneError(f"{who}: is missing {missing}; {form}")
        radii, ts, mats = (spec[k] for k in _GROUP)
        if not (isinstance(radii, (list, tuple)) and isinstance(ts, (list, tuple)) and isinstance(mats, (list, tuple))
                and len(radii) >= 2 and len(ts) == len(radii) - 1 == len(mats)):
            raise SceneError(f"{who}: 'radii' lists every face, 'thicknesses' and 'materials' every glass between two "
                             f"of them (one fewer); got {len(radii) if isinstance(radii, (list, tuple)) else radii!r} "
                             f"radii, {len(ts) if isinstance(ts, (list, tuple)) else ts!r} thicknesses and "
                             f"{len(mats) if isinstance(mats, (list, tuple)) else mats!r} materials")
        shaped = sorted(k for k in _ASPHERE if k in spec)
        if shaped:
            raise SceneError(f"{who}: {shaped} belong to a lens of one glass (r1, r2); the faces of a cemented lens "
                             "are spheres or planes here. Drop them")
        for i, t in enumerate(ts):
            if not _is_number(t) or t <= 0:
                raise SceneError(f"{who}: 'thicknesses' must be positive numbers in mm, got {t!r} for glass {i + 1}")
        cs, ks, coeffs = [_curvature(r) for r in radii], [0.0] * len(radii), [()] * len(radii)
        cys: list[float | None] = [None] * len(radii)
        ts, mats = [float(t) for t in ts], list(mats)
    else:
        missing = [k for k in _SINGLET if k not in spec]
        if missing:
            raise SceneError(f"{who}: is missing {missing}; {form}")
        ts, mats = [_positive(spec, "thickness", who)], [spec["material"]]
        cs, cys = [], []
        for key in ("r1", "r2"):
            c, cy = _face_curvatures(spec[key], key, who)
            cs.append(c)
            cys.append(cy)
        ks = [_number(spec, key, who, 0.0) for key in ("conic1", "conic2")]
        coeffs = [_coefficients(spec, key, who) for key in ("asphere1", "asphere2")]
    for mat in mats:
        if not materials.is_known(mat) or not (isinstance(mat, str) or _is_number(mat)):
            if isinstance(mat, (int, float)) and not isinstance(mat, bool):
                raise SceneError(f"{who}: a constant index must be a positive finite number, not {mat}")
            raise SceneError(f"{who}: {materials.unknown_message(str(mat))}")
    return cs, ks, coeffs, ts, mats, cys


def _face_curvatures(r, key: str, who: str) -> tuple[float, float | None]:
    """A singlet face's curvature, and its second one where it is a toroid ([radius_x, radius_y]; else None)."""
    if not isinstance(r, (list, tuple)):
        return _curvature(r), None
    if len(r) != 2:
        raise SceneError(f"{who}: '{key}' is {r!r}: a toroidal face is [radius_x, radius_y], its radius along the "
                         "lens's local x (turned by 'cylinder_deg', 0: in the table plane) and along local y, each "
                         "a number in mm or '.inf' for flat")
    try:
        return _curvature(r[0]), _curvature(r[1])
    except SceneError as e:
        raise SceneError(f"{who}: '{key}' {r!r}: {e}") from None

def _outline(radius: float, ap, n: int = 64) -> list[tuple[float, float]]:
    """Points around a lens's outline in its local x, y: the circle of its radius, or its rectangle's sides."""
    if ap is None:
        return [(radius * math.cos(2 * math.pi * j / n), radius * math.sin(2 * math.pi * j / n)) for j in range(n)]
    corners, m = ap.outline(), n // 4
    return [(p[0] + (q[0] - p[0]) * i / m, p[1] + (q[1] - p[1]) * i / m)
            for p, q in zip(corners, corners[1:] + corners[:1]) for i in range(m)]


def _toroid_lens(cs, ks, coeffs, ts, cys, cylinder: bool, radius: float, ap, who: str) -> None:
    """Checks a lens of one glass with a toroidal face: every face defined over the whole outline (each toroid's
    profile and the circle it is swept on), and glass thicker than zero across it (on a grid over the outline, the
    rim included: a saddle's thinnest point need not be on an axis)."""
    def face_sag(i, x, y):
        if cys[i] is not None:
            return toroid_sag(cs[i], cys[i], x, y, ks[i], coeffs[i])
        return sag(cs[i], abs(x) if cylinder else math.hypot(x, y), ks[i], coeffs[i])

    rim = _outline(radius, ap)
    half_x, half_y = (ap.size[0], ap.size[1]) if ap is not None else (radius, radius)
    grid = [(half_x * (2 * i / 32 - 1), half_y * (2 * j / 32 - 1)) for i in range(33) for j in range(33)]
    inside = [(x, y) for x, y in grid if ap is not None or x * x + y * y <= radius * radius] + rim
    outline_key = "'diameter'" if ap is None else "'size'"
    for i, key in enumerate(("r1", "r2")):
        if cys[i] is None:  # a sphere's or cylinder's reach is checked with every lens's
            continue
        bad = next(((x, y) for x, y in rim if not toroid_reaches(cs[i], cys[i], x, y, ks[i], coeffs[i])), None)
        if bad is not None:
            rx, ry = (math.inf if c == 0 else 1 / c for c in (cs[i], cys[i]))
            raise SceneError(f"{who}: the toroidal face '{key}' [{rx:g}, {ry:g}] mm does not reach the outline at "
                             f"local ({bad[0]:.3f}, {bad[1]:.3f}) mm (a radius smaller than the lens there); "
                             f"reduce {outline_key} or use larger radii")
    thin, at = min((ts[0] - face_sag(0, x, y) + face_sag(1, x, y), (x, y)) for x, y in inside)
    if thin <= 0:
        raise SceneError(f"{who}: the glass is {thin:.3f} mm thick at local ({at[0]:.3f}, {at[1]:.3f}) mm (the "
                         "faces cross there); increase 'thickness' or reduce " + outline_key)
