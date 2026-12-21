"""What every part of the scene layer shares: SceneError (a problem in the scene file, phrased so it can be fixed
from the message), the checks of single values (_check_keys, _positive, _number, _vec, _axis, _is_number,
radii and their curvature), element frames from an axis, and the sag of a conic with even asphere terms."""

from __future__ import annotations

import math
from typing import TypeGuard

Vec = tuple[float, float, float]

class SceneError(ValueError):
    """A problem in the scene file, phrased so it can be fixed from the message."""

    rays_traced: int = 0  # a failed trace can have launched rays before detecting the problem


# The CAD kernel is an optional extra (optomech[cad]): what is missing without it, and how to get it.
CAD_MODULES = frozenset({"build123d", "OCP"})
CAD_MISSING = ("this needs the CAD kernel (build123d), an optional extra: install optomech[cad], or in this "
               "repository run 'uv sync --extra cad'. Tracing, optimizing and verifying run without it.")

def _norm(v) -> Vec:
    n = math.sqrt(sum(c * c for c in v))
    if n == 0:
        raise SceneError("axis must not be the zero vector")
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def frame_from_axis(axis) -> tuple[Vec, Vec, Vec]:
    """Local axes for an element. Local x stays in the table plane, local y points up."""
    z = _norm(axis)
    if abs(z[2]) > 1 - 1e-12:
        x = _norm((1.0 - z[0] * z[0], -z[0] * z[1], -z[0] * z[2]))
    else:
        x = _norm(_cross((0.0, 0.0, 1.0), z))
    return (x, _cross(z, x), z)


def _turned(frame, deg: float) -> tuple[Vec, Vec, Vec]:
    """A frame turned about its z axis by deg, from local x toward local y (exact at quarter turns)."""
    a = math.radians(deg)
    c, s = (round(math.cos(a)), round(math.sin(a))) if deg % 90 == 0 else (math.cos(a), math.sin(a))
    x, y, z = frame
    return (tuple(c * p + s * q for p, q in zip(x, y)), tuple(c * q - s * p for p, q in zip(x, y)), z)


# The largest magnitude a number in a scene may have (1e9 mm is 1000 km): past it a sag or a squared length overflows
# long before the number means anything on a bench.
NUMBER_MAX = 1e9


def _vec(spec: dict, key: str, who: str) -> Vec:
    v = spec.get(key)
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_number(c) for c in v)):
        raise SceneError(f"{who}: '{key}' must be a list of three finite numbers [x, y, z] (in mm for a position, "
                         f"each at most {NUMBER_MAX:g} in magnitude), got {v!r}")
    return (float(v[0]), float(v[1]), float(v[2]))


def _axis(spec: dict, who: str) -> Vec:
    has_axis = "axis" in spec
    has_angles = "yaw_deg" in spec or "pitch_deg" in spec
    if has_axis and has_angles:
        raise SceneError(f"{who}: give either 'axis' or 'yaw_deg'/'pitch_deg', not both")
    if has_axis:
        return _norm(_vec(spec, "axis", who))
    if has_angles:
        yaw, pitch = (math.radians(_number(spec, key, who, 0.0)) for key in ("yaw_deg", "pitch_deg"))
        return (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    raise SceneError(f"{who}: needs an orientation, either 'axis: [x, y, z]' or 'yaw_deg'")


def _check_keys(spec: dict, allowed: set[str], required: set[str], who: str) -> None:
    unknown = set(spec) - allowed
    if unknown:
        raise SceneError(f"{who}: unknown key(s) {sorted(unknown)}. Allowed: {sorted(allowed)}")
    missing = required - set(spec)
    if missing:
        raise SceneError(f"{who}: missing required key(s) {sorted(missing)}")


def _positive(spec: dict, key: str, who: str) -> float:
    v = spec[key]
    if not (_is_number(v) and v > 0):
        raise SceneError(f"{who}: '{key}' must be a positive finite number, at most {NUMBER_MAX:g}, got {v!r}")
    return float(v)


def _number(spec: dict, key: str, who: str, default: float) -> float:
    v = spec.get(key, default)
    if not _is_number(v):
        raise SceneError(f"{who}: '{key}' must be a number, finite and at most {NUMBER_MAX:g} in magnitude, got {v!r}")
    return float(v)


def _coefficients(spec: dict, key: str, who: str) -> tuple[float, ...]:
    v = spec.get(key, [])
    if not (isinstance(v, (list, tuple)) and all(_is_number(a) for a in v)):
        raise SceneError(f"{who}: '{key}' must be a list of aspheric coefficients [A4, A6, ...] (mm^-3, mm^-5, ...), got {v!r}")
    return tuple(float(a) for a in v)


# How a flat surface's radius may be written: YAML's .inf, or a string where JSON has no infinity.
FLAT_WORDS = frozenset({".inf", "+.inf", "-.inf", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


def is_flat_radius(radius) -> bool:
    """A radius that means a flat surface: missing, infinite, or one of FLAT_WORDS (any case)."""
    if radius is None:
        return True
    if isinstance(radius, str):
        return radius.strip().lower() in FLAT_WORDS
    return isinstance(radius, (int, float)) and not isinstance(radius, bool) and math.isinf(radius)


def _curvature(radius) -> float:
    if is_flat_radius(radius):
        return 0.0
    if isinstance(radius, bool):
        raise SceneError(f"a radius must be a number in mm or '.inf' for flat, not {radius!r}")
    try:
        r = float(radius)
    except (TypeError, ValueError):
        raise SceneError(f"a radius must be a number in mm or '.inf' for flat, not {radius!r}") from None
    if math.isnan(r):
        raise SceneError("a radius must be a number in mm or '.inf' for flat, not NaN")
    if r != 0 and abs(r) < 1 / NUMBER_MAX:
        raise SceneError(f"a radius of {r!r} mm is too small to be a surface; give it in mm, or '.inf' for flat")
    return 0.0 if r == 0 else 1.0 / r


def sag(c: float, r: float, conic: float = 0.0, asphere=()) -> float:
    """Height of a surface along its axis at radius r: a conic plus even polynomial terms A4 r^4 + A6 r^6 + ..."""
    z = c * r * r / (1 + math.sqrt(max(0.0, 1 - (1 + conic) * c * c * r * r)))
    return z + sum(a * r ** (4 + 2 * i) for i, a in enumerate(asphere))


def toroid_sag(cx: float, cy: float, x: float, y: float, conic: float = 0.0, asphere=()) -> float:
    """Height of a toroid at the local point (x, y): its profile sag(cx, |x|) in x-z swept about the axis parallel
    to x through z = 1 / cy (kernels._toroid_terms): at x, the circle of signed radius 1 / cy - zx in y-z. cy = 0 is
    the cylinder of the profile, cy = cx on a sphere's profile that sphere."""
    zx = sag(cx, abs(x), conic, asphere)
    den = 1 - cy * zx
    kap = cy / den if den > 0 else cy
    return zx + kap * y * y / (1 + math.sqrt(max(0.0, 1 - kap * kap * y * y)))


def toroid_reaches(cx: float, cy: float, x: float, y: float, conic: float = 0.0, asphere=()) -> bool:
    """Whether the toroid of toroid_sag is defined at (x, y): its profile there, and the circle it is swept on."""
    if 1 - (1 + conic) * cx * cx * x * x <= 0:
        return False
    den = 1 - cy * sag(cx, abs(x), conic, asphere)
    return den > 0 and (cy / den) ** 2 * y * y < 1

def _offset(p: Vec, a: Vec, d: float) -> Vec:
    return (p[0] + a[0] * d, p[1] + a[1] * d, p[2] + a[2] * d)

def _is_number(v) -> TypeGuard[float]:
    """A number a scene may give: an int or float, not a bool, finite and at most NUMBER_MAX in magnitude."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v) <= NUMBER_MAX
