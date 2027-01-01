"""Validate source specifications and construct ray launches."""

from __future__ import annotations

import math

from ..parts import materials
from .aiming import PupilAim
from .model import C_MM_MHZ, Source
from .polarization import _source_polarization
from .values import SceneError, _axis, _check_keys, _is_number, _norm, _number, _positive, _vec, frame_from_axis

_SOURCE_KEYS = {"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm", "rays", "power", "body",
                "polarization", "linewidth_mhz", "linewidth_nm", "line_shape", "medium"}

# Line shapes of a source's linewidth (_linewidth): each its degree of coherence against path difference.
LINE_SHAPES = ("gaussian", "lorentzian")
# The widest line a source may have, as a share of its optical frequency: the engine traces one wavelength, so a line
# wider than this would want the dispersion of its colours, which it does not trace.
MAX_RELATIVE_LINEWIDTH = 0.05

# Per type: the keys that size the beam (required first), and the default ray count.
_SOURCE_TYPES = {"collimated": (("diameter",), ("diffraction",), 200), "point": (("half_angle_deg",), (), 200),
                 "gaussian": (("waist_diameter",), ("waist_position", "polarization_basis"), 1000), "rays": (("launch",), ("aim",), 0)}


# The most rays a `rays` source may list.
GIVEN_RAYS_MAX = 1_000_000
# A wave source needs enough rays for its beamlets to overlap into a smooth field.
WAVE_MIN_RAYS = 200


def _linewidth(spec: dict, who: str, wavelength_nm: float, wave: bool) -> tuple[float | None, str]:
    """A source's linewidth: (FWHM in MHz, line shape) from `linewidth_mhz` or `linewidth_nm` (not both) and
    `line_shape`. None where neither is given or it is 0 (fully coherent: the source traces as without it)."""
    given = [k for k in ("linewidth_mhz", "linewidth_nm") if k in spec]
    if not given:
        if "line_shape" in spec:
            raise SceneError(f"{who}: 'line_shape' needs a linewidth: add 'linewidth_mhz' or 'linewidth_nm'")
        return None, "gaussian"
    if len(given) > 1:
        raise SceneError(f"{who}: give the linewidth once, as 'linewidth_mhz' (FWHM in frequency) or 'linewidth_nm' "
                         "(FWHM in wavelength), not both")
    key = given[0]
    v = spec[key]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0):
        raise SceneError(f"{who}: '{key}' must be a number of at least 0 (the line's FWHM; 0: fully coherent), "
                         f"got {v!r}")
    shape = spec.get("line_shape", "gaussian")
    if shape not in LINE_SHAPES:
        raise SceneError(f"{who}: 'line_shape' must be one of {list(LINE_SHAPES)}, got {shape!r}")
    if not wave:
        raise SceneError(f"{who}: '{key}' weighs how the source's paths interfere, which only a source whose field "
                         "is traced has: make it 'type: gaussian' (or collimated with 'diffraction: true'), or remove "
                         f"'{key}'")
    if v == 0:
        return None, "gaussian"
    mhz = float(v) if key == "linewidth_mhz" else C_MM_MHZ * 1e6 * float(v) / wavelength_nm**2
    nu = C_MM_MHZ * 1e6 / wavelength_nm  # the optical frequency, MHz
    if mhz > MAX_RELATIVE_LINEWIDTH * nu:
        raise SceneError(f"{who}: a linewidth of {mhz:.4g} MHz is {100 * mhz / nu:.2g}% of the optical frequency; the "
                         f"engine traces one wavelength, so it takes at most {100 * MAX_RELATIVE_LINEWIDTH:g}% "
                         f"({MAX_RELATIVE_LINEWIDTH * nu:.4g} MHz, {MAX_RELATIVE_LINEWIDTH * wavelength_nm:.3g} nm "
                         f"at {wavelength_nm:g} nm)")
    return mhz, shape


def check_gaussian_divergence(wavelength: float, diameter: float, who: str) -> None:
    # The far-field 1/e^2 half-angle; the beamlets and rays are paraxial about the axis.
    divergence = wavelength * 1e-6 / (math.pi * diameter / 2)
    if divergence > 0.25:
        raise SceneError(f"{who}: a waist of {diameter:g} mm at {wavelength:g} nm diverges at "
                         f"{divergence:.2f} rad, beyond what a paraxial Gaussian beam describes; use a waist of at "
                         f"least {4 * wavelength * 1e-6 / math.pi * 2:.4g} mm")


def _build_source(spec: dict, defaults: dict | None = None) -> Source:
    if isinstance(spec, dict) and "fiber_end" in spec:
        from .fiber_ports import fiber_source

        return fiber_source(spec, defaults or {})
    if not isinstance(spec, dict) or "name" not in spec:
        raise SceneError(f"every source needs a 'name': {spec!r}")
    who = f"source '{spec['name']}'"
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise SceneError(f"{who}: 'name' must be text, got {spec['name']!r}")
    kind = spec.get("type")
    if not isinstance(kind, str) or kind not in _SOURCE_TYPES:
        raise SceneError(f"{who}: 'type' must be one of {sorted(_SOURCE_TYPES)}, got {kind!r}")
    required, optional, default_rays = _SOURCE_TYPES[kind]
    _check_keys(spec, _SOURCE_KEYS | set(required) | set(optional), {"position", "wavelength_nm", *required}, who)
    given, aim = None, None
    if kind == "rays":
        if "rays" in spec:
            raise SceneError(f"{who}: a 'rays' source launches the rays it lists in 'launch', so it takes no 'rays' "
                             "count; drop 'rays'")
        xy: list[tuple[float, float]] | None = [] if "aim" in spec else None
        given = _given_rays(spec.get("launch"), who, xy)
        if xy is not None:
            block = spec["aim"]
            if not isinstance(block, dict):
                raise SceneError(f"{who}: 'aim' needs a mapping with 'target' and optional 'via'")
            _check_keys(block, {"target", "via"}, {"target"}, f"{who}: 'aim'")
            aim = PupilAim(block["target"], xy, block.get("via", ()))
        rays = len(given)
    else:
        rays = spec.get("rays", default_rays)
    if not isinstance(rays, int) or isinstance(rays, bool) or rays < 1:
        raise SceneError(f"{who}: 'rays' must be a positive integer, got {rays!r}")
    sizes = {key: _positive(spec, key, who) for key in required if key != "launch"}
    if kind == "point" and sizes["half_angle_deg"] >= 90:
        raise SceneError(f"{who}: 'half_angle_deg' must be below 90")
    diffraction = spec.get("diffraction", False)
    if not isinstance(diffraction, bool):
        raise SceneError(f"{who}: 'diffraction' must be true or false, got {diffraction!r}")
    basis = spec.get("polarization_basis", "projected_x")
    if basis not in ("projected_x", "lp01"):
        raise SceneError(f"{who}: 'polarization_basis' must be projected_x or lp01")
    waist_position = _number(spec, "waist_position", who, 0.0)
    wavelength = _positive(spec, "wavelength_nm", who)
    if kind == "gaussian":
        check_gaussian_divergence(wavelength, sizes["waist_diameter"], who)
    if (kind == "gaussian" or diffraction) and rays < WAVE_MIN_RAYS:
        raise SceneError(f"{who}: a source whose field is traced needs at least {WAVE_MIN_RAYS} rays so its beamlets "
                         f"overlap into a smooth field; got {rays}")
    linewidth, line_shape = _linewidth(spec, who, wavelength, kind == "gaussian" or diffraction)
    body = spec.get("body")
    if body is not None:
        dims = body.get("size") if isinstance(body, dict) and set(body) == {"size"} else None
        if not (isinstance(dims, (list, tuple)) and len(dims) == 3 and all(_is_number(v) and v > 0 for v in dims)):
            raise SceneError(f"{who}: 'body' must be {{size: [length, width, height]}} in mm (a generic laser box "
                             f"behind the beam exit), got {body!r}")
        body = tuple(float(v) for v in dims)
    return Source(
        name=spec["name"],
        type=kind,
        position=_vec(spec, "position", who),
        frame=frame_from_axis(_axis(spec, who)),
        wavelength_nm=wavelength,
        rays=rays,
        power=_positive({"power": spec.get("power", 1.0)}, "power", who),
        body=body,
        waist_position=waist_position,
        diffraction=diffraction,
        polarization=_source_polarization(spec, who),
        polarization_given="polarization" in spec,
        reciprocal_basis=basis == "lp01",
        linewidth_mhz=linewidth,
        line_shape=line_shape,
        medium=_medium(spec, who, kind == "gaussian" or diffraction),
        given=given,
        aim=aim,
        diameter=sizes.get("diameter", 0.0),
        half_angle_deg=sizes.get("half_angle_deg", 0.0),
        waist_diameter=sizes.get("waist_diameter", 0.0),
    )


def _given_rays(launch, who: str, xy: list[tuple[float, float]] | None = None) -> tuple[tuple[float, ...], ...]:
    """A `rays` source's `launch`: a list of {offset: [x, y, z] (mm, default the source's position), direction:
    [x, y, z], power: share (default 1)}, in the source's frame (z its axis). Each as (offset, unit direction, power
    share), the shares summing to 1."""
    form = ("'launch' lists the rays, each {offset: [x, y, z] in mm from 'position' (default [0, 0, 0]), direction: "
            "[x, y, z], power: a weight (default 1)}, in the source's frame: z along its axis, x and y across it")
    if not isinstance(launch, list) or not launch:
        raise SceneError(f"{who}: {form}; got {launch!r}")
    if len(launch) > GIVEN_RAYS_MAX:
        raise SceneError(f"{who}: 'launch' lists {len(launch)} rays; at most {GIVEN_RAYS_MAX}")
    rows = []
    for i, r in enumerate(launch):
        where = f"{who}: ray {i + 1} of 'launch'"
        if not isinstance(r, dict):
            raise SceneError(f"{where}: {form}; got {r!r}")
        key = "direction" if xy is None else "target_xy"
        _check_keys(r, {"offset", key, "power"}, {key}, where)
        off = _vec(r, "offset", where) if "offset" in r else (0.0, 0.0, 0.0)
        if xy is None:
            d = _vec(r, "direction", where)
        else:
            point = r["target_xy"]
            if not (isinstance(point, (list, tuple)) and len(point) == 2 and all(_is_number(v) for v in point)):
                raise SceneError(f"{where}: 'target_xy' must be two finite local coordinates in mm")
            xy.append((float(point[0]), float(point[1])))
            d = (0.0, 0.0, 1.0)  # replaced at launch using the current scene
        try:
            direction = _norm(d)
        except SceneError:
            raise SceneError(f"{where}: 'direction' must not be zero") from None
        w = r.get("power", 1.0)
        if not _is_number(w) or not w > 0:
            raise SceneError(f"{where}: 'power' is the ray's weight, a positive number; got {w!r}")
        rows.append((*off, *direction, float(w)))
    total = sum(r[6] for r in rows)
    return tuple((*r[:6], r[6] / total) for r in rows)


def _medium(spec: dict, who: str, wave: bool) -> str | float | None:
    """A source's `medium`: a material name (or one of the scene's own) or a constant index; None for air."""
    if "medium" not in spec:
        return None
    m = spec["medium"]
    if not materials.is_known(m) or not (isinstance(m, str) or _is_number(m)):
        if _is_number(m):
            raise SceneError(f"{who}: 'medium' as a constant index must be positive, not {m}")
        raise SceneError(f"{who}: 'medium': {materials.unknown_message(str(m))}")
    if wave:
        raise SceneError(f"{who}: a source whose field is traced starts in air (its beamlets are of the wavelength in "
                         "air); drop 'medium', or make it a 'point', 'collimated' or 'rays' source")
    if isinstance(m, str):
        return materials.resolve(m)
    return float(m)
