"""Polarization in the scene: the planes of polarizers, waveplates and Faraday rotators, a polarizing
beamsplitter's extinction ratios and power shares (pbs_shares), and a source's `polarization` as a Jones vector."""

from __future__ import annotations

import math

from .model import POLARIZATION_TYPES, Element, Surface
from .spectra import _spectrum
from .values import FLAT_WORDS, SceneError, Vec, _is_number, _number, _positive


def _polarizing(spec: dict, who: str) -> bool:
    """A beamsplitter's `polarizing` (default false); extinction ratios only with it true."""
    v = spec.get("polarizing", False)
    if not isinstance(v, bool):
        raise SceneError(f"{who}: 'polarizing' is true (a polarizing beamsplitter: it passes p, in its plane of "
                         f"incidence, and reflects s) or false (a plain splitter, the default); got {v!r}")
    if not v and {"extinction_ratio", "reflected_extinction_ratio"} & set(spec):
        raise SceneError(f"{who}: 'extinction_ratio' and 'reflected_extinction_ratio' are for a polarizing "
                         "beamsplitter; add 'polarizing: true', or drop them for a plain splitter")
    return v


def _ratio(spec: dict, key: str, who: str, default: float, what: str) -> float:
    """An extinction ratio: a number above 1 (1000 for 1000:1), or .inf for an ideal element."""
    v = spec.get(key, default)
    if isinstance(v, str) and v.strip().lower() in FLAT_WORDS - {"-.inf", "-inf", "-infinity"}:
        v = math.inf
    if not (v == math.inf or _is_number(v) and v > 1):
        raise SceneError(f"{who}: '{key}' is {what}, a number above 1 (1000 for 1000:1) or .inf for an ideal "
                         f"element; got {v!r}")
    return float(v)


def pbs_shares(extinction_ratio: float, reflected_extinction_ratio: float) -> tuple[float, float, float, float]:
    """A lossless polarizing beamsplitter's power fractions (Ts, Tp, Rs, Rp) from its extinction ratios Tp / Ts and
    Rs / Rp (each above 1, inf for none of the unwanted light): Ts + Rs = Tp + Rp = 1."""
    et, er = extinction_ratio, reflected_extinction_ratio
    if math.isinf(er):
        rp = 0.0
    elif math.isinf(et):  # no s passes, so all of it is reflected: Rp = 1 / er
        rp = 1 / er
    else:  # Tp = et Ts, Rs = er Rp, Ts + Rs = 1, Tp + Rp = 1
        rp = (et - 1) / (et * er - 1)
    tp = 1 - rp
    ts = 0.0 if math.isinf(et) else tp / et
    return ts, tp, 1 - ts, rp


_SP_FRACTIONS = ("reflectance", "transmittance")


def _sp_sides(spec: dict, who: str, polarizing: bool) -> list[tuple[dict, dict[str, str]]]:
    """A mirror's, splitter's or filter's entry as the entries of its s and p light, where its coating treats them
    apart (`reflectance` or `transmittance` as {s: ..., p: ...}, or an `sp_phase_deg`): [(entry for s, names), (entry
    for p, names)], each with those fractions replaced by its own, `names` what to call them in a message
    ('reflectance.s'). Otherwise [(spec, {})]: s and p alike."""
    split = [k for k in _SP_FRACTIONS if isinstance(spec.get(k), dict) and {"s", "p"} & set(spec[k])]
    if not split and "sp_phase_deg" not in spec:
        return [(spec, {})]
    if polarizing:
        raise SceneError(f"{who}: a polarizing beamsplitter sets its s and p shares by 'extinction_ratio' and "
                         "'reflected_extinction_ratio'; drop 'sp_phase_deg', or drop 'polarizing: true' for a "
                         "splitter of given s and p fractions")
    for k in split:
        if set(spec[k]) != {"s", "p"}:
            raise SceneError(f"{who}: '{k}' for s and p light apart is {{s: ..., p: ...}}, each a number from 0 to 1 "
                             f"or a spectrum (s: polarized across the plane of incidence, p: in it); got {spec[k]!r}")
    out = []
    for side in ("s", "p"):
        entry = dict(spec)
        for k in split:
            entry[k] = spec[k][side]
        out.append((entry, {k: f"{k}.{side}" for k in split}))
    return out


def _sp_phase(spec: dict, who: str) -> float:
    """A coating's `sp_phase_deg`: the phase of its reflected p amplitude against its reflected s one (default 0)."""
    if "sp_phase_deg" not in spec:
        return 0.0
    v = spec["sp_phase_deg"]
    if not (_is_number(v) and math.isfinite(v)):
        raise SceneError(f"{who}: 'sp_phase_deg' is the phase of the reflected p amplitude against the reflected s "
                         f"one, in degrees (the retardance on reflection; 0 for none), a finite number; got {v!r}")
    return float(v)


_RETARDANCE = {"quarter": 0.25, "half": 0.5}


def _polarization_surface(spec: dict, kind: str, name: str, pos: Vec, frame, radius: float, ap, el: Element,
                          who: str) -> Surface:
    """The plane of a polarizer, a waveplate or a Faraday rotator: thin and ideal, as a filter (no glass thickness,
    index or Fresnel reflection), acting on the light's polarization and its power only."""
    opening, bezel = (el.clear_aperture / 2, radius) if el.clear_aperture else (radius, 0.0)
    surface = Surface(name, name, POLARIZATION_TYPES[kind], pos, frame, opening, aperture=ap, stop_radius=bezel,
                      reflectance=0.0, transmittance=1.0)
    if kind in ("polarizer", "faraday_rotator"):
        what = "the light polarized along its transmission axis" if kind == "polarizer" else "the light"
        trans = _spectrum(spec.get("transmittance", 1.0), "transmittance", who)
        if _is_number(trans) and trans == 0:
            raise SceneError(f"{who}: 'transmittance' is the share of {what} that passes; it must be above 0")
        surface.transmittance = trans
    if kind == "polarizer":
        surface.pol_axis_deg = _angle(spec, "transmission_axis_deg", who)
        surface.extinction_ratio = _ratio(spec, "extinction_ratio", who, math.inf,
                                          "Tmax / Tmin: the light it passes polarized along its transmission axis "
                                          "over that across it")
    elif kind == "waveplate":
        ret = spec["retardance"]
        waves = _RETARDANCE.get(ret) if isinstance(ret, str) else ret
        if not (_is_number(waves) and 0 < waves and math.isfinite(waves)):
            raise SceneError(f"{who}: 'retardance' is 'quarter', 'half' or the delay of the slow axis in waves (a "
                             f"positive number, 0.25 for a quarter-wave plate); got {ret!r}")
        order = spec.get("order", 0)
        if not (isinstance(order, int) and not isinstance(order, bool) and order >= 0):
            raise SceneError(f"{who}: 'order' is the waveplate's order, the whole waves of retardance beyond "
                             f"'retardance' at its design wavelength: 0 for a zero-order plate (the default), 1, 2, "
                             f"... for a multi-order one; got {order!r}")
        if "design_wavelength_nm" in spec:
            surface.design_wavelength_nm = _positive(spec, "design_wavelength_nm", who)
        elif el.part is not None:
            raise SceneError(f"{who}: the record of part '{el.part}' gives no 'design_wavelength_nm'; a waveplate "
                             "part needs the wavelength its retardance holds at (fix the catalog record)")
        surface.pol_axis_deg = _angle(spec, "fast_axis_deg", who)
        surface.retardance_waves, surface.waveplate_order = float(waves), order
    else:
        surface.rotation_deg = _angle(spec, "rotation_deg", who)
    return surface


_ANGLE_MEANS = {"transmission_axis_deg": "the polarizer's transmission axis",
               "fast_axis_deg": "the waveplate's fast axis", "rotation_deg": "the turn of the polarization"}


def _angle(spec: dict, key: str, who: str) -> float:
    """An angle in degrees, finite and required: an unstated axis is a mistake, not 0."""
    if key not in spec:
        raise SceneError(f"{who}: give '{key}', {_ANGLE_MEANS[key]} in degrees, from the element's local x "
                         "(horizontal) toward its local y (up)")
    v = spec[key]
    if isinstance(v, float) and not math.isfinite(v):
        raise SceneError(f"{who}: '{key}' is an angle in degrees, a finite number; got {v!r}")
    return _number(spec, key, who, 0.0)

_POLARIZATION_FORMS = ("unpolarized, {linear_deg: 0} (linear, at that angle from the source's local x, horizontal, "
                       "toward its local y, up), {circular: right} or {circular: left} (right turns clockwise as seen "
                       "facing the oncoming light), or {jones: [Ex, Ey]} (two complex numbers along local x and y, as "
                       "text such as \"0.6\" and \"0.8j\")")


def _source_polarization(spec: dict, who: str) -> tuple[complex, complex] | None:
    """A source's 'polarization': None for unpolarized (the default), else a unit Jones vector (Ex, Ey) along the
    source's local x and y (Source.polarization)."""
    v = spec.get("polarization", "unpolarized")
    if v == "unpolarized":
        return None
    who = f"{who}: 'polarization'"
    if not (isinstance(v, dict) and len(v) == 1):
        raise SceneError(f"{who} must be one of {_POLARIZATION_FORMS}; got {v!r}")
    ((key, value),) = v.items()
    if key == "linear_deg":
        if not (_is_number(value) and math.isfinite(value)):
            raise SceneError(f"{who}: 'linear_deg' is the angle of the polarization from local x (horizontal) toward "
                             f"local y (up), in degrees; got {value!r}")
        a = math.radians(value)
        c, s = (round(math.cos(a)), round(math.sin(a))) if value % 90 == 0 else (math.cos(a), math.sin(a))
        return (complex(c), complex(s))
    if key == "circular":
        if value not in ("right", "left"):
            raise SceneError(f"{who}: 'circular' is right (turning clockwise as seen facing the oncoming light) or "
                             f"left; got {value!r}")
        r = 1 / math.sqrt(2)
        return (complex(r), complex(0.0, -r if value == "right" else r))
    if key == "jones":
        try:
            if not (isinstance(value, list) and len(value) == 2) or any(isinstance(c, bool) for c in value):
                raise TypeError
            ex, ey = (complex(c.replace(" ", "")) if isinstance(c, str) else complex(c) for c in value)
        except (TypeError, ValueError):
            raise SceneError(f"{who}: 'jones' is [Ex, Ey], two complex numbers along local x and y, each a number or "
                             f"text such as \"0.6\", \"0.8j\" or \"0.5+0.5j\"; got {value!r}") from None
        norm = math.hypot(abs(ex), abs(ey))
        if not (norm > 0 and math.isfinite(norm)):
            raise SceneError(f"{who}: 'jones' must be finite and not zero (it is normalized to unit length); got "
                             f"{value!r}")
        return (ex / norm, ey / norm)
    raise SceneError(f"{who} must be one of {_POLARIZATION_FORMS}; got {v!r}")
