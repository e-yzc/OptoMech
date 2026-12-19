"""What the optimizer minimises: each target's error in units of its tolerance (_residual), in the form that keeps the
least-squares step exact (ray by ray for a spread at zero, the fibre's higher modes for a coupling wanted at 1, a
dark port's field, a whole visibility's log), when a target is met (_met), the merit (_merit), and the hits of two
traces matched by ray and path (_matched). optimize re-exports every name here."""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from .. import wave
from ..analysis import report as analysis
from ..analysis.measures import both_directions
from ..scene import BEAM_MEASURES, WAVE_MEASURES, Scene, SceneError, Target


def _by_ray(t: Target) -> bool:
    return t.measure in analysis.SPREADS and t.target[0] == 0


def _into_mode(t: Target) -> bool:
    """A coupling wanted at 1: its residuals are the light in the fibre's higher modes, which, unlike the coupling,
    change to first order at the optimum, scaled so that their squares sum to ln(coupling) / ln(1 - tolerance)
    (_coupling_residual)."""
    return t.measure == "coupling" and t.target[0] == 1


_LEAST_COUPLING = 1e-300  # a coupling below this (the field's overlap underflows) counts as this: no slope there


def _coupling_residual(t: Target, h, sources: list[int] | None, fields=None) -> np.ndarray:
    """The residuals of a coupling wanted at 1: the light in the fibre's higher modes and what is left
    (wave.coupling_residuals, whose squares sum to 1 - c), scaled so that their squares sum to -ln(c) / -ln(1 - tol).

    -ln c is 1 - c to first order near c = 1, where the higher modes make the Gauss-Newton step exact. Away from it,
    it keeps the slope that 1 - c loses: a beam offset d from the mode has c = exp(-d^2 / w^2), so -ln c = d^2 / w^2
    and the residuals are linear in the offset however far the spot is from the core (1 - c is flat there). Summed
    over several couplings it is -ln of their product, so the search trades them against each other instead of
    buying one at the cost of another (the sum of 1 - c is indifferent to that). The square sum is at most 1
    exactly when the coupling is within its tolerance of 1."""
    r, c = wave.coupling_residuals(h, sources, with_coupling=True, every=None if fields is None else fields.groups(h))
    s = float((r * r).sum())  # 1 - c, the light outside the fundamental
    limit = -math.log(max(1.0 - t.tolerance, _LEAST_COUPLING))  # -ln of the least coupling that is met
    if not s > 0:
        return r
    loss = -math.log1p(-s) if s < 0.5 else -math.log(max(c, _LEAST_COUPLING))
    return r * math.sqrt(loss / (s * limit))


def _dark(t: Target) -> bool:
    """A port wanted dark (port_power 0): the power is flat there, quadratic in the phase between the paths. Its
    residuals are wave.port_residuals over sqrt(tolerance), whose squares sum to port_power / tolerance and which
    change to first order with that phase, with its sign: met when their length is at most 1."""
    return t.measure == "port_power" and t.target[0] == 0


def _whole_visibility(t: Target) -> bool:
    """A visibility wanted at 1: it falls only to second order with what moves it (a tilt, a defocus). Its residual is
    sqrt(ln(visibility) / ln(1 - tolerance)), as a coupling's (_coupling_residual): the overlap of two Gaussian beams
    falls as exp(-a tilt^2), so it is linear in the tilt however large, and Gauss-Newton steps onto the optimum instead
    of halving the way there. Met when it is at most 1, which is visibility >= 1 - tolerance."""
    return t.measure == "visibility" and t.target[0] == 1


def _quadratic(t: Target) -> bool:
    """Targets whose residuals form a vector that is within tolerance while its length is at most 1."""
    return _by_ray(t) or _into_mode(t) or _dark(t)


@contextmanager
def _field_errors(t: Target):
    """Identify the target for field measurement and allocation errors, including on trial steps."""
    try:
        yield
    except wave.FieldError as exc:
        raise SceneError(f"optimize target {t.measure} at '{t.at}': {exc}") from None


def _residual(t: Target, h, sources: list[int] | None = None, fields=None) -> np.ndarray:
    """A target's error in units of its tolerance. Squared and summed it is (measure - target)^2 / tolerance^2,
    except for a coupling or a visibility wanted at 1, where it is ln(measure) / ln(1 - tolerance), and a dark port
    (_dark), where it is port_power / tolerance: met when it is at most 1. sources: for that coupling, the wave sources to give residuals for (wave.coupling_residuals). fields: the
    trace's (analysis.fields), so that its field is computed once for every measure of it."""
    with _field_errors(t):
        if _into_mode(t):
            return _coupling_residual(t, h, sources, fields)
        if _dark(t):
            return wave.port_residuals(h, None if fields is None else fields.groups(h)) / math.sqrt(t.tolerance)
        if _whole_visibility(t):
            v = float(analysis.measure(h, t.measure, t.reference, fields)[0])
            loss = abs(math.log(max(v, _LEAST_COUPLING)))  # |ln v|: v a hair above 1 is rounding
            return np.array([math.sqrt(loss / -math.log(max(1.0 - t.tolerance, _LEAST_COUPLING)))], dtype=np.float64)
        if _by_ray(t):
            dev = ray_deviations(h, t.measure, t.reference)
            return (np.sqrt(h["power"] / h["power"].sum())[:, None] * dev / t.tolerance).flatten()
        error = measure(h, t.measure, t.reference, fields) - np.array(t.target, dtype=np.float64)
        return _wrapped(t, error) / t.tolerance


# Each hit's source, as the id of its source's first ray (target_hits adds it where several sources may arrive).
RAY_SOURCE = "ray_source"


def _wavefront_groups(h) -> list[np.ndarray] | None:
    """The hits (indices) of each beam whose wavefront the detector report fits on its own: per source, path (the
    optical branch, ignoring passive monitors and polarization copies) and direction
    of crossing (analysis.report._path_wavefronts). Light of different sources or paths has no common wavefront: a
    constant delay between them is no aberration. None where all the light is one such beam."""
    keys = []
    if RAY_SOURCE in h:
        keys.append(h[RAY_SOURCE].astype(np.int64))
    if "path" in h:
        keys.append(analysis.wavefront_paths(h).astype(np.int64))
    keys.append((h["dir"][:, 2] > 0).astype(np.int64))
    k = np.stack(keys, -1)
    if (k == k[:1]).all():
        return None
    _, inverse = np.unique(k, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    return [np.flatnonzero(inverse == g) for g in range(int(inverse.max()) + 1)]


def ray_deviations(h, name: str, reference: str | None = None) -> np.ndarray:
    """analysis.ray_deviations, but for wavefront_rms_waves each beam's error against its own fit (_wavefront_groups),
    in the order of the hits: the power-weighted mean square over all hits is then the power-weighted mean of the
    beams' squared rms. A beam that carries no power has rows of 0."""
    split = _wavefront_groups(h) if name == "wavefront_rms_waves" else None
    if split is None:
        return analysis.ray_deviations(h, name, reference)
    out = np.zeros((h["power"].size, 1), dtype=np.float64)
    for rows in split:
        part = {k: v[rows] for k, v in h.items()}
        if analysis.lit(part):
            out[rows] = analysis.wavefront_waves(part, reference)[:, None]
    return out


def measure(h, name: str, reference: str | None = None, fields=None) -> np.ndarray:
    """A target's measure as the optimizer takes it: analysis.measure, but wavefront_rms_waves of several beams
    (_wavefront_groups: sources, paths, directions) is the root of the power-weighted mean of their squared rms, each
    fitted on its own, where the detector report gives each beam's and no pooled number. One beam: the report's."""
    if name in BEAM_MEASURES and RAY_SOURCE in h:
        # A scene can have many sources that illuminate different detectors. Check
        # actual contributions, including light that carries no beamlets.
        lit_sources = h[RAY_SOURCE][h["power"] > 0]
        if lit_sources.size and (lit_sources != lit_sources[0]).any():
            raise wave.FieldError("several sources illuminate this detector. Give the target a 'source' "
                                  "to select one Gaussian beam.")
    if name == "wavefront_rms_waves" and _wavefront_groups(h) is not None:
        dev = ray_deviations(h, name, reference)
        w = h["power"]
        return np.sqrt((w * dev[:, 0] ** 2).sum() / w.sum())[None]
    return analysis.measure(h, name, reference, fields)


def _wrapped(t: Target, error):
    """A measure's error from its target; for pol_angle_deg taken modulo 180 deg into [-90, 90): a linear
    polarization at a and at a + 180 deg is the same."""
    return (error + 90) % 180 - 90 if t.measure == "pol_angle_deg" else error


def _merit(blocks) -> float:
    """Root sum of squares of the residuals; inf where there are none or they are not finite numbers, so such a
    trial is never taken for an improvement."""
    if blocks is None:
        return math.inf
    m = math.sqrt(sum(float((b * b).sum()) for b in blocks))
    return m if math.isfinite(m) else math.inf


def _key(h) -> np.ndarray:
    """Each hit's ray and path: a ray that reaches a detector along two paths (an interferometer) is two hits."""
    if "optical_path" in h:
        # A probe can move a ray across the edge of a passive monitor without changing its branch.
        return (h["ray"] * wave.PATH_MODULUS + h["optical_path"]) * 2 + h.get("pol_copy", 0)
    return h["ray"] * wave.PATH_MODULUS + h["path"] if "path" in h else h["ray"]


def _matched(h0, h1):
    """The hits (ray and path) present in both traces, in the same order: a mask on the first and the two sets of
    hits."""
    k0, k1 = _key(h0), _key(h1)
    order = np.argsort(k1, kind="stable")
    ids = k1[order]
    if ids.size == 0:
        both = np.zeros(k0.size, dtype=np.bool_)
        return both, {k: v[both] for k, v in h0.items()}, {k: v[:0] for k, v in h1.items()}
    pos = np.minimum(np.searchsorted(ids, k0), ids.size - 1)
    both = ids[pos] == k0
    pick = order[pos[both]]
    return both, {k: v[both] for k, v in h0.items()}, {k: v[pick] for k, v in h1.items()}


def _met(t: Target, block: np.ndarray) -> bool:
    """Whether a target's residuals are within its tolerance."""
    return float((block * block).sum()) <= 1 if _quadratic(t) else float(np.abs(block).max()) <= 1


def target_hits(scene: Scene, res, target: Target):
    """The light a target is about at its detector, or None when none arrives (or it carries no power)."""
    h = res.detector_hits.get(target.at)
    if h is not None and target.source is not None:
        first = res.chief_ray_ids[target.source]
        count = next(s.rays for s in scene.sources if s.name == target.source)
        m = (h["ray"] >= first) & (h["ray"] < first + count)
        if not m.all():
            h = {k: v[m] for k, v in h.items()} if bool(m.any()) else None
    elif h is not None and len(scene.sources) > 1:  # which source each hit is of (RAY_SOURCE: _wavefront_groups)
        firsts = np.array(sorted(res.chief_ray_ids[s.name] for s in scene.sources), dtype=np.int64)
        h = {**h, RAY_SOURCE: firsts[np.searchsorted(firsts, h["ray"], side="right") - 1]}
    if h is not None and target.measure in WAVE_MEASURES and both_directions(h):
        raise SceneError(f"optimize target {target.measure} at '{target.at}': light crosses the monitor in both "
                         "directions. Set direction: forward or backward on the monitor, or select one source "
                         "travelling in one direction.")
    return h if analysis.lit(h) else None


# Measures that read 0 where no light arrives (a power, the coupling into a fibre, a port's power): a target that asks
# at most some of them is met by a beam that misses the detector. Every other measure has no value without light.
DARK_ZERO = ("power", "coupling", "port_power")


def target_error(scene: Scene, res, target: Target) -> tuple[list[float] | None, float | None]:
    """A target's measured value and its distance from the wanted value (Euclidean for a 2-vector); (None, None)
    when no light reaches it (but for DARK_ZERO, which then read 0) or the measure cannot be taken."""
    h = target_hits(scene, res, target)
    if h is None:
        if target.measure in DARK_ZERO:
            return [0.0], abs(float(target.target[0]))
        return None, None
    try:
        value = measure(h, target.measure, target.reference, analysis.fields(res))
    except Exception:  # a field that cannot be measured (all beamlets degenerate): no value, like no light
        return None, None
    v = [float(x) for x in value]
    if not all(math.isfinite(x) for x in v):
        return None, None
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, target.target)))
    return v, err
