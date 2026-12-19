"""How far a measure read from the rays may be off for the rays traced: a throughput's sampling error at a cut edge
(power_uncertainty) and any ray measure's (measure_uncertainty: the launch pattern and the cut edges). A caller can
trace again with more rays where these decide a pass or a fail. analysis re-exports every name here."""

from __future__ import annotations

import math

import numpy as np

from .. import wave
from ..engine.trace import TraceResult
from ..scene import POLARIZATION_MEASURES, Scene
from .measures import _nonzero, lit, measure, ray_deviations, ray_stokes

# A power fraction read from the rays (a throughput) is uncertain only where the light is cut: a ray whose launch
# neighbours do not all arrive stands for a cell of the launch pattern that the cut may cross anywhere.
# power_uncertainty is half the arriving power of those cells, weighed by the share of each ray's SAMPLING_NEIGHBOURS
# nearest launch neighbours that miss. Against closed forms (a 10 mm flat-top beam cut by a 6 mm round detector at
# three offsets, and by an 8 mm strip; 150 to 12800 rays, 25 cases) the true error was at most 0.53 of it (median
# about 0.1); a cut centred on the beam is exact, the launch pattern being made of rings. A threshold within
# SAMPLING_MARGIN of it is decided by the sampling: trace again with more rays to decide it.
SAMPLING_NEIGHBOURS = 6
SAMPLING_MARGIN = 1.0


def _launch_neighbours(n: int) -> np.ndarray:
    """(n, k) the nearest launch neighbours of each of a source's n rays (every source launches on wave.sunflower)."""
    hit = _NEIGHBOURS.get(n)
    if hit is None:
        from ..engine.spatial import nearest
        hit = _NEIGHBOURS[n] = nearest(wave.sunflower(n), SAMPLING_NEIGHBOURS)
        if len(_NEIGHBOURS) > 64:
            _NEIGHBOURS.pop(next(iter(_NEIGHBOURS)))
    return hit


_NEIGHBOURS: dict[int, np.ndarray] = {}


def _edge_neighbours(scene: Scene, hits: dict[str, np.ndarray], source: str | None = None):
    """Per source, group the hits by launch ray and count the neighbours that bring no power."""
    ray, power = hits["ray"], hits["power"]
    offset = 0
    for s in scene.sources:
        n = s.rays
        if source in (None, s.name) and n > 1 and s.given is None:  # given rays are no sample
            sel = (ray >= offset) & (ray < offset + n)
            if sel.any():
                local = ray[sel] - offset
                arrived = np.zeros(n)
                np.add.at(arrived, local, power[sel])
                nb = _launch_neighbours(n)
                yield sel, local, arrived, (~(arrived > 0))[nb].sum(1), nb.shape[1]
        offset += n


def power_uncertainty(scene: Scene, res: TraceResult, at: str, source: str | None = None) -> float:
    """How far the power reaching detector `at`, as a fraction of the power the sources emit, may be off for the ray
    count it was traced with (the cut edges' sampling; see SAMPLING_MARGIN). 0 where every ray's launch neighbours
    arrive as it does, or nothing arrives. source: of that source's light only, as a fraction of the power it emits
    (a per-source throughput, tolerance.throughput)."""
    h = res.detector_hits.get(at)
    emitted = sum(s.power for s in scene.sources if source in (None, s.name))
    if h is None or not len(h["power"]) or not emitted > 0:
        return 0.0
    u = 0.0
    for _, _, p, miss, count in _edge_neighbours(scene, h, source):
        u += 0.5 * float((p * miss).sum()) / count
    return u / emitted


def _edge_weights(scene: Scene, hits: dict[str, np.ndarray]) -> np.ndarray:
    """Per hit, the power of it the cut edges make uncertain (power_uncertainty's weighing, by hit): half the hit's
    power times the share of its ray's SAMPLING_NEIGHBOURS launch neighbours that bring no power to these hits. The
    hits may be one source's (residuals.target_hits): a ray's neighbours are of its own source."""
    out = np.zeros(len(hits["power"]))
    for sel, local, _, miss, count in _edge_neighbours(scene, hits):
        out[sel] = 0.5 * hits["power"][sel] * (miss / count)[local]
    return out


# The measures measure_uncertainty estimates: every one taken from the rays. The field's (scene.WAVE_MEASURES) are
# resolved by their own ray count (report.rays_needed), not here.
# A target within MEASURE_MARGIN of its sampling error (measure_uncertainty) of its tolerance is decided by the
# sampling.
MEASURE_MARGIN = 1.5
RAY_MEASURES = ("power", "centroid_mm", "tilt_mrad", "rms_radius_mm", "divergence_rms_mrad", "wavefront_rms_waves",
                *POLARIZATION_MEASURES)


def _local_index(scene: Scene, hits: dict[str, np.ndarray]) -> np.ndarray:
    """Each hit's ray as its index among its own source's rays (its place on that source's launch pattern)."""
    out = hits["ray"].astype(np.int64).copy()
    offset = 0
    for s in scene.sources:
        sel = (hits["ray"] >= offset) & (hits["ray"] < offset + s.rays)
        out[sel] -= offset
        offset += s.rays
    return out


def measure_uncertainty(scene: Scene, hits: dict[str, np.ndarray], name: str, reference: str | None = None) -> float:
    """How far a measure of these hits (measure()'s, in its units; for a 2-vector the length of its change, as a
    target's error is a distance) may be off for the ray count it was traced with. Two parts, added:

    - the launch pattern: the largest difference between the measure of two interleaved halves of the rays, by
      launch index (even against odd, and indices 0 and 3 of every four against 1 and 2, which keeps the halves at
      the same radii). A mean such as a centroid or a tilt carries the pattern's own offset (a sunflower's centroid
      is off its centre by about 0.5 R / n with a ray source's even weights, 0.2 R / n with a wave source's; R its
      radius, n its rays), an RMS the pattern's quadrature in radius.
      Not for 'power': the sum of an uncut source's rays is its power.
    - the cut edges, as power_uncertainty bounds a throughput: each hit's uncertain power (_edge_weights) moved in
      or out of the weighted sum the measure is, to first order. For a mean (centroid, tilt, Stokes) the uncertain
      power times the hit's distance from the mean, over the power; for an RMS spread its square's change (uncertain
      power times |d^2 - rms^2|, over the power) taken back through the root (the centroid's own move is second
      order in an RMS about it).

    An estimate, not a bound: against traces of 400000 rays (14 scenes: flat-top, Gaussian and point sources; a
    beam cut by a detector's rim, focused by a singlet on and off axis, in and out of focus; 150 to 4000 rays; a
    centroid, tilt, RMS radius and divergence each, 1584 cases) the true error was a median 0.13 of it, 0.21 at the
    95th percentile and at most 1.13 (two cases over 1, both an RMS radius out of focus; 1.35 in a finer scan of
    that scene's ray counts); hence MEASURE_MARGIN.
    0 where nothing arrives. ValueError for a measure of the field (WAVE_MEASURES): its sampling is the beamlets'
    (rays_needed)."""
    if name not in RAY_MEASURES:
        raise ValueError(f"{name!r} is not a measure of the rays: {RAY_MEASURES}")
    if not lit(hits):
        return 0.0
    if all(s.given is not None for s in scene.sources):  # rays given one by one are the light, not a sample of it
        return 0.0
    halves = 0.0
    if name != "power":
        i = _local_index(scene, hits)
        for split in (i % 2 == 0, np.isin(i % 4, (0, 3))):
            parts = [{k: v[m] for k, v in hits.items()} for m in (split, ~split)]
            if not all(lit(p) for p in parts):
                continue
            try:
                a, b = (np.asarray(measure(p, name, reference), dtype=np.float64) for p in parts)
            except (ValueError, np.linalg.LinAlgError):
                continue
            d = float(np.linalg.norm(a - b))
            if name == "pol_angle_deg":  # an angle mod 180
                d = min(d, 180.0 - d)
            if math.isfinite(d):
                halves = max(halves, d)
    return halves + _edge_uncertainty(scene, hits, name, reference)


def _edge_uncertainty(scene: Scene, hits: dict[str, np.ndarray], name: str, reference: str | None) -> float:
    """measure_uncertainty's part from the cut edges (see there)."""
    du = _edge_weights(scene, hits)
    if not du.any():
        return 0.0
    w = hits["power"]
    total = float(w.sum())
    if name == "power":
        return float(du.sum())
    if name in ("centroid_mm", "tilt_mrad"):
        if name == "centroid_mm":
            f = np.stack([hits["x"], hits["y"]], -1)
        else:  # each ray's slopes along local x and y, as tilt_mrad gives the mean direction's
            d = hits["dir"]
            f = 1e3 * d[:, :2] / _nonzero(d[:, 2:3])
        mean = measure(hits, name)
        return float((du * np.linalg.norm(f - mean, axis=-1)).sum()) / total
    if name in POLARIZATION_MEASURES:
        s = ray_stokes(hits["jones"])
        mean = (w[:, None] * s).sum(0) / total
        if name.startswith("stokes_"):
            i = POLARIZATION_MEASURES.index(name)
            return float((du * np.abs(s[:, i] - mean[i])).sum()) / total
        if name == "dop":
            return float((du * np.linalg.norm(s - mean, axis=-1)).sum()) / total
        linear = float(np.hypot(mean[0], mean[1]))  # pol_angle_deg: half the angle of (S1, S2)
        u12 = float((du * np.linalg.norm(s[:, :2] - mean[:2], axis=-1)).sum()) / total
        return 90.0 if u12 >= linear else math.degrees(0.5 * math.asin(u12 / linear))
    dev = ray_deviations(hits, name, reference)
    sq = (dev * dev).sum(-1)
    rms2 = float((w * sq).sum()) / total
    d2 = float((du * np.abs(sq - rms2)).sum()) / total
    return math.sqrt(rms2) - math.sqrt(max(rms2 - d2, 0.0))
