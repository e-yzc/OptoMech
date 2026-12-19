"""The beam measures at a detector: what a target asks of the light, what the optimizer drives and the report shows.

From the rays: power, centroid, tilt, the spreads (RMS radius, divergence, wavefront; ray by ray in ray_deviations)
and the polarization (Stokes vectors). From the field: coupling, port power and visibility, and the size of one
Gaussian beam (BEAM_MEASURES: wave.beam), with the beamlets of one trace kept once (Fields). analysis re-exports every name here."""

from __future__ import annotations

import math

import numpy as np

from .. import wave
from ..scene import BEAM_MEASURES, POLARIZATION_MEASURES, WAVE_MEASURES
from ..wave.masked import BEAMLET_ERROR_PER_SHARE, MASKED_ABOVE, PupilHits

# Below this a denominator is taken as zero: a direction component along a plane's normal (unitless). Never a power:
# a threshold on a power would change a measure with the unit of power.
TINY = 1e-12


def _nonzero(x: np.ndarray) -> np.ndarray:
    """x with every entry of magnitude below TINY moved out to +-TINY, keeping its sign: a ray (or a mean
    direction) that grazes a plane gives a large finite slope, not inf or NaN."""
    return np.where(np.abs(x) < TINY, np.copysign(np.full_like(x, TINY), x), x)


def total_power(hits: dict[str, np.ndarray]) -> float:
    return float(hits["power"].sum())


def lit(hits: dict[str, np.ndarray] | None) -> bool:
    """Whether these hits carry light. Rays of zero power (after a mirror of reflectance 0, a beamsplitter
    of transmittance 0) still arrive, but there is nothing to measure: no centroid, size or direction."""
    return hits is not None and hits["power"].size > 0 and total_power(hits) > 1e-300


def both_directions(hits: dict[str, np.ndarray]) -> bool:
    """Counter-propagating light has no common forward field in a detector frame."""
    z = hits["dir"][hits["power"] > 0, 2]
    return bool((z > 0).any() and (z < 0).any())


def _check_lit(hits: dict[str, np.ndarray]) -> None:
    if not lit(hits):
        raise ValueError("these hits carry no power: there is no beam to measure (check with analysis.lit first)")


def _mean_direction(hits: dict[str, np.ndarray]) -> np.ndarray:
    m = (hits["power"][:, None] * hits["dir"]).sum(0)
    # A balanced return has no mean axis. Never magnify summation noise into a direction.
    length = math.hypot(*m)
    return m / length if length > TINY * total_power(hits) else np.zeros_like(m)


def wavefront_waves(hits: dict[str, np.ndarray], reference: str | None) -> np.ndarray:
    """Optical path difference of every ray from a reference wave, in waves of its own wavelength.

    'focus': a spherical wave converging on the centroid of the hits in the detector plane. Each ray's
    path is taken at its closest approach to that point, so the result is zero for a perfect focus on the
    detector and holds defocus and aberration otherwise. Lateral position is not in it.
    'plane': the best-fitting plane wave. Each ray's path is taken where it crosses the plane through the
    centroid normal to the mean direction, and piston and tilt are fitted out: zero for a collimated beam.
    The detector is taken to be in air. Piston is removed per wavelength."""
    _check_lit(hits)
    w, d = hits["power"], hits["dir"]
    q = np.stack([hits["x"], hits["y"], np.zeros_like(hits["x"])], -1)
    centre = (w[:, None] * q).sum(0) / w.sum()
    if reference == "focus":
        path = hits["opl"] + (d * (centre - q)).sum(-1)
        basis = np.ones_like(path)[:, None]
    elif reference == "plane":
        m = _mean_direction(hits)
        t = ((centre - q) @ m) / _nonzero(d @ m)
        path = hits["opl"] + t
        cross = q + t[:, None] * d - centre
        basis = np.stack([np.ones_like(path), cross[:, 0], cross[:, 1]], -1)
    else:
        raise ValueError(f"unknown wavefront reference {reference!r}")
    waves = path / (hits["wavelength_nm"] * 1e-6)
    out = np.zeros_like(waves)
    for wl in np.unique(hits["wavelength_nm"]):
        g = hits["wavelength_nm"] == wl
        root = np.sqrt(w[g])[:, None]
        fit = np.linalg.lstsq(root * basis[g], root * waves[g, None], rcond=None)[0]
        out[g] = waves[g] - (basis[g] @ fit)[:, 0]
    return out


SPREADS = ("rms_radius_mm", "divergence_rms_mrad", "wavefront_rms_waves")


def ray_deviations(hits: dict[str, np.ndarray], measure: str, reference: str | None = None) -> np.ndarray:
    """One row per ray whose power-weighted RMS length is the measure: where the ray lands from the centroid (mm),
    its direction from the mean direction (mrad), or its wavefront error (waves)."""
    _check_lit(hits)
    w = hits["power"]
    if measure == "rms_radius_mm":
        xy = np.stack([hits["x"], hits["y"]], -1)
        return xy - (w[:, None] * xy).sum(0) / w.sum()
    if measure == "divergence_rms_mrad":
        # The full angle to the mean direction, 0 to pi: a ray travelling against it (a two-way monitor holding a
        # beam and its return) is pi from it, not folded onto it. arcsin for a ray within 90 deg (bit for bit what a
        # one-way detector always gave), pi - arcsin past it.
        d, m = hits["dir"], _mean_direction(hits)
        if not m.any():
            # Preserve the exact-cancellation convention: every ray is pi/2 from an undefined axis.
            return (500 * math.pi) * d
        along = d @ m
        across = d - along[:, None] * m
        sine = np.linalg.norm(across, axis=-1)
        acute = np.arcsin(np.minimum(sine, 1))
        angle = np.where(along < 0, math.pi - acute, acute)
        back = sine < 1e-300  # straight back along the mean: no transverse direction, the angle is pi all the same
        out = across * (1e3 * angle / np.maximum(sine, 1e-300))[:, None]
        if back.any() and (along[back] < 0).any():
            rows = back & (along < 0)
            out[rows] = 0.0
            out[rows, 0] = 1e3 * math.pi
        return out
    if measure == "wavefront_rms_waves":
        return wavefront_waves(hits, reference)[:, None]
    raise ValueError(f"unknown measure {measure!r}")


# ---------------------------------------------------------------- polarization

# Measures of the light's polarization at a detector (scene.POLARIZATION_MEASURES, the keys of a report's
# polarization block): Stokes S1..S3 over S0, the degree of polarization, and the angle of the linear part from the
# detector's local x toward its local y. A polarization whose polarized part (or linear part, for the angle) is below this share of the light has no angle.
_POL_TINY = 1e-9


def ray_stokes(jones: np.ndarray) -> np.ndarray:
    """Each ray's normalised Stokes vector (n, 3), S1..S3 over S0, from its Jones vector rotated into the detector
    plane (hits["jones"], see engine.trace.detector_jones). S1 is x against y,
    S2 +45 against -45 deg, S3 right against left circular as the source key `circular: right` gives it (a Jones
    vector (1, -i) / sqrt(2), turning clockwise as seen facing the oncoming light): S3 = 2 Im(Ex Ey*). A ray with
    no field in the plane (|jones| 0) has (0, 0, 0)."""
    ex, ey = jones[:, 0], jones[:, 1]
    ax, ay = np.abs(ex) ** 2, np.abs(ey) ** 2
    s0 = ax + ay
    cross = ex * np.conj(ey)
    s = np.stack([ax - ay, 2 * cross.real, 2 * cross.imag], -1)
    return np.where(s0[:, None] > 0, s / np.where(s0 > 0, s0, 1.0)[:, None], 0.0)


def stokes(hits: dict[str, np.ndarray]) -> np.ndarray:
    """The light's Stokes S1..S3 over S0 at a detector (3,): each ray's normalised Stokes vector weighed by its power,
    so the two incoherent copies of an unpolarized source add in power (and give 0 0 0 together). From the rays: light
    of one source along two paths to the detector adds here as if incoherent (polarization_block's `field` sums it
    coherently where the field is traced)."""
    if "jones" not in hits:
        raise ValueError("these hits carry no polarization: the scene is not polarized (give a source a "
                         "'polarization', or add a polarizer, waveplate, Faraday rotator or polarizing beamsplitter)")
    w = hits["power"]
    total = float(w.sum())
    if not total > 0:  # no light: no polarization (not a threshold, so the unit of power does not matter)
        return np.zeros(3, dtype=np.float64)
    return (w[:, None] * ray_stokes(hits["jones"])).sum(0) / total


def pol_measure(hits: dict[str, np.ndarray], name: str) -> float:
    """One of POLARIZATION_MEASURES at a detector, from the rays (stokes()). pol_angle_deg is in (-90, 90] (nan where
    the light has no linear part); a target on it is compared modulo 180 (optimize)."""
    s = stokes(hits)
    if name == "dop":
        return float(np.linalg.norm(s))
    if name == "pol_angle_deg":
        if math.hypot(float(s[0]), float(s[1])) <= _POL_TINY:
            return math.nan
        angle = 0.5 * math.degrees(math.atan2(float(s[1]), float(s[0])))
        return angle + 180 if angle <= -90 + 1e-12 else angle
    return float(s[POLARIZATION_MEASURES.index(name)])


def _same_beamlets(a: wave.Beamlets, b: wave.Beamlets) -> bool:
    """Whether two groups of beamlets are the same, array by array (and so give the same field)."""
    if a is b:
        return True
    if a.axis_sign != b.axis_sign or a.q.shape != b.q.shape:
        return False
    if (a.k, a.flat, a.missing, a.coherence) != (b.k, b.flat, b.missing, b.coherence):
        return False
    for x, y in ((a.q, b.q), (a.p, b.p), (a.opl, b.opl), (a.Q, b.Q), (a.c, b.c), (a.weight, b.weight),
                 (a.spread, b.spread), (a.share, b.share), (a.pol, b.pol), (a.copy, b.copy),
                 (a.kept, b.kept), (a.path, b.path), (a.ray, b.ray), (a.piece, b.piece)):
        if x is None or y is None:
            if (x is None) != (y is None):
                return False
        elif not np.array_equal(x, y, equal_nan=True):
            return False
    return True


class Fields:
    """The beamlets of one trace, each group kept once, so that what is measured from them and kept on them
    (wave.field_power, the costly part of a coupling) is computed once however often the trace is measured: by the
    targets, the report, the check of whether the field is resolved, the rays a field needs. Get it with fields(res), which keeps it on the
    trace result. groups(hits) is wave.groups(hits) with each group replaced by the one kept for that source where
    the two are the same array by array (the light of all sources at a detector, or one source's share of it, give
    the same group): a kept value never stands for other beamlets."""

    def __init__(self) -> None:
        self._kept: dict[int, list[wave.Beamlets]] = {}

    def groups(self, hits: dict[str, np.ndarray]) -> list[wave.Beamlets]:
        out = []
        for index, b in zip(wave.group_indices(hits), wave.groups(hits)):
            kept = self._kept.setdefault(index, [])
            same = next((k for k in kept if _same_beamlets(k, b)), None)
            if same is None:
                kept.append(b)
                same = b
            out.append(same)
        return out


def fields(res) -> Fields:
    """The Fields of a trace result, kept on it (made on first use): it lives and goes with that result."""
    kept = getattr(res, "_fields", None)
    if kept is None:
        kept = Fields()
        try:
            res._fields = kept
        except AttributeError:  # an object that takes no attribute: nothing is shared
            pass
    return kept


def _groups(hits: dict[str, np.ndarray], fields: Fields | None) -> list[wave.Beamlets]:
    return wave.groups(hits) if fields is None else fields.groups(hits)


def measure(hits: dict[str, np.ndarray], name: str, reference: str | None = None,
            fields: Fields | None = None) -> np.ndarray:
    """One beam measure at a detector, as an array of one or two numbers. The names are the report's keys.
    Every measure but 'power' needs light: check with lit() first. fields: the trace's (fields(res)), where the
    hits are of a trace result, so that a coupling shares its field with every other measure of that trace."""
    w = hits["power"]
    if name == "power":
        return w.sum()[None]
    _check_lit(hits)
    if name in WAVE_MEASURES and both_directions(hits):
        raise wave.FieldError(f"'{name}' needs one propagation direction. Set direction: forward or backward "
                              "on the monitor, or select one source travelling in one direction.")
    if name == "centroid_mm":
        return (w[:, None] * np.stack([hits["x"], hits["y"]], -1)).sum(0) / w.sum()
    if name == "tilt_mrad":  # the mean direction against the detector axis, as slopes along local x and y
        m = _mean_direction(hits)
        return 1e3 * m[:2] / _nonzero(m[2:3])
    if name == "coupling":
        return wave.total_coupling(hits, None if fields is None else fields.groups(hits))
    if name == "port_power":  # the power the field puts here: an interferometer's port, dark or bright
        return wave.port_power(hits, None if fields is None else fields.groups(hits))
    if name == "visibility":  # of the fringe between the two brightest paths here
        return wave.visibility(hits, None if fields is None else fields.groups(hits))
    if name in BEAM_MEASURES:
        return np.array([beam_size(hits, name, fields)])
    if name in POLARIZATION_MEASURES:
        return np.array([pol_measure(hits, name)])
    dev = ray_deviations(hits, name, reference)
    return np.sqrt((w * (dev * dev).sum(-1)).sum() / w.sum())[None]


def uses_masked_beam(hits: dict[str, np.ndarray], group: wave.Beamlets | None = None) -> bool:
    """Whether beam moments use the physical pupil correction. Only a single Gaussian is eligible."""
    if not isinstance(hits, PupilHits):
        return False
    if group is None:
        (group,) = wave.groups(hits)
    return BEAMLET_ERROR_PER_SHARE * wave.edge_share(group) > MASKED_ABOVE


def measured_beam(hits: dict[str, np.ndarray], group: wave.Beamlets) -> dict:
    """ISO moments of the light at a detector: the masked field of its physical pupil where there is one and the
    beamlets may read low by more than MASKED_ABOVE (they fall short by 3 to 4 times the share of the light their
    field lacks, wave.edge_share; BEAMLET_ERROR_PER_SHARE = 4 bounds it), else the beamlets (wave.beam). The choice
    depends on the geometry and the light, never on the ray count of the trace."""
    if isinstance(hits, PupilHits) and uses_masked_beam(hits, group):
        return hits.pupil.moments
    return wave.beam(group)


def beam_size(hits: dict[str, np.ndarray], name: str, fields: Fields | None = None) -> float:
    """One of BEAM_MEASURES of the light at a detector, from its traced field (wave.beam, as the report's wave block
    gives it): 'beam_diameter_mm' the larger of the two 4-sigma diameters along the beam's principal axes here,
    'beam_diameter_min_mm' the smaller, 'waist_diameter_mm' the larger of its waist's. The light must be one Gaussian
    beam: wave.FieldError where it is of several sources (a target then names its 'source'), a flat-top source's,
    or carries no traced field."""
    gs = [b for b in _groups(hits, fields) if b.power > 1e-300]
    if not gs:
        raise wave.FieldError(f"'{name}' is measured from the traced field, and this light carries none (a "
                              "'gaussian' source's field is traced)")
    if len(gs) > 1:
        raise wave.FieldError(f"the light here is of {len(gs)} sources, each a beam of its own: give the target a "
                              f"'source' to measure its '{name}'")
    if gs[0].flat:
        raise wave.FieldError(f"'{name}' is the size of a Gaussian beam, and this light is a flat-top source's: use a "
                              "'gaussian' source")
    b = measured_beam(hits, gs[0])
    key = "waist_diameter_mm" if name == "waist_diameter_mm" else "beam_diameter_mm"
    d = np.asarray(b[key], dtype=np.float64)
    return float(d.min() if name == "beam_diameter_min_mm" else d.max())
