"""Turn a TraceResult into a JSON-friendly report with actionable diagnostics."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from importlib.util import find_spec
from typing import Any

import numpy as np

from .. import mechanics, wave
from ..engine.trace import TraceResult
from ..mechanics import cad
from ..scene import CAD_MODULES, Scene
from ..scene import POLARIZATION_MEASURES as POLARIZATION_MEASURES
from ..wave.coupling import guided_power
from ..wave.moments import _stokes_field
from .field_quality import FieldReport, Preview

# The beam measures and their sampling errors live in measures.py and uncertainty.py; every name is re-exported here.
from .measures import (
    _POL_TINY,
    Fields,
    _groups,
    _nonzero,
    fields,
    lit,
    measure,
    measured_beam,
    ray_deviations,
    stokes,
    total_power,
)
from .measures import SPREADS as SPREADS
from .measures import TINY as TINY
from .measures import _check_lit as _check_lit
from .measures import _mean_direction as _mean_direction
from .measures import _same_beamlets as _same_beamlets
from .measures import beam_size as beam_size
from .measures import both_directions as _both_directions
from .measures import pol_measure as pol_measure
from .measures import ray_stokes as ray_stokes
from .measures import wavefront_waves as wavefront_waves
from .uncertainty import _NEIGHBOURS as _NEIGHBOURS
from .uncertainty import MEASURE_MARGIN as MEASURE_MARGIN
from .uncertainty import RAY_MEASURES as RAY_MEASURES
from .uncertainty import SAMPLING_MARGIN as SAMPLING_MARGIN
from .uncertainty import SAMPLING_NEIGHBOURS as SAMPLING_NEIGHBOURS
from .uncertainty import _edge_uncertainty as _edge_uncertainty
from .uncertainty import _edge_weights as _edge_weights
from .uncertainty import _launch_neighbours as _launch_neighbours
from .uncertainty import _local_index as _local_index
from .uncertainty import measure_uncertainty as measure_uncertainty
from .uncertainty import power_uncertainty as power_uncertainty

COLLIMATED_FOCUS_MM = 10_000.0


def _r(x, digits: int = 6):
    return None if x is None else round(float(x), digits)


def _power(x) -> float:
    """A power for the report: six decimals, and six significant figures below 1e-3, so that a leak through a filter
    (1e-9 of a laser), or a source of small power, does not read as 0."""
    x = float(x)
    return _r(x) if abs(x) >= 1e-3 else float(f"{x:.6g}")


def _stokes_figures(s: np.ndarray) -> dict:
    """The block's numbers from S1..S3 over S0: the Stokes values, the degree of polarization, the angle of the
    polarization ellipse's major axis (deg, in (-90, 90], from local x toward local y; None where the light has no
    linear part) and its ellipticity (minor over major axis of the polarized part, + for right-handed, as S3; None
    where the light is unpolarized)."""
    dop = float(np.linalg.norm(s))
    linear = float(math.hypot(s[0], s[1]))
    angle = None
    if linear > _POL_TINY:
        angle = 0.5 * math.degrees(math.atan2(float(s[1]), float(s[0])))
        if angle <= -90 + 1e-12:
            angle += 180
    ellipticity = math.tan(0.5 * math.asin(max(-1.0, min(1.0, float(s[2]) / dop)))) if dop > _POL_TINY else None
    out = {"stokes_s1": s[0], "stokes_s2": s[1], "stokes_s3": s[2], "dop": min(dop, 1.0), "pol_angle_deg": angle,
           "ellipticity": ellipticity}
    return {k: None if v is None else _r(v, 4 if k == "pol_angle_deg" else 6) + 0.0 for k, v in out.items()}  # no -0.0


# A source whose field puts less than this share of the sources' port power at a detector is left out of the field's
# Stokes there (field_stokes): a dark fringe, whose field may not be measurable, adds at most this much.
DARK_SHARE = 1e-9


def field_stokes(gs: list[wave.Beamlets], n: int = 64) -> np.ndarray | None:
    """Integrated Stokes vector normalized by intensity. For one path, sample its Jones field on
    the moments grid. For multiple paths, integrate the polarization coherency matrix with the
    same path delays and edge corrections as port power. Independent sources add in power."""
    if all(b.pol is None for b in gs):
        return None
    ports = [wave._port(b) for b in gs]
    threshold = DARK_SHARE * sum(ports)
    total = np.zeros(4, dtype=np.float64)
    for b, port in zip(gs, ports):
        if not port > threshold:
            continue  # (all but) dark here: nothing to add
        if b.pol is None:  # independent scalar light in a mixed detector adds intensity only
            total[0] += port
            continue
        if wave.path_count(b) > 1:
            x, y = b.pol.T

            # Analyzer powers recover the diagonal difference and both quadratures of Ex Ey*.
            # Keep the copy labels: orthogonal copies of unpolarized input add incoherently.
            def intensity(component: np.ndarray) -> float:
                projected = replace(b, pol=np.column_stack((component, np.zeros_like(component))))
                return float(wave.port_products(projected)[1].real.sum())

            s0 = float(wave.port_products(b)[1].real.sum())
            if s0 > 0:
                total[0] += port
                total[1:] += port * (np.array([2 * intensity(x), intensity(x + y), intensity(x + 1j * y)]) / s0 - 1)
            continue
        try:
            E, power = _stokes_field(b, n)
        except wave.FieldError:
            return None
        scale = port / max(power, 1e-300)
        for t in range(E.shape[1] // 2):
            ex, ey = E[:, 2 * t], E[:, 2 * t + 1]
            ax, ay, cross = np.abs(ex) ** 2, np.abs(ey) ** 2, ex * np.conj(ey)
            total += scale * np.array([(ax + ay).sum(), (ax - ay).sum(), 2 * cross.real.sum(), 2 * cross.imag.sum()])
    if not total[0] > 0:
        return None
    return total[1:] / total[0]


def polarization_block(hits: dict[str, np.ndarray], gs: list[wave.Beamlets] | None = None) -> dict:
    """A detector's polarization block (polarized scenes only): Stokes S1..S3 over S0, degree of polarization, the
    linear angle (deg from the detector's local x toward its local y) and the ellipticity, from the rays (stokes()).
    With gs, the beamlets of a traced field: the same from the summed field under `field`."""
    out = _stokes_figures(stokes(hits))
    if gs:
        s = field_stokes(gs)
        if s is not None:
            out["field"] = _stokes_figures(s)
    return out


def wavefront_paths(hits: dict[str, np.ndarray]) -> np.ndarray:
    """One geometric fit per optical branch, independent of whether the field is traced.
    A whole-wave step can join two field pieces but still needs separate pistons in raw OPL.
    Passive monitors and polarization copies add no branch."""
    if "optical_path" in hits:
        return hits["optical_path"]
    if "pol_copy" in hits:
        return wave._copy_free_paths(hits["ray"], hits["path"], hits["pol_copy"])
    return hits["path"]


def _path_wavefronts(hits: dict[str, np.ndarray]) -> list[dict]:
    """One source's wavefront fits, split by crossing direction and optical path."""
    if "path" not in hits:
        return []
    path = wavefront_paths(hits)
    z = hits["dir"][:, 2]
    if (path == path[0]).all() and not _both_directions(hits):
        return []
    # Sort once so many paths do not require a scan of all the hits for each one.
    forward = z > 0
    order = np.lexsort((path, forward))
    cuts = np.flatnonzero((np.diff(path[order]) != 0) | np.diff(forward[order])) + 1
    rows = []
    for indices in np.split(order, cuts):
        group = {k: hits[k][indices] for k in ("x", "y", "dir", "opl", "power", "wavelength_nm")}
        if not lit(group):
            continue
        info = _ray_report(group, fit=True)
        first = indices[0]
        rows.append({"direction": "forward" if forward[first] else "backward", "path": int(path[first]),
                     **{key: info[key] for key in ("rays", "power", "mean_opl_mm", "wavefront_reference",
                                                   "wavefront_rms_waves")}})
    return sorted(rows, key=lambda row: -row["power"])


def detector_report(hits: dict[str, np.ndarray], fields: Fields | None = None, *, mixed_sources: bool = False,
                    fiber_paths: list[dict] | None = None, interactive: bool = False,
                    quality: FieldReport | None = None) -> dict:
    """Keep geometric power and spot measures, fitting wavefronts only within a single source and path.
    At a multi-source detector summarize() also calls this separately for each source."""
    if not lit(hits):
        return {"rays": int(hits["power"].size), "power": 0.0, "dark": True}
    paths = [] if mixed_sources else _path_wavefronts(hits)
    out = _ray_report(hits, fit=not (mixed_sources or paths))
    if len(paths) == 1:  # another path had zero power
        for key in ("wavefront_reference", "wavefront_rms_waves"):
            out[key] = paths[0][key]
    elif paths:
        out["wavefront_by_path"] = paths
        out["power_basis"] = "ray_counted"
        out["power_note"] = "Ray powers add without interference. The wavefront fit removes piston per path."
    traced = "beam_source" in hits and bool((hits["beam_source"] != -1).any())
    wave_block = None
    if traced:
        if fields is None and "jones" in hits:
            fields = Fields()  # share the fitted beam window with the field Stokes measurement
        wave_block = out["wave"] = wave_report(hits, fields, interactive=interactive, quality=quality)
        if "port_power" in wave_block:
            out["power_basis"] = "ray_counted"
            key = "by_source" if mixed_sources else "wavefront_by_path"
            out["power_note"] = ("Power counts rays without interference. Use wave.port_power for the fringe "
                                 f"and {key} for individual wavefronts.")
    if "chief_Q" in hits:
        out["fiber"] = fiber_block(hits, wave_block, fiber_paths)
    if "jones" in hits and hits["jones"].any():  # a scalar source can share this detector with a polarized one
        gs = None
        if wave_block is not None and "skipped" not in wave_block:
            gs = [b for b in _groups(hits, fields) if b.power > 1e-300]
        out["polarization"] = polarization_block(hits, gs)
    return out


def _ray_report(hits: dict[str, np.ndarray], *, fit: bool) -> dict:
    # Preserve the raw crossing count. Only illuminated rays define spot extent, focus and wavefront.
    rays = hits["power"].size
    lit_rows = hits["power"] > 0
    if not lit_rows.all():
        hits = {key: hits[key][lit_rows] for key in ("x", "y", "dir", "power", "opl", "wavelength_nm")}
    w = hits["power"]
    total = w.sum()
    centroid = measure(hits, "centroid_mm")
    dp = ray_deviations(hits, "rms_radius_mm")
    rms = measure(hits, "rms_radius_mm")[0]
    d = hits["dir"]
    divergence = measure(hits, "divergence_rms_mrad")[0] / 1e3
    tilt = measure(hits, "tilt_mrad")

    # Plane shift along the detector axis that minimises the RMS spot.
    slope = d[:, :2] / _nonzero(d[:, 2:3])
    dv = slope - (w[:, None] * slope).sum(0) / total
    denom = (w * (dv * dv).sum(-1)).sum()
    # A focus further away than COLLIMATED_FOCUS_MM is reported as a collimated beam. So is a beam
    # whose angular spread is below that of a beam of its size focusing at that distance: near
    # perfect collimation the leftover slopes are aberration, and the fitted focus means nothing.
    # Light crossing the plane both ways has no focus and is not one beam: null, as the wavefront is for it.
    shift = rms_best = collimated = None
    if hits["x"].size > 1 and not _both_directions(hits):
        collimated = True
        if denom > 1e-18 * total:  # a spread of slopes (rad^2), whatever the unit of power
            candidate = -(w * (dp * dv).sum(-1)).sum() / denom
            if abs(float(candidate)) <= COLLIMATED_FOCUS_MM and float(divergence) * COLLIMATED_FOCUS_MM > float(rms):
                collimated = False
                shift = candidate
                moved = dp + shift * dv
                rms_best = np.sqrt((w * (moved * moved).sum(-1)).sum() / total)
    # The wavefront is judged against what the beam is closest to: a plane wave if it is collimated,
    # otherwise a wave converging on this detector.
    reference = wavefront = None
    if fit and collimated is not None:
        reference = "plane" if collimated else "focus"
        wavefront = measure(hits, "wavefront_rms_waves", reference)[0]

    return {
        "rays": int(rays),
        "power": _power(total),
        "centroid_mm": [_r(centroid[0]), _r(centroid[1])],
        "rms_radius_mm": _r(rms),
        "max_radius_mm": _r(np.linalg.norm(dp, axis=-1).max()),
        "divergence_rms_mrad": _r(divergence * 1e3),
        "tilt_mrad": [_r(tilt[0]), _r(tilt[1])],
        "wavefront_rms_waves": _r(wavefront),
        "wavefront_reference": reference,
        "mean_opl_mm": _r((w * hits["opl"]).sum() / total),
        "collimated": collimated,
        "best_focus_shift_mm": _r(shift),
        "rms_radius_at_best_focus_mm": _r(rms_best),
    }


# Ghost paths a detector report lists (the brightest first), and the share of the signal's irradiance from which a
# ghost path is a diagnostic. Irradiance here is the mean over a disc of the light's RMS radius about its centroid.
GHOST_PATHS = 5
GHOST_IRRADIANCE_LIMIT = 0.01
_MIN_RADIUS_MM = 1e-3  # a ghost focused tighter than this is taken to be this size
GHOST_MIN_RAYS = 10  # a path of fewer rays has no spot to measure: no irradiance, no diagnostic
# A polarizer is named where it passes less than POLARIZER_CROSSED of the forward light that meets it (trace's
# polarizer_light), once that light carries at least POLARIZER_MIN_MET of the launched power.
POLARIZER_CROSSED = 1e-3
POLARIZER_MIN_MET = 1e-3


def _g(x: float, digits: int = 4) -> float:
    """A number to `digits` significant figures: ghost powers span many decades."""
    return float(f"{float(x):.{digits}g}")


def ghost_report(signal: dict[str, np.ndarray] | None, ghosts: dict[str, np.ndarray] | None, order: int,
                 surfaces: list, *, alerts: list[dict] | None = None) -> dict:
    """The ghost light at one detector: its power and rays, and its paths (by the surfaces of their first two
    reflections, brightest first), each with its power, spot, and irradiance against the signal's (the light
    itself, `signal`). `order` is the most reflections traced. Collect concentrated ghosts in
    `alerts` even when they fall outside the displayed power ranking."""
    out: dict[str, Any] = {"order_traced": order, "rays": 0, "power": 0.0, "paths": []}
    if ghosts is None or not lit(ghosts):
        return out
    sig_power = total_power(signal) if signal is not None and lit(signal) else 0.0
    sig_irr = None
    if sig_power > 0 and signal is not None:  # signal is lit where sig_power > 0
        r = max(float(measure(signal, "rms_radius_mm")[0]), _MIN_RADIUS_MM)
        sig_irr = sig_power / (math.pi * r * r)
    power = total_power(ghosts)
    out.update(rays=int(ghosts["power"].size), power=_g(power),
               share_of_signal=_g(power / sig_power) if sig_power > 0 else None)
    key = ghosts["via"][:, 0] * (len(surfaces) + 1) + ghosts["via"][:, 1] + 1
    # The hits grouped by path once (a stable sort keeps each path's hits in their order, so its sums are as over a
    # mask), each path's power summed, the paths ranked by power for display.
    by_path = np.argsort(key, kind="stable")
    ordered = key[by_path]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    del ordered
    ends = np.append(starts[1:], key.size)
    ranked = []
    for a0, b0 in zip(starts.tolist(), ends.tolist(), strict=True):
        rows = by_path[a0:b0]
        p = float(ghosts["power"][rows].sum())
        if not p <= 0:
            ranked.append((rows, p))
    ranked.sort(key=lambda q: -_g(q[1]))  # stable: equal powers keep their paths' order
    paths = []
    for rank, (rows, p) in enumerate(ranked):
        displayed = rank < GHOST_PATHS
        if not displayed and (alerts is None or not sig_irr or rows.size < GHOST_MIN_RAYS):
            continue
        sub = {f: ghosts[f][rows] for f in ("x", "y", "power")}
        rms = float(measure(sub, "rms_radius_mm")[0])
        ratio = None
        if sig_irr and rows.size >= GHOST_MIN_RAYS:
            ratio = p / (math.pi * max(rms, _MIN_RADIUS_MM) ** 2) / sig_irr
        warn = ratio is not None and ratio >= GHOST_IRRADIANCE_LIMIT
        if not displayed and not warn:
            continue
        a, b = ghosts["via"][rows[0]].tolist()
        path: dict[str, Any] = {"reflections": [surfaces[i].name for i in (a, b) if i >= 0],
                "orders": sorted(set(ghosts["order"][rows].tolist())), "rays": int(rows.size), "power": _g(p),
                "share_of_signal": _g(p / sig_power) if sig_power > 0 else None}
        centroid = measure(sub, "centroid_mm")
        path.update(centroid_mm=[_r(centroid[0]), _r(centroid[1])], rms_radius_mm=_g(rms))
        if ratio is not None:
            path["irradiance_vs_signal"] = _g(ratio)
        if warn and alerts is not None:
            alerts.append(path)
        if displayed:
            paths.append(path)
    out["paths"] = paths
    if len(ranked) > GHOST_PATHS:
        out["other_paths"] = {"count": len(ranked) - GHOST_PATHS,
                              "power": _g(sum(_g(q[1]) for q in ranked[GHOST_PATHS:]))}
    return out


# More beamlets than this at one detector and the field is not summed: it would take minutes on the CPU.
MAX_BEAMLETS = 40_000
# Above this phase error (radians) the beamlets are too wide to resolve the field (wave.expansion_error). Set against
# independent references (a direct overlap of the traced wavefront with the fibre mode, and an exact angular-spectrum
# propagation): an f/4.8 singlet focused on a fibre (GPX12-018) couples 0.0037 more than
# the reference at 0.046 rad and 0.0001 more at 0.017; an LA1951 focused on another fibre 0.0055 more
# at 0.038; at 0.25 to 2.4 rad the coupling is 0.02 to 0.2 off. So below this limit a coupling is good to about 1%.
EXPANSION_LIMIT = 0.05


# Where the beam was cut on its way to a fibre (an aperture or an edge that stops part of it), the beamlets' field lacks
# a share s of the light that passed (wave.edge_share, as the beamlet width: rays^-1/2). The coupling is normalised to
# that light (wave.edge_power), which is right to first order in the width; what is left of the error is taken as
# EDGE_RESIDUAL times the coupling times s^2, and the field counts as blurred above EDGE_LIMIT of it. A Gaussian beam
# cut at its 1/e^2 radius (or at 0.6 of it) and focused on a matched fibre
# (couplings 0.86 and 0.51) is within 0.002 of the closed form where s is 0.06 to 0.24, and 0.006 off at s = 0.32 (0.013 where the beam is
# also wide in angle, NA 0.1, where the paraxial closed form itself is 0.003 off): 0.25 bounds those where s is large.
# Where it is small, what is left (up to 0.0012 at s = 0.06) is how the rays sample the cut, not the beamlets' blur.
EDGE_RESIDUAL = 0.25
EDGE_LIMIT = 0.005


def _edge(hits: dict[str, np.ndarray], gs: list) -> tuple[float, float]:
    """The largest share of the light missing at a cut edge among the sources (wave.edge_share), and at a fibre the
    largest error in coupling it leaves (EDGE_RESIDUAL; 0 at a detector without a fibre mode, where nothing is
    normalised to it). (0, 0) for a beam that was not cut."""
    at_fibre = "mode_radius_mm" in hits
    share = error = 0.0
    for b in gs:
        s = wave.edge_share(b)
        if s > 0:
            share = max(share, s)
            if not at_fibre:
                continue
            try:
                eta = wave.mode_share(wave.mode_overlaps(b, wave.mode_radius(hits, b)))
            except wave.FieldError:
                continue
            error = max(error, EDGE_RESIDUAL * eta * s * s)
    return share, error


def rays_needed(hits: dict[str, np.ndarray], gs: list | None = None) -> int | None:
    """The rays per wave source that would bring the beamlets' spread error at this detector to 0.6 of
    EXPANSION_LIMIT (wave.attach, beam_rays_per_radian), and the coupling error left at a cut edge (_edge, which goes as
    1 / rays) to 0.6 of EDGE_LIMIT, in hundreds; None when neither is what keeps the field from being resolved (more
    rays would not help) or the hits carry no estimate. gs: wave.groups(hits), where known."""
    if "beam_rays_per_radian" not in hits:
        return None
    gs = [b for b in (wave.groups(hits) if gs is None else gs) if b.power > 1e-300]
    need = 0.0
    spread = max((float((b.weight * b.spread).sum() / b.weight.sum()) if b.spread is not None else 0.0) for b in gs) \
        if gs else 0.0
    if spread > EXPANSION_LIMIT:
        per = float(hits["beam_rays_per_radian"][hits["beam_owner"] >= 0].max())
        need = per * (0.6 * EXPANSION_LIMIT) ** (-2 / 3)
    edge = _edge(hits, gs)[1]
    if edge > EDGE_LIMIT and "beam_edge_rays" in hits:
        rays = hits["beam_edge_rays"][hits["beam_owner"] >= 0]
        if rays.size and float(rays.min()) > 0:  # every source's beamlets narrow with more rays
            need = max(need, float(rays.max()) * edge / (0.6 * EDGE_LIMIT))
    if not need > 0:
        return None
    return int(math.ceil(need / 100) * 100)


def fiber_report(hits: dict[str, np.ndarray], paths: list[dict] | None = None) -> dict:
    """The paraxial coupling at a fibre face (wave.paraxial, the scene's `coupling: {model: paraxial}`): 'coupling'
    (the share of the Gaussian sources' light here that enters the mode), 'coupled_power', 'model', and of the path
    that brings the most light: 'beam_coupling' (its chief beam's, before aberration and cuts), 'aberration_waves'
    (its rms higher-order wavefront error) and 'passed' (the share of its beam that passed the cuts on its way).
    'rough' indicates strong aberration. 'insufficient_fit_rays' gives the fewest illuminated rays on any
    undersampled path. 'rank_deficient_fit' indicates a pupil that cannot constrain a quadratic fit.
    'clipped_mismatch' warns that the cut changes the mode overlap."""
    if paths is None:
        paths = wave.paraxial.path_couplings(hits)
    arrived = wave.paraxial.arrived(hits)
    eta = wave.paraxial.coupling_from_paths(paths, arrived)
    out: dict = {"model": "paraxial", "coupling": _r(eta), "coupled_power": _power(eta * arrived)}
    if paths:
        # Equal-power arms can swap order when a monitor changes the path IDs or summation order.
        peak = max(g["power"] for g in paths)
        tied = (g for g in paths if math.isclose(g["power"], peak, rel_tol=1e-12))
        main = max(tied, key=lambda g: (g["paraxial"], g["passed"], g["aberration_waves"] is not None,
                                        -(g["aberration_waves"] or 0.0)))
        rms = None if main["aberration_waves"] is None else _r(main["aberration_waves"], 4)
        out.update(beam_coupling=_r(main["paraxial"]), aberration_waves=rms, passed=_r(main["passed"]))
        if len(paths) > 1:
            out["paths"] = len(paths)
        out.update(wave.paraxial.fit_quality(paths))
    lost = float(hits["power"][(hits["chief_source"] >= 0) & ~hits["chief_ok"]].sum())
    if lost > 0 and arrived > 0:
        out["power_without_chief_beam"] = _r(lost / arrived)
    return out


def fiber_block(hits: dict[str, np.ndarray], wave_block: dict | None, paths: list[dict] | None = None) -> dict:
    """fiber_report for a report read by a person or an agent: where the paraxial coupling is
    'rough' and the trace has the field's (wave_block's 'coupling'), the field's is reported instead ('model':
    'field', the paraxial one kept as 'paraxial_coupling'), so a strongly aberrated beam (0.11 paraxial against 0.65
    field) never reads as the paraxial number. The optimizer keeps
    the paraxial coupling throughout: its judge must not change model mid-search."""
    out = fiber_report(hits, paths)
    if out.get("rough") and wave_block and wave_block.get("coupling") is not None:
        # The field's coupled power (of the port's power where paths interfere: wave_report), else its coupling of
        # what arrives.
        coupled = wave_block.get("coupled_power")
        if coupled is None:
            coupled = _power(float(wave_block["coupling"]) * wave.paraxial.arrived(hits))
        out.update(model="field", paraxial_coupling=out["coupling"], coupling=wave_block["coupling"],
                   coupled_power=coupled)
    return out


def field_limit(groups: list[wave.Beamlets]) -> str | None:
    """The reason a field cannot be measured or drawn within the report budget."""
    count = sum(len(b.q) for b in groups)
    if count > MAX_BEAMLETS:
        return (f"{count} beamlets are more than the {MAX_BEAMLETS} the field is summed for. "
                "Trace the wave sources with fewer rays")
    try:
        for b in groups:
            wave.check_path_budget(b)
    except wave.PathBudgetError as exc:
        return str(exc).rstrip(".")
    return None


def _moment_report(hits: dict, group: wave.Beamlets) -> dict:
    try:
        beam = measured_beam(hits, group)
    except wave.FieldError as e:
        return {"field_error": str(e)}
    out: dict = {}
    for key in ("beam_diameter_mm", "waist_diameter_mm", "waist_shift_mm", "rayleigh_range_mm"):
        out[key] = [_r(v, 7) for v in beam[key]]
    out["m2"] = [_r(v, 4) for v in beam["m2"]]
    if round(beam["axes_deg"], 2):  # a beam turned from the detector's x and y: along its own axes
        out["axes_deg"] = round(beam["axes_deg"], 2)
    return out


def wave_report(hits: dict[str, np.ndarray], fields: Fields | None = None, *, interactive: bool = False,
                quality: FieldReport | None = None) -> dict:
    """What the traced field says at a detector. For one Gaussian beam: its 4-sigma diameter here and its waist,
    Rayleigh range and M^2 (ISO 11146), along its principal axes (axes_deg from the detector's x, given where the
    beam is turned from the detector's x and y). With a fibre mode: the field's coupling (where the scene's coupling
    is paraxial, the one it is judged by is the fiber block's, fiber_report).
    fields: the trace's (fields(res)), to share the field with the other measures of that trace."""
    if _both_directions(hits):
        return {"beamlets": int((hits["beam_source"] >= 0).sum()),
                "skipped": "light crosses in both directions. Select direction: forward or backward on a monitor "
                           "to measure one field"}
    every = _groups(hits, fields)
    gs = [b for b in every if b.power > 1e-300]  # a source whose light arrives without power has no field to measure
    total =float(hits["power"][hits["beam_source"] != -1].sum())
    lost = float(hits["power"][hits["beam_source"] == -2].sum())
    out: dict = {"beamlets": sum(int(b.q.shape[0]) for b in every)}
    singular = int(hits["beam_singular"].sum()) if "beam_singular" in hits else 0
    if singular:
        out["degenerate_beamlets"] = singular
    kinked = int(hits["beam_kinked"].sum()) if "beam_kinked" in hits else 0
    if kinked:
        out["kinked_beamlets"] = kinked
    if lost and total > 0:
        out["power_without_beamlet"] = _r(lost / total)
    if not gs:
        return out
    reason = field_limit(every)
    if reason:
        out["skipped"] = reason
        return out
    error = max(wave.expansion_error(b) for b in gs)
    share, edge = _edge(hits, gs)
    if share > 0:
        out["edge_power_share"] = _r(share, 4)
        if "mode_radius_mm" in hits:
            out["edge_coupling_error"] = _r(edge, 4)
    if error > EXPANSION_LIMIT:
        out["beamlet_phase_error_rad"] = _r(error, 3)
    if error > EXPANSION_LIMIT or edge > EDGE_LIMIT:
        need = rays_needed(hits, gs)
        if need is not None:
            out["rays_needed"] = need
    # Grid integration for M² can dominate an entire edit. Let the viewer request it separately.
    if interactive and len(gs) == 1 and not gs[0].flat and out["beamlets"] > 1000:
        out["deferred_moments"] = True
    elif len(gs) == 1 and not gs[0].flat:
        if quality is None:
            out.update(_moment_report(hits, gs[0]))
        else:
            quality.moments(out, lambda: _moment_report(hits, gs[0]))
    elif len(gs) > 1:
        out["sources"] = len(gs)
    if "mode_radius_mm" in hits:
        # The field's own coupling, also where the scene's coupling is paraxial (the fiber block, fiber_report):
        # without the chief beams, which would make total_coupling the paraxial one.
        field_only = {k: v for k, v in hits.items() if not k.startswith("chief_")}
        try:
            eta = float(wave.total_coupling(field_only, every)[0])
            coupled = guided_power(field_only, every)[0]
        except wave.ProjectionError as exc:
            out["coupling_error"] = str(exc)
            out.pop("edge_coupling_error", None)
        else:
            out["coupling"] = _r(eta)
            out["coupled_power"] = _power(coupled)
    paths = max(wave.path_count(b) for b in gs)
    if paths > 1:  # light of one source along several paths: an interferometer's port
        out["paths"] = paths
        out["port_power"] = _power(wave.port_power(hits, every)[0])
        out["visibility"] = _r(float(wave.visibility(hits, every)[0]), 4)
        out.update(_coherence_report(gs))
    return out


# The loss of coherence across one path's own beam (1 - |gamma| of its rms optical path spread) above which the
# report says the linewidth's model, coherent within each path, does not hold there.
COHERENCE_SPREAD_LIMIT = 0.01


def _coherence_report(gs: list) -> dict:
    """For a port reached along several paths by a source with a linewidth (wave.Beamlets.coherence; that of the
    source that brings the most light): the optical path difference of its two brightest paths (`path_difference_mm`)
    and their degree of coherence (`degree_of_coherence`), which weighs their interference in port_power and
    visibility; and where one path's own optical path spreads across its beam by enough to lose COHERENCE_SPREAD_LIMIT
    of coherence within it, that spread (`path_opl_spread_mm`, rms). Empty for a coherent source."""
    b = max(gs, key=lambda g: g.power)
    if b.coherence is None or len(wave.paths(b)) < 2:
        return {}
    mean, spread = wave.path_delays(b)
    d = float(mean[0] - mean[1])
    out = {"path_difference_mm": _r(abs(d), 6),
           "degree_of_coherence": _r(float(wave.degree_of_coherence(d, b.coherence)), 4)}
    worst = float(spread.max())
    if 1 - float(wave.degree_of_coherence(worst, b.coherence)) > COHERENCE_SPREAD_LIMIT:
        out["path_opl_spread_mm"] = _r(worst, 6)
    return out


def fiber_diagnostics(detector: str, fiber: dict, *, source: str | None = None, start: dict | None = None) -> list[str]:
    """Quality of the paraxial estimate in a report or at the two ends of an optimization."""
    who = f" for source '{source}'" if source else ""
    label = f"Paraxial fibre coupling at '{detector}'{who}"
    diagnostics = []
    for key in ("rough", "insufficient_fit_rays", "rank_deficient_fit", "clipped_mismatch"):
        initial = start is not None and key in start
        final = key in fiber
        if not (initial or final):
            continue
        stage = ""
        if start is not None:
            stage = " at the initial settings" if initial else " at the final settings"
            if initial and final:
                stage = " at both the initial and final settings"
        if key == "rough":
            fallback = ("This report shows the field coupling and keeps the estimate in 'paraxial_coupling'."
                        if fiber.get("model") == "field" else
                        "A full trace reports the field coupling instead when available.")
            diagnostics.append(f"{label} is rough{stage}. Aberration exceeds {wave.paraxial.ROUGH_WAVES:g} wave RMS. "
                               f"{fallback} The optimizer keeps the paraxial objective. "
                               "To optimize the field coupling, set coupling: {model: field}.")
        elif key == "insufficient_fit_rays":
            fewest = min(d[key] for d in (start, fiber) if d is not None and key in d)
            diagnostics.append(f"{label} skips the aberration correction on an undersampled path{stage}. "
                               f"The fit needs {wave.paraxial.MIN_FIT_RAYS} illuminated rays per path and one path "
                               f"has only {fewest}. Increase the ray count and check convergence.")
        elif key == "rank_deficient_fit":
            diagnostics.append(f"{label} skips the aberration correction on a path{stage}. The illuminated pupil "
                               "does not constrain a quadratic fit. Increase the ray count and check convergence.")
        else:
            diagnostics.append(f"{label} may be inaccurate{stage}. Clipping and mode mismatch occur on the same path, "
                               "so the cut can change the mode overlap. Check with coupling: {model: field} and "
                               "increase the ray count until the coupling stabilizes.")
    return diagnostics


def field_diagnostics(hits: dict[str, np.ndarray], res: TraceResult, detector: str, entry: dict) -> list[str]:
    """Warnings for the reported detector or selected beam, using its existing wave and fibre measurements."""
    diagnostics = fiber_diagnostics(detector, entry.get("fiber", {}))
    wave_out = entry.get("wave", {})
    if not wave_out:
        return diagnostics
    # Source indices in a selected packet still refer to the original launch order.
    sources = sorted(res.chief_ray_ids, key=res.chief_ray_ids.__getitem__)
    if "beamlet_phase_error_rad" in wave_out or wave_out.get("edge_coupling_error", 0) > EDGE_LIMIT:
        names = sorted(sources[i] for i in np.unique(hits["beam_source"]).tolist() if i >= 0)
    if "skipped" in wave_out:
        diagnostics.append(f"Field skipped at '{detector}' ({hits['power'].size} crossings). {wave_out['skipped']}.")
    if "coupling_error" in wave_out:
        diagnostics.append(f"Field coupling unavailable at '{detector}'. {wave_out['coupling_error']}")
    if "beamlet_phase_error_rad" in wave_out:
        if "rays_needed" in wave_out:
            diagnostics.append(
                f"The field at '{detector}' is blurred: its beamlets are too wide for how unevenly the optics bend "
                f"the light, a {wave_out['beamlet_phase_error_rad']:g} rad phase error. Give "
                f"{', '.join(repr(n) for n in names)} about 'rays: {wave_out['rays_needed']}', or put the detector "
                f"where the beam is less divergent.")
        else:
            # More rays would not help: the beamlets are as wide as the divergence of the beam here allows.
            diagnostics.append(
                f"The field at '{detector}' is blurred: its beamlets are too wide there for a beam this divergent, a "
                f"{wave_out['beamlet_phase_error_rad']:g} rad phase error, and more rays would not resolve it. "
                f"Make the beam less divergent where it meets '{detector}' (for light focused onto it: put the "
                f"focus on it, or focus more slowly), or move '{detector}' if the design may.")
    edge = wave_out.get("edge_coupling_error", 0)
    if edge > EDGE_LIMIT:
        what = (f"The field at '{detector}' is blurred where the beam was cut on its way (an aperture or an edge "
                f"that stops part of it): its beamlets are wide there, and "
                f"{100 * wave_out['edge_power_share']:.0f}% of the light that passed the cut is missing from their "
                f"field. The estimated field coupling error is {edge:.2g} for a matched beam. A mode mismatch "
                "can make it larger.")
        if "rays_needed" in wave_out and "beamlet_phase_error_rad" not in wave_out:
            diagnostics.append(f"{what} Give {', '.join(repr(n) for n in names)} about "
                               f"'rays: {wave_out['rays_needed']}', or let less of the beam be cut.")
        elif "rays_needed" not in wave_out:
            diagnostics.append(f"{what} More rays would not narrow these beamlets. Let less of the beam be cut.")
        else:
            diagnostics.append(what)
    if "path_opl_spread_mm" in wave_out:
        lengths = hits["beam_coherence_mm"]
        lined = (hits["beam_source"] >= 0) & np.isfinite(lengths)
        length = float(lengths[lined].min())
        names = [sources[i] for i in np.unique(hits["beam_source"][lined]).tolist()]
        diagnostics.append(
            f"The optical path of one beam at '{detector}' spreads by {wave_out['path_opl_spread_mm']:.3g} mm rms "
            f"across it, against a coherence length of {length:.3g} mm "
            f"({', '.join(repr(n) for n in names)}): port_power and visibility take each path as coherent "
            "within itself, which this spread breaks: the fringe they show is deeper than the light's. Narrow the "
            "linewidth, or put the detector square to the beam where the paths meet.")
    lost = wave_out.get("power_without_beamlet")
    if lost and wave_out.get("kinked_beamlets"):  # the message below is about the rest
        kink = hits["power"][hits["beam_kinked"]].sum() / hits["power"][hits["beam_source"] != -1].sum()
        lost -= float(kink)
        diagnostics.append(f"{wave_out['kinked_beamlets']} rays at '{detector}' ({100 * kink:.2g}% of its traced "
                           "light) have no beamlet: they pass a kink of the optics (an axicon's apex), where the "
                           "ray map has no derivative, so the field leaves them out. More rays shrink their share.")
    if lost and lost > 0.01 and not res.wave_neighbour_limited:
        diagnostics.append(f"{100 * lost:.1f}% of the traced light at '{detector}' has no beamlet: the rays next to "
                           "those rays took another path (cut at an aperture edge), so the field leaves them out.")
    if wave_out.get("degenerate_beamlets"):
        diagnostics.append(f"{wave_out['degenerate_beamlets']} rays at '{detector}' have no beamlet: their transfer "
                           "matrix is degenerate (they pass a caustic with their neighbouring rays), so the field "
                           "leaves them out. Moving the detector off the caustic avoids it.")
    return diagnostics


def _ray_sources(scene: Scene, res: TraceResult) -> np.ndarray:
    """For every ray id, the id of its source's first ray (sources launch contiguous blocks of ids)."""
    out = np.empty(res.rays_launched, dtype=np.int64)
    for src in scene.sources:
        first = res.chief_ray_ids[src.name]
        out[first:first + src.rays] = first
    return out


# Sample generated beams, but keep every explicitly specified launch. Bound segment storage
# for long lists by tracing them in batches.
REACH_RAYS = 19
REACH_BATCH = 8192


def reached_by_trace(scene: Scene, res: TraceResult) -> dict[str, set[str]]:
    """The sources with positive power on each element, from a trace with full segments."""
    out: dict[str, set[str]] = {}
    surfaces = scene.traced_surfaces
    hit = (res.seg_surface >= 0) & (res.seg_surface < len(surfaces)) & (res.seg_power > 0)
    if not hit.any():
        return out
    names = {first: name for name, first in res.chief_ray_ids.items()}
    sources = _ray_sources(scene, res)[res.seg_ray[hit]]
    for key in np.unique(sources * len(surfaces) + res.seg_surface[hit]).tolist():
        source, surface = divmod(key, len(surfaces))
        out.setdefault(surfaces[surface].element, set()).add(names[source])
    return out


def light_reaches(scene: Scene) -> dict[str, set[str]]:
    """Trace without hardware to check the band of each part a source is aimed at. The first
    REACH_RAYS sample a generated beam. Explicit launch lists have no assumed order or symmetry."""
    from ..engine.trace import trace

    out: dict[str, set[str]] = {}

    def collect(sources):
        probe = replace(scene, sources=sources).without_couplings()
        res = trace(probe, wave=False, block=False, record_segments=True, ghost_order=0)
        for element, names in reached_by_trace(probe, res).items():
            out.setdefault(element, set()).update(names)

    # Keep scene-wide polarization when the source that enabled it is outside this batch.
    polarized = scene.polarized
    sampled = []
    for src in scene.sources:
        if src.given is None:
            sampled.append(replace(src, rays=min(src.rays, REACH_RAYS), polarization_given=polarized))
        else:
            for start in range(0, src.rays, REACH_BATCH):
                rows = src.given[start:start + REACH_BATCH]
                end = start + len(rows)
                aim = (replace(src.aim, coordinates=np.asarray(src.aim.coordinates)[start:end])
                       if src.aim is not None else None)
                bundle_rows = src.bundle_rows[start:end] if src.bundle_rows is not None else None
                collect([replace(src, given=rows, rays=len(rows), polarization_given=polarized,
                                 aim=aim, bundle_rows=bundle_rows)])
    if sampled:
        collect(sampled)
    return out


def parts_to_check(scene: Scene) -> list:
    from ..parts import catalog

    # No diagnostic trace is needed when every source is in band.
    return [el for el in scene.elements if el.part and (band := catalog.wavelength_range_nm(el.part)) is not None
            and any(not band[0] <= src.wavelength_nm <= band[1] for src in scene.sources)]


def wavelength_mismatches(scene: Scene, reached: dict[str, set[str]] | None = None) -> list[dict]:
    """Catalog optics used outside the band their coating (or glass) is specified for: one entry per element and
    source wavelength outside the part's optical.wavelength_range_nm, for the sources whose light meets the element
    (light_reaches, else `reached`): a mirror that turns one laser is not judged against another laser's colour.
    Parts without a range are not judged."""
    from ..parts import catalog

    judged = parts_to_check(scene)
    if not judged:
        return []
    if reached is None:
        reached = light_reaches(scene)
    out = []
    for el in judged:
        assert el.part is not None
        band = catalog.wavelength_range_nm(el.part)
        assert band is not None
        meets = reached.get(el.name, set())
        for src in scene.sources:
            if src.name in meets and not band[0] <= src.wavelength_nm <= band[1]:
                coating = (catalog.load_part(el.part).get("optical") or {}).get("coating")
                out.append({"element": el.name, "part": el.part, "source": src.name,
                            "wavelength_nm": src.wavelength_nm, "range_nm": [band[0], band[1]],
                            "message": f"'{el.name}' ({el.part}{f', {coating}' if coating else ''}) is specified for "
                                       f"{band[0]:g}-{band[1]:g} nm, but the light of source '{src.name}' at "
                                       f"{src.wavelength_nm:g} nm meets it. Use a part whose coating covers it."})
    return out


# A graded filter's profile against the beamlets that carry a source's field through it (graded_filter_beamlets):
# the narrowest beamlet the rays allow, over the length the profile changes over (its scale_mm), above which the field
# after it is reported as approximate. At this ratio a Gaussian beam's size after a gaussian profile reads about 1%
# high (tests/physics/test_apodizers.py).
PROFILE_BEAMLET_LIMIT = 0.15


def graded_filter_beamlets(scene: Scene, res: TraceResult, k: int) -> list[dict]:
    """For a graded filter (traced surface k with a transmission profile) and each source whose field is traced
    through it: the beam's 1/e^2 radius there (from its rays' power, second moment about their centroid), the
    narrowest beamlet its rays allow there (wave.OVERLAP times their launch spacing, scaled with the beam), the
    profile's scale (TransmissionProfile.scale_mm) and the rays for that ratio to reach PROFILE_BEAMLET_LIMIT.
    Each beamlet takes the transmission at its own ray, so a profile that changes across one is blurred by it.
    Empty where no segments were recorded."""
    s = scene.traced_surfaces[k]
    if s.profile is None or not len(res.seg_surface) or not len(res.seg_power):
        return []
    on = (res.seg_surface == k) & (res.seg_ray < res.rays_launched)
    if not on.any():
        return []
    frame = np.array(s.frame, dtype=float)
    local = (res.seg_end[on] - np.array(s.origin, dtype=float)) @ frame.T
    power = res.seg_power[on]
    source = _ray_sources(scene, res)[res.seg_ray[on]]
    scale = s.profile.scale_mm
    out = []
    for src in scene.sources:
        m = (source == res.chief_ray_ids[src.name]) & (power > 0)
        if not src.wave or not m.any():
            continue
        p, xy = power[m], local[m, :2]
        c = (p[:, None] * xy).sum(0) / p.sum()
        radius = math.sqrt(2 * float((p * ((xy - c) ** 2).sum(-1)).sum() / p.sum()))
        share = wave.OVERLAP * math.sqrt(math.pi / src.rays) * (wave.TRUNCATION if src.type == "gaussian" else 1.0)
        beamlet = share * radius
        ratio = beamlet / scale
        out.append({"source": src.name, "beam_radius_mm": radius, "beamlet_radius_mm": beamlet, "scale_mm": scale,
                    "ratio": ratio,
                    "rays_needed": math.ceil(src.rays * (ratio / PROFILE_BEAMLET_LIMIT) ** 2)})
    return out


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=-1)


def cad_available() -> bool:
    """Check for the optional solid modeller without loading OpenCascade."""
    return find_spec("build123d") is not None


def collision_check(scene: Scene, mech: dict, diagnostics: list[str], diagnostic_targets: dict[int, dict] | None,
                    *, use_vendor: bool = False, collisions: str = "cad", prim: dict | None = None) -> dict:
    """Append collision diagnostics to a report, independently of the optical trace."""
    hardware_start = len(diagnostics)
    if collisions != "cad":
        prim = mechanics.primitive_collisions(scene, mech) if prim is None else prim
        clash = {"collisions": prim["collisions"], "bodies": {"mode": "primitives", "checked": prim["bodies"]}}
    else:
        try:
            # The broad phase can clear every pair without importing the kernel. Select the
            # backend before that shortcut so the report stays consistent when an optic moves.
            if not cad_available():
                raise ModuleNotFoundError("CAD solids require optomech[cad]", name="build123d")
            clash = cad.scene_collisions(scene, use_vendor, strict=True, built=mech)
            clash["bodies"]["mode"] = "vendor" if use_vendor else "cad"
        except ModuleNotFoundError as e:  # the CAD kernel is the optional [cad] extra
            if e.name not in CAD_MODULES or use_vendor:
                raise
            prim = mechanics.primitive_collisions(scene, mech)
            advice = ("Open this design in the CAD edition to check solids." if getattr(sys, "frozen", False)
                      else "Install optomech[cad] to check solids.")
            clash = {"collisions": prim["collisions"],
                     "bodies": {"mode": "primitives", "checked": prim["bodies"],
                                "note": "Collision checks used approximate boxes and cylinders because CAD is unavailable. "
                                        "Clearances can differ with solid models. " + advice}}
            diagnostics.append(clash["bodies"]["note"])
    # a stack out of reach is one cause, said in its reach note: its own parts' overlaps stay in "collisions" only
    if diagnostic_targets is not None:
        for index in range(hardware_start, len(diagnostics)):
            diagnostic_targets[index] = {"hardware": True}
    for collision in clash["collisions"]:
        if mechanics.follows_from_reach(collision, mech):
            continue
        if diagnostic_targets is not None:
            diagnostic_targets[len(diagnostics)] = dict(hardware=True, summary="Hardware collision",
                                                         bodies=[collision["a"], collision["b"]])
        diagnostics.append(collision["message"])
    return clash


def _power_balance(scene: Scene, res: TraceResult, diagnostics: list[str]) -> dict:
    """Ray bookkeeping across all orders. A negative interaction loss means a branch gained power."""
    from ..engine.trace_power import LOSS, PRUNED, TERMINAL

    events = res.power_events
    balance = {}
    for i, src in enumerate(scene.sources):
        own = events["source_slot"] == i
        power, mode = events["power"][own], events["mode"][own]
        terminal, loss, pruned = (float(power[mode == k].sum()) for k in (TERMINAL, LOSS, PRUNED))
        gain = abs(float(power[(mode == LOSS) & (power < 0)].sum()))
        residual = src.power - (terminal + loss + pruned)
        valid = abs(residual) <= 1e-9 * src.power and gain <= 1e-9 * src.power
        balance[src.name] = dict(launched=src.power, terminal=terminal, net_loss=loss, pruned=pruned,
                                 gain=gain, residual=residual, balanced=valid)
        if not valid:
            diagnostics.append(f"Ray power imbalance for '{src.name}': residual {residual:g}, "
                               f"gain {gain:g} on {src.power:g} launched.")
    return balance


def summarize(scene: Scene, res: TraceResult, use_vendor: bool = False, collisions: str = "cad",
              built: dict | None = None, prim: dict | None = None, *, reached: dict[str, set[str]] | None = None,
              diagnostic_targets: dict[int, dict] | None = None, interactive: bool = False,
              defer_collisions: bool = False, field_quality: str = "full", on_preview: Preview | None = None) -> dict:
    """The report of a trace. Collisions are checked against the models built from the catalog records, which
    are subject to the installed collision backend. use_vendor checks against vendor STEP bodies, and then needs
    every hardware body in the cache (CatalogError otherwise): it never mixes the two silently.

    collisions="primitives" checks them as upright boxes and cylinders instead (mechanics.primitive_collisions),
    without the CAD kernel: what a search that judges many designs runs. "cad" (the default) compares solids, and falls back to
    the primitives where the CAD kernel (the optional [cad] extra) is not installed; collision_bodies says so.
    "skipped" leaves collisions null while retaining the assembly and ray blocking diagnostics.

    built (mechanics.build of this scene) and prim (with collisions="primitives": mechanics.primitive_collisions of
    this scene and `built`, without keep-outs): where the caller has them already (from its own hardware
    checks), taken as they are instead of computed again. Neither is changed.
    With reached, use those source arrivals for wavelength warnings without launching another trace.
    A viewer can supply diagnostic_targets to collect links by diagnostic index without parsing text.
    Fast reports defer beam fits. Progressive calls on_preview with that report before finishing the fits."""
    quality = FieldReport(field_quality, on_preview)
    if defer_collisions and (not interactive or use_vendor or collisions != "cad"):
        raise ValueError("Only interactive model checks may be deferred")
    if collisions not in ("cad", "primitives", "skipped"):
        raise ValueError(f"collisions must be 'cad', 'primitives' or 'skipped', not {collisions!r}")
    if collisions != "cad" and use_vendor:
        raise ValueError("vendor bodies are solids: use_vendor needs collisions='cad'")
    surfaces = scene.traced_surfaces
    launched = res.rays_launched
    diagnostics: list[str] = list(res.notes)

    chief_mask = np.isin(res.seg_ray, list(res.chief_ray_ids.values()))
    chief_a, chief_b = res.seg_start[chief_mask], res.seg_end[chief_mask]

    total_power = sum(src.power for src in scene.sources)
    surface_indices: dict[str, list[int]] = {}
    edge_indices: dict[str, list[int]] = {}
    for i, surface in enumerate(surfaces):
        indices = edge_indices if surface.kind == "edge" else surface_indices
        indices.setdefault(surface.element, []).append(i)

    def share(power: float) -> str:
        """A power as a share of what the sources emit: rays of a Gaussian beam carry unequal power."""
        return f"{100 * power / total_power:.1f}% of the launched power"

    elements: dict[str, dict[str, Any]] = {}
    for el in scene.elements:
        idx = surface_indices.get(el.name, [])
        edges = edge_indices.get(el.name, [])
        edge = sum(res.surface_hits[i] for i in edges)
        rays_hit = max((res.surface_hits[i] for i in idx), default=0)
        clipped = max((res.surface_clipped[i] for i in idx), default=0)
        wrong = sum(res.surface_wrong_medium[i] for i in idx)
        stopped = max((res.surface_stopped[i] for i in idx), default=0)
        entry = elements[el.name] = {"type": el.type, "part": el.part, "rays_hit": rays_hit, "rays_clipped": clipped}
        if rays_hit and el.part == "BSN11" and len(el.surfaces) == 1:
            # Reference geometry from the catalog note, independent of the actual beam angle.
            diagnostics.append(
                f"'{el.name}' (BSN11) uses an ideal splitting plane. Its 5 mm fused silica substrate "
                "would shift the transmitted beam about 1.6 mm at 45 degrees and 780 nm. "
                "Set trace_substrate: true and give wedge_azimuth_deg for the thick edge of its 30 arcmin wedge.")
        if stopped:
            entry["rays_stopped_by_housing"] = stopped
            housing_share = share(max(res.stopped_power[i] for i in idx))
            if diagnostic_targets is not None:
                diagnostic_targets[len(diagnostics)] = dict(element=el.name, summary=f"Housing stops {housing_share}")
            diagnostics.append(f"{stopped} rays ({housing_share}) land on the housing of "
                               f"'{el.name}' outside its {2 * el.surfaces[0].aperture_radius:g} mm "
                               f"{'clear aperture (its bezel)' if el.clear_aperture else 'aperture'} and are stopped.")
        behind = sum(res.surface_from_behind[i] for i in idx) if res.surface_from_behind else 0
        if behind:
            entry["rays_from_behind"] = behind
            diagnostics.append(f"{behind} rays ({share(sum(res.from_behind_power[i] for i in idx))}) reach detector '{el.name}' "
                               "from behind, against its axis; its body takes them and they are not counted. "
                               "Turn the detector round (yaw_deg + 180) if that light is the signal.")
        if edge:
            entry["rays_stopped_by_edge"] = edge
            edge_power = sum(res.hit_power[i] for i in edges)
            diagnostics.append(f"{edge} rays ({share(edge_power)}) reach the ground edge of '{el.name}' "
                               f"({el.diameter:g} mm) and are stopped there.")
        # Light through an annulus' hole (an open iris) meets nothing there: counted apart, and not a miss.
        holed = [i for i in idx if (ap := surfaces[i].aperture) is not None and ap.shape == "annulus"]
        through = max((res.surface_through[i] for i in holed), default=0) if res.surface_through else 0
        if holed and res.surface_through:
            entry["rays_through_opening"] = through
            entry["power_through_opening"] = _r(max(res.through_power[i] for i in holed), 6)
        if rays_hit == 0 and through == 0:
            if diagnostic_targets is not None:
                diagnostic_targets[len(diagnostics)] = dict(element=el.name, summary="No rays reach this element")
            msg = f"'{el.name}' is not hit by any ray."
            if chief_a.shape[0]:
                dist = _point_segment_distance(np.array(el.position, dtype=np.float64), chief_a, chief_b).min()
                msg += f" The nearest chief ray passes {float(dist):.2f} mm from its centre."
            diagnostics.append(msg)
        if clipped:
            opening = el.aperture.describe()
            if el.aperture.shape == "rectangle" and el.type in ("detector", "beamsplitter"):
                opening = opening.replace("rectangle", "sensor" if el.type == "detector" else "splitting plane")
            if el.type == "prism":
                opening = "faces"
            diagnostics.append(f"{clipped} rays ({share(max(res.clipped_power[i] for i in idx))}) pass outside the "
                               f"{opening} of '{el.name}' and are not blocked.")
        if wrong:
            diagnostics.append(
                f"{wrong} rays met a surface of '{el.name}' from the wrong medium, "
                "most likely after entering or leaving the lens past its edge."
            )
        gone = [q for q in res.evanescent if q["surface"] in idx]
        if gone:  # diffraction orders of a grating or phase plate that do not propagate
            entry["evanescent_orders"] = [
                {"order": int(q["order"]), "wavelength_nm": q["wavelength_nm"], "rays": q["rays"],
                 "power": _r(q["power"], 6)} for q in gone]
            for q in gone:
                diagnostics.append(
                    f"{q['rays']} rays ({share(q['power'])} in that order) meet '{el.name}' at "
                    f"{q['wavelength_nm']:g} nm where its order {int(q['order'])} does not propagate (the grating "
                    "equation gives a sine above 1: an evanescent order), and that light is lost. Use a lower order, "
                    "a longer period (fewer lines per mm), or turn it so the light meets it less steeply.")
        for k in (i for i in idx if surfaces[i].profile is not None):  # a graded filter: its profile vs the beamlets
            for q in graded_filter_beamlets(scene, res, k):
                if q["ratio"] > PROFILE_BEAMLET_LIMIT:
                    diagnostics.append(
                        f"The field after '{el.name}' is approximate: its transmission profile "
                        f"({surfaces[k].profile.describe()}) changes over {q['scale_mm']:.3g} mm, and the beamlets of "
                        f"'{q['source']}' there are at least {q['beamlet_radius_mm']:.3g} mm in radius (its beam "
                        f"{q['beam_radius_mm']:.3g} mm). Each beamlet takes the transmission at its own ray, so beam "
                        f"sizes and couplings after it are blurred (about {50 * q['ratio'] ** 2:.2g}% on a beam's "
                        f"size); the power is exact. Give '{q['source']}' about 'rays: {q['rays_needed']}'.")
        for q in res.polarizer_light:  # forward light (meeting it for the first time) that a polarizer all but stops
            if q["surface"] not in idx or q["met"] < POLARIZER_MIN_MET * total_power:
                continue
            passes = q["passed"] / q["met"]
            entry["forward_transmission"] = _r(passes, 6)
            if passes < POLARIZER_CROSSED:
                s = surfaces[q["surface"]]
                diagnostics.append(
                    f"Polarizer '{el.name}' passes {100 * passes:.3g}% of the light that first meets it "
                    f"({share(q['met'])}): that light is polarized across its transmission axis "
                    f"({s.pol_axis_deg:g} deg). Turn transmission_axis_deg toward the light's polarization (a "
                    "monitor before it gives pol_angle_deg), or turn the light with a waveplate before it.")

    detectors: dict[str, dict[str, Any]] = {}
    for el in scene.elements:
        if el.type not in ("detector", "monitor"):
            continue
        hits = res.detector_hits.get(el.name)
        by_source = {}
        fiber_paths = None
        if hits is not None and len(scene.sources) > 1:
            # Chief paths belong to one source. Fit each once for both the source and the combined report.
            if "chief_Q" in hits and lit(hits):
                fiber_paths = wave.paraxial.path_couplings(hits)
            ray_source = _ray_sources(scene, res)[hits["ray"]]
            for index, src in enumerate(scene.sources):
                m = ray_source == res.chief_ray_ids[src.name]
                if bool(m.any()):
                    own = None if fiber_paths is None else [p for p in fiber_paths if p["source"] == index]
                    by_source[src.name] = detector_report({k: v[m] for k, v in hits.items()}, fields(res),
                                                          fiber_paths=own, interactive=interactive, quality=quality)
        mixed = sum(not src.get("dark", False) for src in by_source.values()) > 1
        entry = detectors[el.name] = (detector_report(hits, fields(res), mixed_sources=mixed,
                                                      fiber_paths=fiber_paths, interactive=interactive, quality=quality)
                                      if hits is not None else {"rays": 0, "power": 0.0})
        if by_source:
            entry["by_source"] = by_source
            if mixed:
                entry["wavefront_rms_waves"] = entry["wavefront_reference"] = None
                if any("wavefront_by_path" in source for source in by_source.values()):
                    entry["power_basis"] = "ray_counted"
                    entry.setdefault("power_note", "Power counts rays without interference. See by_source for each "
                                                   "source's wavefronts.")
        if hits is not None:
            diagnostics.extend(field_diagnostics(hits, res, el.name, entry))
        if res.ghost_order:
            alerts: list[dict] = []
            entry["ghosts"] = ghost_report(hits, res.ghost_hits.get(el.name), res.ghost_order, surfaces,
                                           alerts=alerts if el.type == "detector" else None)
            for q in alerts:
                via = " then ".join(f"'{n}'" for n in q["reflections"])
                diagnostics.append(
                    f"A ghost reaches '{el.name}' (reflected at {via}): {q['share_of_signal']:.2g} of the "
                    f"signal's power in {q['rms_radius_mm']:g} mm RMS, {q['irradiance_vs_signal']:.2g} of the "
                    "signal's irradiance. An AR-coated lens for the wavelength (-A, -B, -C), a few degrees of "
                    "tilt on one of those surfaces, or a different spacing moves or weakens it.")
        if el.pixel_um and hits is not None:
            px = el.pixel_um / 1000
            entry["pixel_um"] = el.pixel_um
            for d in [entry, *entry.get("by_source", {}).values()]:
                if d.get("centroid_mm") is None:  # dark: rays arrive without power, nothing to place in pixels
                    continue
                d["centroid_px"] = [_r(v / px, 2) for v in d["centroid_mm"]]
                d["rms_radius_px"] = _r(d["rms_radius_mm"] / px, 2)

    chief_rays = {}
    for src_name, rid in res.chief_ray_ids.items():
        m = res.seg_ray == rid
        order = np.argsort(res.seg_bounce[m], kind="stable")
        events = []
        for a, b, s, bounce, body in zip(res.seg_start[m][order], res.seg_end[m][order], res.seg_surface[m][order],
                                         res.seg_bounce[m][order], res.seg_blocker[m][order]):
            events.append({
                "bounce": int(bounce),
                "from_mm": [_r(v, 4) for v in a],
                "to_mm": [_r(v, 4) for v in b],
                "hits": surfaces[int(s)].name if int(s) >= 0 else None,
                "stopped_by": res.blockers[int(body)]["what"] if int(body) >= 0 else None,
                "length_mm": _r(np.linalg.norm(b - a), 4) if int(s) != -1 else None,
            })
        chief_rays[src_name] = events

    mech = mechanics.build(scene) if built is None else built
    hardware_start = len(diagnostics)
    diagnostics += mech["diagnostics"]
    if diagnostic_targets is not None:
        for index in range(hardware_start, len(diagnostics)):
            diagnostic_targets[index] = {"hardware": True}
    if defer_collisions or collisions == "skipped":
        clash = {"collisions": None, "bodies": {"mode": "pending" if defer_collisions else "skipped"}}
    else:
        clash = collision_check(scene, mech, diagnostics, diagnostic_targets, use_vendor=use_vendor,
                                collisions=collisions, prim=prim)
    chief_segments = [
        (a.tolist(), b.tolist(), surfaces[int(s)].element if int(s) >= 0 else None)
        for a, b, s in zip(chief_a, chief_b, res.seg_surface[chief_mask])
    ]
    blocked = sorted((b for b in res.blockers if b["rays"]), key=lambda b: -b["power"])
    ports = [name for name, info in detectors.items() if "port_power" in info.get("wave", {})]
    for b in blocked:
        if b["power"] < 5e-4 * total_power and not b["chief_ray_of"]:
            continue  # the far edge of a Gaussian beam: its rays are many, their power is not
        if diagnostic_targets is not None:
            role = b["role"].replace("_", " ").capitalize()
            diagnostic_targets[len(diagnostics)] = dict(element=b["element"], role=b["role"], part=b["part"],
                                                         summary=f"{role} stops {share(b['power'])}",
                                                         rays=b["rays"], chief=bool(b["chief_ray_of"]))
        text = f"{b['rays']} rays ({share(b['power'])}) are stopped by {b['what']}."
        if ports:
            text += (f" This ray-counted share ignores interference. For fringe power at '{ports[0]}', "
                     "read wave.port_power. Measure the blocked beam with a forward-facing monitor "
                     "set to direction: forward before the obstruction.")
        at = [i for i, x in enumerate(res.blockers) if x is b][0]  # where its rays stop, if segments were kept
        stops = res.seg_end[res.seg_blocker == at] if len(res.seg_blocker) else np.zeros((0, 3))
        text += mechanics.blocked_advice(b, mech, float(np.median(stops[:, 2])) if len(stops) else None)
        if b["chief_ray_of"]:
            text += f" This includes the chief ray of {', '.join(repr(n) for n in dict.fromkeys(b['chief_ray_of']))}."
        diagnostics.append(text)
    if not res.blocking:  # without blocking in the trace, at least say where the chief ray would have been stopped
        diagnostics += mechanics.blocked_chief_rays(scene, mech["shapes"], chief_segments)

    band = wavelength_mismatches(scene, reached)
    diagnostics += [b["message"] for b in band]
    if res.total_internal_reflections:
        diagnostics.append(f"{res.total_internal_reflections} total internal reflections occurred.")
    if res.stopped_at_bounce_limit:
        diagnostics.append(f"{res.stopped_at_bounce_limit} rays were still bouncing at the bounce limit.")
    # The sources with a linewidth: their coherence length c / FWHM, which weighs how their paths interfere.
    linewidths = {src.name: {"linewidth_mhz": _r(src.linewidth_mhz, 6), "line_shape": src.line_shape,
                        "coherence_length_mm": _r(src.coherence_length_mm, 6)}
             for src in scene.sources if src.linewidth_mhz is not None}

    report = quality.finish({
        "scene": scene.name,
        "device": res.device,
        "dtype": res.dtype,
        "rays_launched": launched,
        **({"power_balance": _power_balance(scene, res, diagnostics)} if "source_slot" in res.power_events else {}),
        **({"ghost_order": res.ghost_order} if res.ghost_order else {}),
        # a scene that names no polarization, traced as unpolarized light where a source's paths meet at a detector
        **({"unpolarized_interference": res.unpolarized_interference} if res.unpolarized_interference else {}),
        **({"sources": linewidths} if linewidths else {}),
        "rays_escaped": res.escaped,
        "rays_blocked": sum(b["rays"] for b in blocked),
        "blocked": [{"element": b["element"], "role": b["role"], "part": b["part"],
                     **({"piece": b["piece"]} if "piece" in b else {}), "rays": b["rays"],
                     "power": _r(b["power"]), "power_basis": "ray_counted",
                     "chief_ray_of": b["chief_ray_of"]} for b in blocked],
        "detectors": detectors,
        "elements": elements,
        "chief_rays": chief_rays,
        "mechanics": {**{k: mech[k] for k in ("table", "assemblies", "unmounted", "cages") if k in mech},
                      "collision_bodies": clash["bodies"]},
        "collisions": clash["collisions"],
        "parts_list": mechanics.parts_list(scene),
        **({"obstacles": [o["name"] for o in scene.obstacles]} if scene.obstacles else {}),
        **({"wavelength_mismatches": [{k: v for k, v in b.items() if k != "message"} for b in band]} if band else {}),
        "diagnostics": diagnostics,
    })
    if scene.physical_field is not None and not interactive and field_quality != "fast":
        from .physical import physical_optics

        measured = physical_optics(scene, result=res, **scene.physical_field).report
        report["physical"] = measured
        diagnostics.extend(f"Physical field at '{measured['detector']}': {msg}" for msg in measured["diagnostics"])
    return report
