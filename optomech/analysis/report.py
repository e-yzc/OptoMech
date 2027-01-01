"""Turn a TraceResult into a JSON-friendly report with actionable diagnostics."""

from __future__ import annotations

import math
import sys
from importlib.util import find_spec

import numpy as np

from .. import mechanics, wave
from ..mechanics import cad
from ..scene import CAD_MODULES, Scene, SceneError
from ..scene import POLARIZATION_MEASURES as POLARIZATION_MEASURES
from ..wave.coupling import guided_power
from .detector_report import DARK_SHARE as DARK_SHARE
from .detector_report import POLARIZER_CROSSED as POLARIZER_CROSSED
from .detector_report import POLARIZER_MIN_MET as POLARIZER_MIN_MET
from .detector_report import _path_wavefronts, _power, _r, _ray_report
from .detector_report import field_stokes as field_stokes
from .detector_report import ghost_report as ghost_report
from .detector_report import polarization_block as polarization_block
from .detector_report import wavefront_paths as wavefront_paths
from .diagnostics import EDGE_LIMIT as EDGE_LIMIT
from .diagnostics import EDGE_RESIDUAL as EDGE_RESIDUAL
from .diagnostics import EXPANSION_LIMIT as EXPANSION_LIMIT
from .diagnostics import PROFILE_BEAMLET_LIMIT as PROFILE_BEAMLET_LIMIT
from .diagnostics import REACH_RAYS as REACH_RAYS
from .diagnostics import _edge
from .diagnostics import fiber_diagnostics as fiber_diagnostics
from .diagnostics import field_diagnostics as field_diagnostics
from .diagnostics import graded_filter_beamlets as graded_filter_beamlets
from .diagnostics import light_reaches as light_reaches
from .diagnostics import parts_to_check as parts_to_check
from .diagnostics import rays_needed as rays_needed
from .diagnostics import reached_by_trace as reached_by_trace
from .diagnostics import wavelength_mismatches as wavelength_mismatches
from .field_quality import FieldReport
from .measures import SPREADS as SPREADS
from .measures import TINY as TINY

# The beam measures and their sampling errors live in measures.py and uncertainty.py; every name is re-exported here.
from .measures import (
    Fields,
    _groups,
    lit,
    measured_beam,
)
from .measures import _check_lit as _check_lit
from .measures import _mean_direction as _mean_direction
from .measures import _same_beamlets as _same_beamlets
from .measures import beam_size as beam_size
from .measures import both_directions as _both_directions
from .measures import fields as fields
from .measures import measure as measure
from .measures import pol_measure as pol_measure
from .measures import ray_deviations as ray_deviations
from .measures import ray_stokes as ray_stokes
from .measures import spot_summary as spot_summary
from .measures import stokes as stokes
from .measures import total_power as total_power
from .measures import wavefront_waves as wavefront_waves
from .summary import summarize as summarize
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


# More beamlets than this at one detector and the field is not summed: it would take minutes on the CPU.
MAX_BEAMLETS = 40_000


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


REACH_BATCH = 8192


def cad_available() -> bool:
    """Check for the optional solid modeller without loading OpenCascade."""
    return find_spec("build123d") is not None


def collision_mode(checks: str, vendor: bool = False) -> str:
    """Resolve the requested checks before spending time tracing or optimizing."""
    if checks not in ("auto", "skipped", "primitives", "cad"):
        raise SceneError("Choose auto, skipped, primitives or cad for collisions")
    if vendor or checks == "cad":
        if not cad_available():
            raise SceneError("Solid checks require CAD. Use primitives for approximate checks.")
        return "cad"
    return "cad" if checks == "auto" else checks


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
