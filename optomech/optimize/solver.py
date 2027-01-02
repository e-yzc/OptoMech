"""Solve for placements: move what a scene's `optimize` block allows until its targets are met.

Damped least squares (Levenberg-Marquardt) on the float64 CPU trace, with a finite-difference Jacobian.
Trials reuse validated geometry when only element poses change. They include hardware and omit ray segments
unless prealignment needs them. Errors are measured in units of each target's tolerance.
A target of zero spread (spot radius, divergence, wavefront) enters ray by
ray, which is what makes the least-squares step exact at a focus; rays are matched between traces by their id.

The parts are fixed: only positions and angles change. By default the mechanics are checked on the result.
With avoid_collisions, pre-alignment and the solve reject trial placements that overlap in the primitive model.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .. import mechanics, wave
from ..analysis import report as analysis
from ..engine.trace import rays_traced, trace
from ..engine.trace import trace_many as trace_many
from ..scene import (
    WAVE_MEASURES,
    SceneError,
    check_rays,
    set_rays,
)
from ..scene import Scene as Scene
from ..scene.yaml_input import load_yaml
from . import path_derivatives as path_derivatives
from .least_squares import (
    _FLAT,
    _GAIN_FLOOR,
    _blind,
    _coupling_sources,
    _finite,
    _meets_more,
    _predicted_gain,
    _residuals,
    _search_bounds,
)
from .least_squares import _STEP as _STEP
from .least_squares import GAIN_STOP as GAIN_STOP
from .least_squares import _damped_step as _damped_step
from .least_squares import _jacobian as _jacobian
from .least_squares import _probes as _probes
from .prealign import COLD_COUPLING as COLD_COUPLING
from .prealign import _prealign
from .problem import _Problem

# What a target's residuals are lives in residuals.py; what is said about the solution and how it is written
# out, in report.py. Every name is re-exported here.
from .report import (
    _DIGITS,
    _replace_numbers,
)
from .report import _LEAST_GAP_MM as _LEAST_GAP_MM
from .report import _crossings as _crossings
from .report import _depth as _depth
from .report import (
    _finite_or_none as _finite_or_none,
)
from .report import _number as _number
from .report import _target_label as _target_label
from .residuals import _LEAST_COUPLING as _LEAST_COUPLING
from .residuals import _coupling_residual as _coupling_residual
from .residuals import _dark as _dark
from .residuals import _into_mode, _merit
from .residuals import _key as _key
from .residuals import _quadratic as _quadratic
from .residuals import _whole_visibility as _whole_visibility
from .residuals import measure as target_measure  # noqa: F401 - solver measure API
from .solution import _result


def _solve(problem: _Problem, max_iterations: int, x0: np.ndarray | None = None, slopes_at_end: bool = True,
           gain_stop: float | None = None, strategy: str = "active-set", initial_run=None):
    """The damped least-squares search. slopes_at_end: trace the Jacobian at the result where the search did not
    stop on one (for the sensitivity, the undetermined combinations and the blind check); without it J is None
    then. gain_stop: the relative-gain stop (GAIN_STOP, below) or None for its default."""
    from .._native import native

    gain_stop = GAIN_STOP if gain_stop is None else float(gain_stop)
    variables = problem.variables
    # the search works in units of each variable's range, within its limits narrowed by the detectors (_Problem)
    scale, lo, hi = _search_bounds(problem)
    x = np.zeros(len(variables), dtype=np.float64) if x0 is None else np.minimum(np.maximum(x0, lo), hi)
    run = problem.run(x.tolist()) if initial_run is None else initial_run
    for i, t in enumerate(problem.targets):
        h = problem.hits(run, t)
        if h is not None and _into_mode(t):
            problem.coupling_sources[i] = _coupling_sources(problem.scene, t, h)
    blocks = _residuals(problem, run)
    for t in problem.targets:
        h = problem.hits(run, t)
        if h is None:
            raise SceneError(f"optimize target {t.measure} at '{t.at}': no light{f' from {t.source!r}' if t.source else ''} "
                             "reaches it in the scene as written. If the beam passes close by, give the detector a larger "
                             "diameter while solving; otherwise trace the scene and act on its diagnostics first")
        if t.measure == "pol_angle_deg" and not math.isfinite(analysis.pol_measure(h, t.measure)):
            s1, s2, s3 = (float(v) for v in analysis.stokes(h))
            raise SceneError(f"optimize target pol_angle_deg at '{t.at}': the light there has no linear part "
                             f"(S1 {s1:.3g}, S2 {s2:.3g}, S3 {s3:.3g} over S0: "
                             f"{'circular' if abs(s3) > 0.5 else 'unpolarized'}), so it has no angle to solve from. "
                             "Start where the light is linear or elliptical, or target stokes_s1, stokes_s2 or "
                             "stokes_s3 instead")
    start_merit = _merit(blocks)
    if not math.isfinite(start_merit):
        raise SceneError("optimize: the targets give no finite number in the scene as written (a measure of a beam "
                         "that is not there); trace the scene and act on its diagnostics first")
    start = run
    problem.strategy = strategy
    progress = getattr(problem, "progress", None)
    if progress is not None and initial_run is None:
        progress.record(start_merit, problem.rays, "start")
    current_merit = start_merit
    bad_slopes = 0
    # Reserve the end Jacobian and verification trace, even for rejected trials.
    owed = len(variables) + 1
    J: np.ndarray | None = None
    trial, trial_run, trial_blocks = x, run, blocks
    rejected_before = problem.rejected
    free_hessian: np.ndarray
    free_gradient: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def linearize(merit):
        nonlocal J, bad_slopes, free_hessian, free_gradient, rejected_before, lower, upper
        assert blocks is not None  # its merit is finite (checked at the start, and of every step taken)
        r = np.concatenate(blocks)
        J, bad = _finite(_jacobian(problem, x.tolist(), run, blocks) * scale)
        bad_slopes += bad
        if bad and bad == J.size:
            return "numerical_error"
        if float(np.abs(J).max()) < _FLAT:  # nothing answers any variable: no step can be learnt, so try none
            return "no_slope"
        gradient, hessian = J.T @ r, J.T @ J
        # A variable at a limit that the slope pushes further out stays there for this step.
        free = ~(((x <= lo) & (gradient > 0)) | ((x >= hi) & (gradient < 0)))
        if strategy == "active-set":
            # Solve the rectangular model directly for the stationarity test.
            # The bounded step may release any of these coordinates.
            model_step = np.linalg.lstsq(J[:, free], -r, rcond=None)[0]
            gained = max(0.0, -0.5 * float(gradient[free] @ model_step))
        else:
            gained, model_step = _predicted_gain(gradient[free], hessian[free][:, free])
        if gained < gain_stop * merit ** 2 and (
                gained < _GAIN_FLOOR * merit ** 2 or not _meets_more(problem, blocks, r + J[:, free] @ model_step)):
            # The linear model's best step would lower the merit by less than gain_stop of it, and would meet no target
            # not met yet (or gains less than _GAIN_FLOOR, digits of the merit, whatever it meets): a minimum to all
            # that matters. Where the residuals do not vanish there, Gauss-Newton only creeps on (linearly).
            return "converged"
        rejected_before = problem.rejected
        if strategy == "active-set":
            lower, upper = (lo - x) / scale, (hi - x) / scale
            free_hessian, free_gradient = hessian, gradient
            return np.ones(len(x), dtype=bool)
        free_hessian, free_gradient = hessian[free][:, free], gradient[free]
        return free

    def step(damping):
        if strategy == "projected":
            return _damped_step(free_hessian, free_gradient, damping).tolist(), -1.0
        return native.bench_step(free_hessian.ravel().tolist(), free_gradient.tolist(),
                                 lower.tolist(), upper.tolist(), damping)

    def evaluate(candidate):
        nonlocal trial, trial_run, trial_blocks, current_merit
        trial = candidate
        trial_run = problem.trial(candidate.tolist())
        trial_blocks = _residuals(problem, trial_run)
        value = _merit(trial_blocks)
        # placement_search accepts exactly the strict improvements.
        if progress is not None:
            progress.record(value, problem.rays, "accepted" if value < current_merit else "rejected")
            current_merit = min(current_merit, value)
        return value

    def accept():
        nonlocal x, run, blocks, J
        x, run, blocks = trial, trial_run, trial_blocks
        J = None

    history, status = native.placement_search(
        x, lo, hi, scale, start_merit, max_iterations, linearize, step,
        evaluate, lambda count: bool(problem.affords(count, owed)), accept, lambda: problem.rejected - rejected_before)
    if J is None and slopes_at_end:
        J, bad = _finite(_jacobian(problem, x.tolist(), run, blocks) * scale)
        bad_slopes += bad
    if status == "converged" and J is not None and _blind(problem, J, blocks):
        status = "no_slope"
    return x, start, history, status, J, scale, blocks, bad_slopes


def _staged_solve(problem: _Problem, maximum: int, x0, sensitivity: bool, gain_stop, strategy: str, stages):
    """Warm start on cheaper ray sets, keeping the original variable origins and bounds."""
    if strategy not in ("active-set", "projected"):
        raise SceneError("least squares requires strategy active-set or projected")
    if not stages:
        return _solve(problem, maximum, x0, sensitivity, gain_stop, strategy)
    sampled = [s.rays for s in problem.scene.sources if s.given is None]
    previous = 0
    remaining = maximum
    warm = x0
    for count in stages:
        if type(count) is not int or not sampled or not previous < count < min(sampled):
            raise SceneError("ray_stages must increase below the full ray count of every sampled source")
        previous = count
    # Keep the full-resolution start, a check on the warm start, final
    # derivatives and verification. Never compare merits across ray sets.
    per_trace = rays_traced(problem.scene, problem.wave, reserve_retrace=True)
    reserve = (len(problem.variables) + 3) * per_trace
    for count in stages:
        if remaining < 2:
            break
        coarse = _Problem(problem.data, installed=problem.installed)
        set_rays(coarse.scene, count)
        for src in coarse.scene.sources:
            if src.given is None:
                coarse.placed[src.name]["rays"] = count
        coarse._trial_base = None
        if problem.max_rays is not None:
            coarse.max_rays = problem.max_rays - problem.rays - reserve
            if not coarse.affords(len(problem.variables) + 3):
                continue
        limit = min(4, remaining - 1)
        try:
            trial = _solve(coarse, limit, warm, False, gain_stop, strategy)
        except SceneError:
            # A sparse pupil can miss the target entirely.
            break
        finally:
            problem.rays += coarse.rays
            problem.traces += coarse.traces
            problem.rejected += coarse.rejected
            problem.stages.append({"rays_per_source": count, "rays": coarse.rays,
                                   "accepted": coarse.progress.accepted, "rejected": coarse.progress.rejected})
        warm = trial[0]
        remaining -= min(limit, len(trial[2]))
    if warm is x0:
        return _solve(problem, remaining, x0, sensitivity, gain_stop, strategy)
    initial = np.zeros(len(problem.variables)) if x0 is None else x0
    start = problem.run(initial.tolist())
    for i, target in enumerate(problem.targets):
        hits = problem.hits(start, target)
        if hits is not None and _into_mode(target):
            problem.coupling_sources[i] = _coupling_sources(problem.scene, target, hits)
    original = _merit(_residuals(problem, start))
    problem.progress.record(original, problem.rays, "start")
    candidate = problem.trial(warm.tolist())
    score = _merit(_residuals(problem, candidate))
    problem.progress.record(score, problem.rays, "accepted" if score < original else "rejected")
    if score < original:
        solution = _solve(problem, remaining, warm, sensitivity, gain_stop, strategy, candidate)
        return (solution[0], start, [original, *solution[2]], *solution[3:])
    return _solve(problem, remaining, initial, sensitivity, gain_stop, strategy, start)


def optimize(text: str, max_iterations: int = 40, use_vendor: bool = False, png: str | None = None,
             gain_stop: float | None = None, allow_large: bool = False, *, settings: dict | None = None,
             collision_mode: str = "cad", rays: int | None = None, finalize: Callable[[str, set[str]], str] | None = None,
             installed: bool = False, strategy: str | None = None, starts: int = 1,
             ray_stages: tuple[int, ...] = (), search_report: bool = False) -> tuple[dict, str]:
    """Solve the `optimize` block of a scene given as YAML text. Returns the result and the solved scene text,
    which is the input with only the varied numbers changed. gain_stop: the relative-gain stop, GAIN_STOP if None.
    A scene whose rays would take too much memory to trace is refused before anything is traced unless allow_large
    (check_rays). Editor settings and ray overrides apply only to this run. The optional finalizer resolves
    automatic hardware on the rounded placement before its verification trace. collision_mode only controls
    the final report. The solver always honors avoid_collisions. Set search_report=True to require the
    full search history even for scalar scenes eligible for the compact native driver."""
    if installed and finalize is not None:
        raise SceneError("An installed solve cannot reselect mounting hardware in a finalizer")
    problem = _Problem(text if settings is None else {**load_yaml(text), "optimize": settings}, installed=installed)
    if rays is not None:
        set_rays(problem.scene, rays)
        # Collision checks may have prepared the original ray counts already.
        problem._trial_base = None
        for source in problem.scene.sources:
            if source.given is None:
                problem.placed[source.name]["rays"] = source.rays
    check_rays(problem.scene, allow_large)
    _replace_numbers(text, problem.values([0.0] * len(problem.variables)))  # can the result be written? before solving
    solved_text = ""

    def verify_scene(values) -> Scene:
        nonlocal solved_text
        solved_text = _replace_numbers(text, values)
        if finalize is not None:
            solved_text = finalize(solved_text, {name for name, _ in values})
        scene = problem.verified_scene(load_yaml(solved_text))
        if rays is not None:
            set_rays(scene, rays)
        return scene

    if problem.objective is not None:
        from .placement import solve_placement

        if ray_stages:
            raise SceneError("ray_stages requires least-squares targets")

        if png or gain_stop is not None:
            raise SceneError("optimization PNG and gain_stop require least-squares targets")
        if (not search_report and settings is None and rays is None and finalize is None and not use_vendor
                and strategy is None and type(starts) is int and starts == 1
                and collision_mode in ("primitives", "skipped") and type(max_iterations) is int
                and 0 < max_iterations <= 2147483647):
            import json

            from .._native import native, workers
            from ..geometric import _material, _part

            try:
                report_text, solved_text = native.inline_optimize(
                    text, _part, _material, workers(), collision_mode, max_iterations, installed)
            except ValueError:
                pass  # Unsupported geometry or diagnostics need the complete driver.
            else:
                native_result = json.loads(report_text)
                native_result.pop("collision_mode", None)
                return native_result, solved_text
        result, _, _ = solve_placement(problem, max_iterations, use_vendor=use_vendor,
                                       collision_mode=collision_mode, verify_scene=verify_scene,
                                       strategy=strategy or "hybrid", starts=starts)
        return result, solved_text
    if type(starts) is not int or starts != 1:
        raise SceneError("multiple starts require a scalar objective")
    solution = _staged_solve(problem, max_iterations, None, True, gain_stop, strategy or "active-set", ray_stages)
    x, start, history = solution[:3]
    values = problem.values(x.tolist(), _DIGITS)
    # Everything reported is measured on the scene as written out, rounding included.
    solved = verify_scene(values)
    if finalize is not None and problem.avoid_collisions:
        collisions = mechanics.primitive_collisions(solved)["collisions"]
        if collisions:
            raise SceneError("Final placement has a collision. " + collisions[0]["message"])
    end = (solved, trace(solved, device="cpu", dtype="float64", wave=problem.wave))
    problem.rays += end[1].rays_traced
    report = analysis.summarize(*end, use_vendor=use_vendor, collisions=collision_mode)
    result = _result(problem, solution, values, end, max_iterations, report)
    if png:
        from ..view.shared.render import render_optimization

        result["png"] = str(render_optimization(problem, start, end, history, png))
    return result, solved_text


def optimize_dict(data: dict, max_iterations: int = 40, prealign: bool = False,
                  collision_mode: str = "primitives", max_rays: int | None = None, summarize: bool = True,
                  sensitivity: bool = True, gain_stop: float | None = None, *, installed: bool = False,
                  strategy: str | None = None, starts: int = 1, ray_stages: tuple[int, ...] = ()) -> tuple[dict, dict]:
    """optimize() on a scene given as data, in memory: no YAML text in or out, no ray segments kept and, with
    collision_mode "primitives", no CAD kernel loaded. Returns the result and the solved scene data (a new dict:
    `data` is not changed), with only the varied numbers changed, rounded as optimize() writes them.

    prealign: when some target detector gets no light from the scene as given, first steer the variables so that
    the chief ray of the light it wants passes through the detector centre (tracing without hardware in the way);
    the solve then starts there. The result's "prealign" says whether it ran and how close it brought the ray.

    max_rays caps launch counts for the search and final verification, including automatic polarization retraces.
    The solver reserves the worst case before each step and charges actual launches in "rays_traced". It stops
    before a step that could exceed the cap (status "ray_limit") and keeps the best point so far. Below the initial
    reservation least_rays(data, prealign), SceneError is raised before tracing. With a cap, wavelength warnings
    cover the actual hits of the verified scene, without a separate trace through obstructing hardware.

    "field_unresolved" names the detectors of field targets whose field at the result is not resolved at the rays
    traced (_unresolved: read from the end trace, no ray more).

    For a caller that reads only the solution, its merit, status, iterations and rays:
    summarize=False skips the report of the solved scene (its "scene_diagnostics" and "collisions" are None), and
    sensitivity=False skips the Jacobian traced at the result, where the search ended on a step, only for the
    "sensitivity" (None then), the undetermined-variable diagnostics and the blind check (a search that stops blind
    there reports "converged", not "no_slope"); where it ended on slopes it traced, they are reported as ever. The
    search takes the same steps and stops in the same place either way; only "rays_traced" and "traces" are lower,
    by the Jacobian not traced. gain_stop: as GAIN_STOP, for this call."""
    if collision_mode not in ("primitives", "cad"):
        raise SceneError(f"collision_mode must be 'primitives' or 'cad', not {collision_mode!r}")
    problem = _Problem(data, installed=installed)
    problem.max_rays = max_rays
    if problem.objective is not None:
        from .placement import solve_placement

        if ray_stages:
            raise SceneError("ray_stages requires least-squares targets")

        if prealign or gain_stop is not None:
            raise SceneError("prealign and gain_stop require least-squares targets")
        result, solved_data, _ = solve_placement(problem, max_iterations, summarize=summarize,
                                                  collision_mode=collision_mode, strategy=strategy or "hybrid", starts=starts)
        return result, solved_data
    if not problem.affords(len(problem.variables) + 2 + bool(prealign)):
        raise SceneError(f"optimize: the search may launch {max_rays} rays, and it needs at least "
                         f"{least_rays(data, prealign)} (a trace of the start, one per variable for the slopes, and "
                         f"one of the result{', and one to see whether to pre-align' if prealign else ''}); nothing "
                         "was traced")
    x0, pre = _prealign(problem) if prealign else (None, {"ran": False})
    if type(starts) is not int or starts != 1:
        raise SceneError("multiple starts require a scalar objective")
    solution = _staged_solve(problem, max_iterations, x0, sensitivity, gain_stop, strategy or "active-set", ray_stages)
    x = solution[0]
    values = problem.values(x.tolist(), _DIGITS)
    solved_data = problem.shifted_data(values)
    solved = problem.verified_scene(solved_data)
    use_hits = summarize and max_rays is not None and bool(analysis.parts_to_check(solved))
    end = (solved, trace(solved, device="cpu", dtype="float64", wave=problem.wave,
                         record_segments=True if use_hits else "chief" if summarize else False))
    problem.rays += end[1].rays_traced
    reached = analysis.reached_by_trace(*end) if use_hits else None
    report = analysis.summarize(*end, collisions=collision_mode, reached=reached) if summarize else None
    result = _result(problem, solution, values, end, max_iterations, report)
    result["prealign"] = pre
    result["collisions"] = None if report is None else report["collisions"]
    result["field_unresolved"] = _unresolved(problem, end)
    return result, solved_data


def _unresolved(problem: _Problem, end) -> list[str]:
    """The detectors of the field targets (WAVE_MEASURES) at which the field of the scene as written out is not
    resolved at the rays it was traced with (a beamlet phase error above analysis.EXPANSION_LIMIT): its couplings,
    port powers and beam sizes there are those of a blurred field. Read from the end trace, so it costs no ray."""
    out = []
    for at in sorted({t.at for t in problem.targets if t.measure in WAVE_MEASURES}):
        hits = end[1].detector_hits.get(at)
        if not analysis.lit(hits) or "beam_source" not in hits:
            continue
        groups = [b for b in analysis.fields(end[1]).groups(hits) if b.power > 1e-300]
        if groups and max(wave.expansion_error(b) for b in groups) > analysis.EXPANSION_LIMIT:
            out.append(at)
    return out


def as_angles(data: dict, variables: list[dict]) -> None:
    """Write each element whose yaw_deg or pitch_deg a variable varies with both angles (the optimizer varies
    numbers that are in the scene): an 'axis' becomes the angles of the same direction, a missing angle is 0."""
    by_name = {e.get("name"): e for e in data.get("elements") or []}
    for v in variables:
        if not isinstance(v, dict) or v.get("vary") not in ("yaw_deg", "pitch_deg"):
            continue
        of = v.get("of")
        names = of if isinstance(of, list) else [of]
        el = by_name.get(names[0]) if len(names) == 1 else None
        if el is None:
            continue
        axis = el.get("axis")
        if isinstance(axis, list) and len(axis) == 3 and math.hypot(*axis) > 0:
            x, y, z = (c / math.hypot(*axis) for c in axis)
            del el["axis"]
            el["yaw_deg"] = math.degrees(math.atan2(y, x)) if math.hypot(x, y) > 1e-12 else 0.0
            el["pitch_deg"] = math.degrees(math.asin(max(-1.0, min(1.0, z))))
        el.setdefault("yaw_deg", 0.0)
        el.setdefault("pitch_deg", 0.0)


def least_rays(data: dict, prealign: bool = False) -> int:
    """Initial reservation for optimize_dict, including possible automatic retraces: a trace of the start,
    one per variable for the slopes, and one of the result. Prealignment adds a check for dark targets.
    A dark start that requires chief-ray steering may need additional budget."""
    problem = _Problem(data)
    if problem.objective is not None:
        if prealign:
            raise SceneError("prealign requires least-squares targets")
        return 2 * rays_traced(problem.scene, False, reserve_retrace=True)
    return (len(problem.variables) + 2 + bool(prealign)) * rays_traced(problem.scene, problem.wave, reserve_retrace=True)
