"""Summarize the solved placement, sensitivity and remaining constraints."""

from __future__ import annotations

import math

from .. import wave
from ..analysis import report as analysis
from ..scene import (
    MEASURES,
    Target,
)
from .least_squares import _blind, _residuals
from .problem import _Problem

# What a target's residuals are lives in residuals.py; what is said about the solution and how it is written
# out, in report.py. Every name is re-exported here.
from .progress import local_model
from .report import (
    _COORDS,
    _DIGITS,
    _blind_diagnostics,
    _crossings,
    _finite_or_none,
    _label,
    _sensitivity,
    _undetermined,
    _unit,
)
from .residuals import (
    _field_errors,
    _merit,
    _wrapped,
)
from .residuals import measure as target_measure


def _result(problem: _Problem, solution, values: dict, end, max_iterations: int, report: dict | None) -> dict:
    """The optimizer's answer, measured on the solved scene as written out (`end`: that scene and its trace)."""
    x, start, history, status, J, scale, blocks, bad_slopes = solution
    converged = status == "converged"
    diagnostics: list[str] = []
    if status == "iteration_limit":
        diagnostics.append(f"The search stopped at its limit of {max_iterations} iterations while still improving; "
                           "run it again on the solved scene or raise the limit.")
    elif status == "ray_limit":
        diagnostics.append(f"The search stopped after {len(history) - 1} iterations while still improving: its next "
                           f"step would have passed the {problem.max_rays} rays it may launch. The best point so far "
                           "is kept.")
    elif status == "numerical_error":
        diagnostics.append("The search stopped without finding a minimum: its trial scenes gave no finite measure of "
                           "the targets. The beam is probably lost or degenerate near the start; trace the scene and "
                           "act on its diagnostics, or narrow the variables' ranges.")
    elif status == "no_slope":
        diagnostics += _blind_diagnostics(problem, _blind(problem, J, blocks), end)
    if problem.monitor_conflicts:
        diagnostics.append(f"Rejected {problem.monitor_conflicts} placements with coincident monitor hits.")
        if problem.missing_probe and J is not None:
            diagnostics.append("Sensitivity is unavailable because a final probe could not be traced.")
            J = None
    if problem.beam_switches:
        names = ", ".join(sorted(problem.beam_switches))
        diagnostics.append(f"Beam size at {names} switched between masked-pupil propagation and beamlets during "
                           "a slope calculation. The change can distort alignment. Check the result at higher "
                           "ray counts and nearby positions.")
        if problem.unstable_slopes and J is not None:
            diagnostics.append("Sensitivity is unavailable because the final probes crossed that model boundary.")
            J = None
    if problem.rejected:
        diagnostics.append(f"Rejected {problem.rejected} trial placements for primitive collisions. "
                           f"Last rejected placement: {problem.last_collision}")
    if bad_slopes:
        diagnostics.append(f"{bad_slopes} slopes of the targets came out as no finite number and were taken as zero.")

    variables = []
    for j, (v, shift) in enumerate(zip(problem.variables, x.tolist())):
        # at a limit to the digits written out (a step that stops just short of one is there for the solved file)
        left, right = shift - problem.lo[j], problem.hi[j] - shift
        side = ("lo" if left <= right else "hi") if min(left, right) <= 5e-7 else None
        stop = problem.stops.get((j, side)) if side is not None else None
        entry = {"of": list(v.of), "vary": v.vary, "unit": _unit(v), "change": round(shift, _DIGITS) + 0.0,
                 "allowed": [round(v.lo, _DIGITS), round(v.hi, _DIGITS)], "at_limit": side is not None}
        if len(v.of) == 1 and v.vary != "along_axis":
            raw = problem.placed[v.of[0]]
            entry["start"] = raw["position"][_COORDS.index(v.vary)] if v.vary in _COORDS else raw[v.vary]
            entry["value"] = values[v.of[0], v.vary]
            if (v.of[0], v.vary) in problem.output_limits:
                entry["change"] = round(entry["value"] - entry["start"], _DIGITS) + 0.0
        entry["active_bound"] = {"lo": "lower", "hi": "upper"}.get(side) if side else None
        variables.append(entry)
        if stop:
            element, detector, clearance = stop
            entry["stopped_by"] = detector
            diagnostics.append(f"{_label(v)} stopped at {shift:+g} {_unit(v)}, where '{element}' reaches the plane of "
                               f"detector '{detector}' (its position {clearance:.3g} mm in front of it): the search keeps "
                               f"it in front, since past that '{detector}' would measure the light before '{element}'. "
                               f"If the target wants it further, move '{detector}' or choose other parts.")
        elif entry["at_limit"]:
            diagnostics.append(f"{_label(v)} stopped at its limit of {shift:+g} {_unit(v)}. If the layout allows, widen its "
                               "range; otherwise the targets are not reachable with these variables.")
    diagnostics += _crossings(problem, end[0])

    def show(t: Target, numbers):
        if numbers is None:
            return None
        return round(numbers[0], 9) if MEASURES[t.measure][0] == 1 else [round(a, 9) for a in numbers]

    def measured(t: Target, hits, res):
        """Also check each paraxial path during its fit, even when no scene summary was requested."""
        if hits is None:
            return None, {}
        if t.measure == "coupling" and "chief_Q" in hits:
            paths = wave.paraxial.path_couplings(hits)
            eta = wave.paraxial.coupling_from_paths(paths, wave.paraxial.arrived(hits))
            return [eta], wave.paraxial.fit_quality(paths)
        return target_measure(hits, t.measure, t.reference, analysis.fields(res)).tolist(), {}

    targets = []
    for t in problem.targets:
        h0, h1 = problem.hits(start, t), problem.hits(end, t)
        with _field_errors(t):
            before, quality_start = measured(t, h0, start[1])
            after, quality_end = measured(t, h1, end[1])
        met = after is not None and all(abs(_wrapped(t, a - b)) <= t.tolerance for a, b in zip(after, t.target))
        entry = {"at": t.at, "measure": t.measure, "target": show(t, t.target), "tolerance": t.tolerance,
                 "start": show(t, before), "value": show(t, after), "met": met}
        entry.update({k: getattr(t, k) for k in ("source", "reference") if getattr(t, k) is not None})
        if t.measure == "coupling":
            entry["model"] = "paraxial" if "chief_Q" in h0 else "field"
            entry.update(quality_end)
            diagnostics.extend(analysis.fiber_diagnostics(t.at, quality_end, source=t.source, start=quality_start))
        targets.append(entry)
        if not met:
            diagnostics.append(f"Target {t.measure} at '{t.at}' is {show(t, after)}, not within {t.tolerance:g} of {show(t, t.target)}.")
        p0, p1 = float(h0["power"].sum()), float(h1["power"].sum()) if h1 is not None else 0.0
        if t.measure != "power" and p1 < 0.99 * p0:
            diagnostics.append(f"The power on '{t.at}' fell from {p0:.4g} to {p1:.4g} ({100 * (p1 / p0 - 1):.1f}%): light is "
                               f"being cut on the way (scene_diagnostics says where). A 'power' target at '{t.at}' would hold it.")
    # Where the search is blind, its slopes say nothing about which variables matter.
    diagnostics = list(dict.fromkeys(diagnostics)) + ([] if status == "no_slope" or J is None
                                                      else _undetermined(problem, J, x, scale))

    final_merit = _merit(_residuals(problem, end))
    met_all = all(t["met"] for t in targets)
    model = None if J is None or bad_slopes else local_model(J, blocks, x, problem.lo, problem.hi)
    search = problem.progress.report(problem.strategy, final_merit, problem.rays, met_all,
                                     valid=math.isfinite(final_merit), converged=converged, model=model)
    search["stages"] = problem.stages
    return {
        "search": search,
        "collision_rejections": problem.rejected,
        "scene": problem.scene.name,
        "converged": converged,
        "status": status,
        "all_targets_met": met_all,
        "valid": math.isfinite(final_merit),
        "iterations": len(history) - 1,
        "traces": problem.traces,
        "rays_traced": problem.rays,
        "merit": {"start": round(history[0], 6), "end": _finite_or_none(final_merit),
                  "history": [round(m, 6) for m in history],
                  "meaning": "root sum of squares of the target errors, each in units of its tolerance (a coupling "
                             "or a visibility wanted at 1 adds ln(measure) / ln(1 - tolerance) to the sum of squares, a "
                             "dark port its power / tolerance)"},
        "variables": variables,
        "targets": targets,
        "sensitivity": None if J is None else {
            "meaning": "for each variable at the solution, with the others held: 'slopes_per_unit' is the change of each "
                       "measure per mm or degree (spreads at a zero target have none: they grow both ways), "
                       "'holds_targets' is how far it may move [down, up] before a target leaves its tolerance, and "
                       "'limited_by' names that target. null where a target is not met at all; a linear estimate.",
            "variables": _sensitivity(problem, J, scale, blocks),
        },
        "diagnostics": diagnostics,
        "scene_diagnostics": None if report is None else report["diagnostics"],
    }
