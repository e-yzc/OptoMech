"""Optional low-resolution seeds for bounded sequential optimization."""

from dataclasses import replace

import numpy as np

from ..scene.values import SceneError
from .design import PreparedPrescription
from .model import Prescription


def _initial_merit(prepared, batch, fields):
    """Score on the requested grid with the same constraints as the final solver."""
    if isinstance(prepared.spec, Prescription):
        from .optimize import _Trials

        trials = _Trials(prepared, batch, fields)
        residual = trials.evaluate(trials.initial, False)[0]
        return float(residual @ residual)
    from .surface_optimize import _Problem

    problem = _Problem(prepared, batch, fields, stream=True)
    x = (problem.initial - problem.lo) / (problem.hi - problem.lo)
    return problem.evaluate(x, derivatives=False).merit


def warm_start(prepared, rays, batch, fields, strategy):
    """Use the draft only if it improves the original on the full pupil."""
    if type(rays) is not int or not 2 <= rays < prepared.rays:
        raise SceneError("draft_rays must be an integer from 2 to one less than the final ray count")
    spec = prepared.spec
    plan = spec.optimize
    if isinstance(plan, dict):
        if "samples" in plan.get("pupil", {}):
            raise SceneError("draft_rays requires a generated pupil")
        # Verification belongs to the final solve. Keep the same geometric
        # bounds, field weights, annulus and transmission limits in the draft.
        spec = replace(spec, optimize={k: v for k, v in plan.items() if k != "verification_rays"})

    info = dict(rays=rays, used=False)
    try:
        draft = PreparedPrescription(spec, rays=rays)
        seed, report = draft.optimize(batch_size=batch, fields_deg=fields, strategy=strategy)
        info.update(iterations=report["iterations"], merit=report["merit"], converged=report["converged"])
        # A bounded draft can be useful long before it reaches stationarity.
        # Older lens-list reports provide an iteration count but no stop code.
        stop = report.get("stop")
        if stop is not None:
            info["stop"] = stop
        exhausted = stop in ("budget", "iteration_limit") or (
            stop is None and not isinstance(plan, dict) and report["iterations"] == plan.max_iterations
        )
        if not (report["converged"] or report.get("target_met") or exhausted):
            info["reason"] = "draft_not_converged"
            return prepared, info
        candidate = PreparedPrescription(replace(seed, optimize=plan), rays=prepared.rays)
        score = _initial_merit(candidate, batch, fields)
    except (SceneError, ArithmeticError) as exc:
        info.update(reason="invalid_draft", detail=str(exc))
        return prepared, info

    initial = _initial_merit(prepared, batch, fields)
    info.update(original_merit=initial, candidate_merit=score)
    if not np.isfinite(score) or score >= initial:
        info["reason"] = "no_improvement"
        return prepared, info
    info["used"] = True
    return candidate, info
