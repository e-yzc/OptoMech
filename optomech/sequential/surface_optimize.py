"""Bounded least squares for sequential interface tables using the native ray kernel."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

import numpy as np

from ..scene.values import SceneError
from .design import PreparedPrescription
from .exchange.model import System
from .surface_paraxial import focal as _focal  # noqa: F401 - retained for prescription analysis
from .surface_problem import _Problem
from .surface_pupil import pupil_boundaries, pupil_samples
from .surface_validation import _check_glass as _check_glass
from .surface_validation import validate as validate
from .surfaces import SurfaceTrace


def _step(hessian, gradient, damping, lower, upper, projected):
    """Solve a damped quadratic in the box, releasing bounds that oppose descent."""
    diagonal = np.maximum(np.diag(hessian), 1e-16)
    matrix = hessian + damping * np.diag(diagonal)
    step = np.zeros_like(gradient)
    fixed = np.zeros(len(step), dtype=bool)
    for _ in range(4 * len(step) + 2):
        free = ~fixed
        rhs = -gradient[free] - matrix[free][:, fixed] @ step[fixed]
        trial = step.copy()
        trial[free] = np.linalg.lstsq(matrix[free][:, free], rhs, rcond=None)[0]
        if projected:
            return np.clip(trial, lower, upper)
        outside = (trial < lower) | (trial > upper)
        if np.any(outside):
            # Stop at the first encountered bound, then optimize the remaining axes.
            bound = np.clip(trial, lower, upper)
            indices = np.flatnonzero(outside)
            fraction = (bound[outside] - step[outside]) / (trial[outside] - step[outside])
            first = int(np.argmin(fraction))
            j = indices[first]
            step += fraction[first] * (trial - step)
            step[j] = bound[j]
            fixed[j] = True
            continue
        step = trial
        slope = matrix @ step + gradient
        violation = np.where(fixed, np.where(step == lower, -slope, slope), 0.0)
        if violation.max() <= 1e-12 * np.max(np.abs(gradient)):
            break
        fixed[violation.argmax()] = False
    return np.clip(step, lower, upper)


def _stationarity(x, hessian, gradient, merit):
    """Project out downhill directions blocked by the box, in sensitivity units."""
    projected = np.where(((x == 0) & (gradient > 0)) | ((x == 1) & (gradient < 0)), 0.0, gradient)
    scale = np.sqrt(np.maximum(np.diag(hessian), 1e-24))
    norm = float(np.max(np.abs(projected) / scale))
    return scale, norm, 1e-10 * max(1.0, math.sqrt(merit))


def _verify(problem, x, check_stationarity):
    """Check both dense pupils at the same physical design, without prefix reuse."""
    def score(label, derivatives=False):
        try:
            trial = problem.evaluate(x, derivatives=derivatives)
        except SceneError as exc:
            raise SceneError(f"{label} pupil verification failed: {exc}") from None
        result = dict(rays=problem.rays, rms_mm=trial.rms_mm, merit=trial.merit,
                      throughput=trial.throughput, objectives=trial.objectives)
        if "tolerance_mm" in problem.goals[0]:
            result["target_met"] = trial.met()
        if derivatives:
            hessian, gradient = problem.normal_equations(x, trial)
            _, norm, threshold = _stationarity(x, hessian, gradient, trial.merit)
            result.update(projected_gradient_norm=norm, stationarity_threshold=threshold,
                          stationary=bool(norm <= threshold and np.all(np.diag(hessian) > 0)))
        return result, trial.system

    requested, system = score("requested", check_stationarity and problem.can_linearize)
    problem.samples = pupil_samples(problem.plan, problem.rays, verify=True)
    independent, _ = score("independent")
    # Preserve the original rotated verification metrics and expose the exact
    # requested trace separately. Both must satisfy any specified tolerance.
    report = dict(independent, requested=requested)
    if "target_met" in independent:
        report["independent_target_met"] = independent["target_met"]
        report["target_met"] = independent["target_met"] and requested["target_met"]
    if not problem.vignette:
        # Boundary probes are feasibility tests only. Never add them to the
        # objective or use their hit fraction to estimate transmitted power.
        rim = pupil_boundaries(problem.plan)
        trace = SurfaceTrace(system, len(rim), force_frames=problem.derivatives.posed)
        for j, (field, weight) in enumerate(zip(problem.fields, problem.weights, strict=True)):
            if not weight:
                continue
            for i, power in enumerate(trace.powers):
                if not power:
                    continue
                rays = trace.sample(i, field, rim)
                if np.any(rays[:, 8] != 0) or not np.all(rays[:, 5] > 0):
                    raise SceneError(f"pupil boundary verification failed at field {j}, "
                                     f"{trace.system.wavelengths_nm[i]} nm")
        report["boundary_rays_per_channel"] = len(rim)
    return report


def _minimize(problem, x, current, strategy, callback=None, *, solve_step=_step):
    """Shared bounded LM iteration for single and joint surface problems."""
    iterations = 0
    damping = 1e-4
    trust = strategy == "trust-region"
    radius = 0.25 if trust else 1.0
    stop = "iteration_limit"
    def emit(event, **details):
        if callback is not None:
            callback(dict(event=event, iteration=iterations, evaluations=problem.evaluations, rejected=problem.rejected,
                          merit=current.merit, values=problem.values(x).tolist(), damping=damping,
                          min_power_fraction=current.transmission, clearance=current.clearance, **details))

    emit("initial")
    while iterations < problem.plan.get("max_iterations", 30) and not current.met():
        hessian, gradient = problem.normal_equations(x, current)
        # Normalize each component by its residual sensitivity, including small
        # asphere terms whose change in merit can be much less than one mm².
        scale, gradient_norm, threshold = _stationarity(x, hessian, gradient, current.merit)
        if callback is not None:
            emit("linearization", column_norms=np.sqrt(np.diag(hessian)).tolist(),
                 projected_gradient_norm=gradient_norm, stationarity_threshold=threshold)
        if gradient_norm <= threshold:
            stop = "stationary" if np.all(np.diag(hessian) > 0) else "unobservable"
            break
        # Box normalization alone leaves high-order asphere columns many
        # orders weaker than focus. In the normal equations their relative
        # magnitude is squared and lstsq can discard an entire direction.
        # Solve for scale * step so the active-set tests use the same
        # sensitivity units as the stationarity check.
        model = hessian / scale[:, None] / scale
        slope = gradient / scale
        iterations += 1
        for attempt in range(1, 17):
            lower, upper = np.maximum(-x, -radius), np.minimum(1 - x, radius)
            lo, hi = lower * scale, upper * scale
            delta = solve_step(model, slope, damping, lo, hi, strategy == "projected")
            # Preserve exact bound contact across the scale round trip.
            step = np.where(delta == lo, lower, np.where(delta == hi, upper, delta / scale))
            prediction = -float(step @ (2 * gradient + hessian @ step))
            if prediction > 0:
                candidate = np.clip(x + step, 0.0, 1.0)
                trial = problem.attempt(candidate)
                if trial is not None and trial.merit < current.merit:
                    agreement = (current.merit - trial.merit) / prediction
                    x, current = candidate, trial
                    emit("accepted", attempt=attempt, predicted_reduction=prediction, agreement=agreement)
                    damping = max(1e-12, damping * (0.25 if agreement > 0.75 else 2 if agreement < 0.25 else 1))
                    if trust:
                        radius = min(1.0, radius * (2 if agreement > 0.75 else 0.5 if agreement < 0.25 else 1))
                    break
                emit("rejected", attempt=attempt, predicted_reduction=prediction,
                     reason=problem.last_failure if trial is None else "no merit decrease")
            else:
                emit("rejected", attempt=attempt, reason="no predicted decrease")
            damping *= 8
            if trust:
                radius *= 0.5
        else:
            stop = "stalled"
            break
    if current.met():
        stop = "target_met"
    return x, current, stop, iterations, emit


def solve(
    prepared: PreparedPrescription, batch_size: int, fields_deg=None, strategy: str = "active-set", callback=None,
    *, physical_image: bool = False,
) -> tuple[System, dict]:
    """Rebuild the physical tables at each trial, leaving the prepared input unchanged."""
    if not isinstance(prepared.spec, System) or prepared.spec.optimize is None:
        raise SceneError("surface optimization requires an optimize block with bounded variables")
    strategy = {"v": "active-set", "classic": "projected"}.get(strategy, strategy)
    if strategy not in ("active-set", "projected", "trust-region"):
        raise SceneError("expected sequential strategy active-set, projected or trust-region")
    validate(prepared.spec)
    problem = _Problem(prepared, batch_size, fields_deg, stream=True, physical_image=physical_image)
    x = (problem.initial - problem.lo) / (problem.hi - problem.lo)
    if "verification_rays" in problem.plan and problem.plan["verification_rays"] <= problem.rays:
        raise SceneError("verification_rays must exceed the optimization ray count")
    # Snapshot verification inputs before a callback can change the prepared prescription.
    verification = (_Problem(prepared, batch_size, fields_deg, verify=True, stream=True, physical_image=physical_image)
                    if "verification_rays" in problem.plan else None)
    current = problem.evaluate(x)
    initial_merit, initial_rms = current.merit, current.rms_mm
    x, current, stop, iterations, emit = _minimize(problem, x, current, strategy, callback)
    solved = replace(current.system, optimize=deepcopy(problem.plan))
    variables = [
        dict(**v, initial=float(start), value=float(value))
        for v, start, value in zip(problem.variables, problem.initial, problem.values(x), strict=True)
    ]
    report = dict(
        strategy=strategy,
        stop=stop,
        converged=stop == "stationary",
        valid=True,
        feasible=True,
        iterations=iterations,
        evaluations=problem.evaluations,
        jacobians=dict(analytical=problem.derivatives.analytical, numerical=problem.derivatives.numerical),
        cached_bundles=problem.derivatives.reuses,
        rejected=problem.rejected,
        initial_merit=initial_merit,
        merit=current.merit,
        initial_rms_mm=initial_rms,
        rms_mm=current.rms_mm,
        min_power_fraction=current.transmission,
        variables=variables,
        objectives=current.objectives,
        throughput=current.throughput,
        clearance=current.clearance,
        pupil=dict(rays=problem.rays, **deepcopy(problem.plan.get("pupil", {}))),
    )
    if verification is not None:
        # Verify the actual solved apertures, never refit them to the verification rays.
        if problem.apertures:
            for i in problem.apertures["surfaces"]:
                verification.spec.surfaces[i].semi_diameter = solved.surfaces[i].semi_diameter
        report["verification"] = _verify(verification, x, stop == "stationary")
        if stop == "stationary" and not report["verification"]["requested"].get("stationary"):
            report["converged"] = False
            stop = report["stop"] = ("verification_not_stationary" if verification.can_linearize
                                     else "verification_stationarity_unchecked")
    if current.constraint:
        report["focal_constraint"] = current.constraint
    if "tolerance_mm" in problem.goals[0]:
        report["target_met"] = current.met() and report.get("verification", {}).get("target_met", True)
        if stop == "target_met" and not report["target_met"]:
            stop = report["stop"] = "verification_missed_target"
    emit("stop", stop=stop)
    return solved, report
