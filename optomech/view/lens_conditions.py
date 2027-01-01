"""Shared reference prescription, temperature-dependent optics and fixed physical apertures."""

import math
from functools import lru_cache, partial

import numpy as np

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.surface_joint import Configuration, solve_weighted
from optomech.sequential.surface_optimize import validate

from .lens_environment import aperture_fitter, at_temperature, validate_environment
from .lens_model import count, parameter_value, system, trace, with_parameters
from .lens_pupil import custom_channels, verification_pupil


class ConditionError(ValueError):
    """Do not diagnose a thermal failure by tracing the nominal prescription."""


def operating_environment(d):
    env = d.get("environment")
    if env is None:
        return None
    validate_environment(env)
    cases = env["cases"]
    if len(cases) == 1 and cases[0]["temperature"] == env["reference"]:
        return None
    return env


def _mapped_variables(p, env, case, variables, bounds):
    # Each supported thermal transform is a positive scaling of that parameter.
    # Map both ends so normalized u is identical in each physical prescription.
    ends = [
        at_temperature(with_parameters(p, {k: pair[i] for k, pair in bounds.items()}), env, case)
        for i in range(2)
    ]
    return [
        dict(v, bounds=[parameter_value(end, key) for end in ends])
        for key, v in zip(bounds, variables, strict=True)
    ]


def _condition_plan(p, env, case, variables, goals, limits, bounds):
    mapped = _mapped_variables(p, env, case, variables, bounds)
    plan = dict(variables=mapped, objectives=goals, **limits)
    validate(system(at_temperature(p, env, case), plan))
    return plan


def joint_search(p, d, env, variables, limits, strategy, native_search, formula):
    cases = [case for case in env["cases"] if case["optimize"]]
    weights = [case["weight"] for case in cases]
    total = math.fsum(weights)
    fit = aperture_fitter(p, env, d["bounds"])
    configurations = []
    lo, hi = np.asarray(list(d["bounds"].values()), dtype=float).T

    @lru_cache(maxsize=1)
    def reference_at(x):
        values = np.where(np.asarray(x) == 1, hi, lo + (hi - lo) * x)
        return fit(with_parameters(p, dict(zip(d["bounds"], values.tolist(), strict=True))))

    def apertures(case, spec, u):
        current = at_temperature(reference_at(tuple(u)), env, case)
        for i in p["adaptive"]["surfaces"]:
            spec.surfaces[i].semi_diameter = current[f"D{i}"] / 2

    if formula is None:
        if not 1 <= len(d["goals"]) <= 12:
            raise ValueError("Choose 1–12 objectives")
        for case in cases:
            plan = _condition_plan(p, env, case, variables, d["goals"], limits, d["bounds"])
            label = f"{case['name']} ({case['temperature']:g} °C)"
            try:
                prepared = PreparedPrescription(system(at_temperature(p, env, case), plan), rays=count(p))
                resize = partial(apertures, case) if p.get("adaptive") else None
                configurations.append(Configuration(prepared, label, resize, len(cases)))
            except (ValueError, ArithmeticError) as exc:
                raise ConditionError(f"{label}: {exc}") from exc

    initial, final = [], []

    def score(u, candidate):
        reference = fit(candidate) if formula is not None else None
        values = []
        for i, case in enumerate(cases):
            try:
                if formula is not None:
                    current = at_temperature(reference, env, case)
                    value = formula(current)
                else:
                    value = configurations[i].evaluate(u, derivatives=False).merit
                if not math.isfinite(value):
                    raise ValueError("Non-finite merit")
                values.append(value)
            except (ValueError, ArithmeticError) as exc:
                raise ConditionError(f"{case['name']} ({case['temperature']:g} °C): {exc}") from exc
        if not initial:
            initial.extend(values)
        # native_search always re-evaluates the returned point to check reproducibility.
        final[:] = values
        if env["aggregation"] == "worst":
            return max(values)
        return math.fsum(v * (w / total) for v, w in zip(values, weights, strict=True))

    def gradient(u, candidate):
        reference = fit(candidate)
        combined = np.zeros(len(variables))
        for case, mapped, weight in zip(cases, mappings, weights, strict=True):
            partials = formula.gradient(at_temperature(reference, env, case), mapped)
            if partials is None:
                return None
            combined += (weight / total) * partials
        return combined

    if formula is None and strategy != "poll" and env["aggregation"] == "mean":
        start = (np.array([parameter_value(p, key) for key in d["bounds"]]) - lo) / (hi - lo)
        try:
            chosen, result, initial, final = solve_weighted(configurations, weights, start, strategy)
            q = reference_at(tuple(chosen))
        except (ValueError, ArithmeticError) as exc:
            raise ConditionError(str(exc)) from exc
    elif strategy != "poll" and env["aggregation"] == "mean":
        mappings = [_mapped_variables(p, env, case, variables, d["bounds"]) for case in cases]
        q, result = native_search(p, d["bounds"], strategy, score, gradient=gradient)
        q = fit(q)
    else:
        q, result = native_search(p, d["bounds"], strategy, score)
        q = fit(q)
    result["conditions"] = [
        dict(name=case["name"], temperature=case["temperature"], before=before, after=after)
        for case, before, after in zip(cases, initial, final, strict=True)
    ]
    return q, result


def _spot_radii(p, d, rows):
    # Match the pupil verifier's channel selection. Zero-weight wavelengths
    # have no incident power unless a custom expression explicitly uses them.
    sys = system(p)
    result = {}
    for k, row in enumerate(rows):
        j, i = divmod(k, len(sys.wavelengths_nm))
        if not (d.get("custom") or p.get("adaptive") or (sys.field_weights[j] and sys.wavelength_weights[i])):
            continue
        if row["r"] is None or not math.isfinite(row["r"]):
            return {}
        result[k] = row["r"]
    return result


def verify_conditions(q, d, env, reference, baseline=None):
    checks = []
    for case in env["cases"]:
        if not case["verify"]:
            continue
        report = dict(name=case["name"], temperature=case["temperature"])
        nominal = case["temperature"] == env["reference"]
        trial = {}
        try:
            # Keep the solved physical diameters frozen at verification sampling.
            current = at_temperature(q, env, case)
            if nominal:
                rows, pupil = reference["rows"], reference["pupil"]
            else:
                rows = trace(custom_channels(current) if d.get("custom") else current, detail=False)["rows"]
                pupil = verification_pupil(current, d, rows)
            lost = sum(count(current) - row["hits"] for row in rows)
            trial = _spot_radii(q, d, rows)
            report.update(ok=pupil["ok"] and bool(trial), reason=pupil["reason"], lost=lost,
                          worstRMS=max(trial.values(), default=None), worstAt=max(trial, key=trial.get, default=None))
            if not trial and not report["reason"]:
                report["reason"] = "No valid RMS for a required field or wavelength."
        except (ValueError, ArithmeticError) as exc:
            report.update(ok=False, reason=str(exc), worstRMS=None, lost=None)
        if baseline is not None:
            try:
                start = at_temperature(baseline["p"], env, case)
                if d.get("custom"):
                    start = custom_channels(start)
                rows = baseline["rows"] if nominal else trace(start, detail=False)["rows"]
                draft = _spot_radii(q, d, rows)
                report["draftRMS"] = max(draft.values(), default=None)
                if trial and trial.keys() == draft.keys():
                    increases = {i: trial[i] - draft[i] for i in trial if trial[i] > draft[i]}
                    report.update(worse=len(increases), increase=max(increases.values(), default=0),
                                  increaseAt=max(increases, key=increases.get, default=None))
            except (ValueError, ArithmeticError) as exc:
                report.update(draftRMS=None, draftError=str(exc))
        checks.append(report)
    return checks
