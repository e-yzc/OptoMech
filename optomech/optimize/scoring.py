"""Validate and score objectives and constraints across design cases."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from ..design import Evaluation, GroupEvaluation
from ..scene import SceneError

if TYPE_CHECKING:
    from ..rays.groups import FieldStats


type _Measure = Mapping[str, object] | Callable[[Evaluation], float | None]
type _TrialMeasure = _Measure | GroupMeasure


@dataclass(frozen=True)
class GroupMeasure:
    """A callback on a whole group, optionally returning its limiting case with the scalar."""

    callback: Callable[[GroupEvaluation], float | None | tuple[float | None, str]]
    name: str | None = None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def validate_measure(spec: Mapping, *, constraint: bool = False, elements: Iterable[str] | None = None,
                     sources: Iterable[str] | None = None) -> dict:
    """Validate and normalize a grouped objective or one-sided constraint mapping."""
    who = "optimize constraint" if constraint else "optimize objective"
    if not isinstance(spec, Mapping):
        raise SceneError(f"{who}: expected a measurement mapping")
    available = {"at", "measure", "group_by", "weighting", "source", "sources", "min_coverage", "require_chief"}
    available |= {"name", "min", "max"} if constraint else {"aggregation"}
    unknown = set(spec) - available
    if unknown:
        raise SceneError(f"{who}: unknown key(s) {', '.join(sorted(map(repr, unknown)))}")

    at, measure = spec.get("at"), spec.get("measure")
    if not isinstance(at, str) or not at or (elements is not None and at not in elements):
        raise SceneError(f"{who}: 'at' must name a detector or monitor, got {at!r}")
    measures = ("rms_radius_mm", "coverage") if constraint else ("rms_radius_mm",)
    if measure not in measures:
        raise SceneError(f"{who}: 'measure' must be one of {', '.join(measures)}")
    group_by, weighting = spec.get("group_by", "field"), spec.get("weighting", "power")
    if group_by not in ("field", "source") or weighting not in ("power", "uniform"):
        raise SceneError(f"{who}: 'group_by' must be 'field' or 'source' and 'weighting' must be 'power' or 'uniform'")
    if "source" in spec and "sources" in spec:
        raise SceneError(f"{who}: give either 'source' or 'sources'")
    selected = [spec["source"]] if "source" in spec else spec.get("sources")
    if selected is not None or "source" in spec or "sources" in spec:
        known = None if sources is None else set(sources)
        if (not isinstance(selected, (list, tuple)) or not selected
                or any(not isinstance(s, str) or not s or (known is not None and s not in known) for s in selected)
                or len(set(selected)) != len(selected)):
            raise SceneError(f"{who}: give unique source names in 'source' or 'sources', got {selected!r}")

    min_coverage = _number(spec.get("min_coverage", 1.0))
    require_chief = spec.get("require_chief", False)
    if min_coverage is None or not 0 <= min_coverage <= 1:
        raise SceneError(f"{who}: 'min_coverage' must be between 0 and 1")
    if not isinstance(require_chief, bool):
        raise SceneError(f"{who}: 'require_chief' must be true or false")
    if measure == "coverage" and ({"min_coverage", "require_chief"} & spec.keys()):
        raise SceneError(f"{who}: 'min_coverage' and 'require_chief' apply to spot measurements")

    out = dict(spec)
    if constraint:
        limits = {k for k in ("min", "max") if k in spec}
        if len(limits) != 1:
            raise SceneError(f"{who}: give one bound, 'min' or 'max'")
        key = limits.pop()
        limit = _number(spec[key])
        if limit is None or limit < 0 or (measure == "coverage" and limit > 1):
            raise SceneError(f"{who}: '{key}' must be {'in [0, 1]' if measure == 'coverage' else 'nonnegative and finite'}")
        if "name" in spec and (not isinstance(spec["name"], str) or not spec["name"]):
            raise SceneError(f"{who}: 'name' must be a nonempty string")
        out[key] = limit
    else:
        aggregation = spec.get("aggregation", "max")
        if aggregation not in ("max", "mean"):
            raise SceneError(f"{who}: 'aggregation' must be 'max' or 'mean'")
        out["aggregation"] = aggregation

    out.pop("source", None)
    if selected is not None:
        out["sources"] = list(selected)
    out.update(group_by=group_by, weighting=weighting)
    if measure != "coverage":
        out.update(min_coverage=min_coverage, require_chief=require_chief)
    return out


def _label(group: FieldStats) -> dict:
    field = group.field.item() if isinstance(group.field, np.generic) else group.field
    return {"source": group.source, "field": field}


def _measurement(groups: Sequence[FieldStats], spec: dict, low: bool = False) -> tuple[float | None, dict | None, str | None]:
    if not groups:
        return None, None, f"{spec['at']}: no expected launch rows"
    if spec["measure"] == "coverage":
        group = (min if low else max)(groups, key=lambda g: g.coverage)
        return group.coverage, _label(group), None
    weakest = min(groups, key=lambda g: g.coverage)
    if weakest.coverage < spec["min_coverage"]:
        return None, _label(weakest), (f"{spec['at']}: coverage {weakest.coverage:g} below "
                                       f"{spec['min_coverage']:g}")
    values = []
    for group in groups:
        if spec["require_chief"] and group.chief is None:
            return None, _label(group), f"{spec['at']}: missing or ambiguous chief"
        radius = _number(group.rms_radius_mm)
        if radius is None:
            return None, _label(group), f"{spec['at']}: no finite RMS radius from the selected hits"
        values.append(radius)
    index = (min if low else max)(range(len(values)), key=values.__getitem__)
    value = float(np.mean(values)) if spec.get("aggregation") == "mean" else values[index]
    return value, _label(groups[index]), None


def _callback_value(value: object) -> tuple[float | None, str | None]:
    number = _number(value)
    if number is None and value is not None and (isinstance(value, bool) or not isinstance(value, Real)):
        raise TypeError("an optimization callback must return a real scalar or None")
    return number, None if number is not None else "callback returned no finite scalar"


def _constraint_bound(constraint: _TrialMeasure, index: int) -> tuple[str, str, float]:
    if isinstance(constraint, GroupMeasure):
        name = constraint.name or str(getattr(constraint.callback, "__name__", f"constraint {index}"))
        return name, "min", 0.0
    if callable(constraint):
        return getattr(constraint, "__name__", f"constraint {index}"), "min", 0.0
    side = "min" if "min" in constraint else "max"
    limit = _number(constraint[side])
    assert limit is not None  # validated before tracing
    return str(constraint.get("name", f"{constraint['measure']} at {constraint['at']}")), side, limit


def _bound(name: str, side: str, limit: float, measured: float | None, field: dict | None, reason: str | None) -> dict:
    margin = None if measured is None else measured - limit if side == "min" else limit - measured
    return {"name": name, "value": measured, "bound": side, "limit": limit, "margin": margin,
            "met": margin is not None and margin >= 0, "limiting_field": field, "reason": reason}


def _score(evaluation: Evaluation, objective: _Measure | None, constraints: Sequence[_Measure]) -> dict:
    grouped: dict[tuple, Sequence[FieldStats]] = {}

    def groups(spec: Mapping) -> Sequence[FieldStats]:
        key = spec["at"], spec["weighting"], spec["group_by"]
        if key not in grouped:
            grouped[key] = evaluation.hits(key[0]).grouped(key[1], group_by=key[2])
        measured = grouped[key]
        selected = spec.get("sources")
        if selected is None:
            return measured
        unknown = set(selected) - {s.name for s in evaluation.scene.sources}
        if unknown:
            raise SceneError(f"optimize: unknown sources {', '.join(sorted(unknown))}")
        chosen = [g for g in measured if g.source in selected]
        # All-source queries reunite wavelength partitions under their bundle name.
        # Query explicitly named partitions before grouping to retain their own rows.
        represented = {g.source for g in chosen}
        for name in selected:
            if name in represented:
                continue
            partition = (*key, name)
            if partition not in grouped:
                hits = evaluation.hits(key[0], source=name)
                grouped[partition] = tuple(replace(g, source=name) for g in hits.grouped(key[1], group_by=key[2]))
            if not grouped[partition]:
                raise SceneError(f"optimize: no launch rows for source {name!r}")
            chosen.extend(grouped[partition])
        return chosen

    if objective is None:
        value, field, reason = None, None, None
    elif callable(objective):
        value, reason = _callback_value(objective(evaluation))
        field = None
    else:
        value, field, reason = _measurement(groups(objective), dict(objective))
    bounds: list[dict] = []
    for i, constraint in enumerate(constraints, 1):
        name, side, limit = _constraint_bound(constraint, i)
        if callable(constraint):
            measured, problem = _callback_value(constraint(evaluation))
            limiting_field = None
        else:
            measured, limiting_field, problem = _measurement(groups(constraint), dict(constraint), low=side == "min")
        bounds.append(_bound(name, side, limit, measured, limiting_field, problem))
    if reason is None:
        reason = next((b["reason"] for b in bounds if b["reason"] is not None), None)
    return {"objective": value, "objective_limiting_field": field, "constraints": bounds,
            "feasible": reason is None and all(b["met"] for b in bounds), "geometry_valid": True,
            "valid": reason is None, "reason": reason}


def score_design(evaluation: Evaluation | GroupEvaluation, objective: _TrialMeasure,
                 constraints: Iterable[_TrialMeasure] = (), *, aggregation: str = "max") -> dict:
    """Evaluate a scalar objective and report independent one-sided bounds on an existing trace.

    In Python a callback receives ``Evaluation``. It returns a real scalar loss
    for an objective or a signed margin (nonnegative is feasible) for a constraint.
    ``None`` or a nonfinite number marks an invalid measurement. Exceptions from
    callbacks propagate. For a declarative objective/constraint use a mapping
    accepted by ``validate_measure``. A group applies these measures per case
    with max or mean objective loss, or evaluates a ``GroupMeasure`` across cases.
    """
    merit, rules = _measures(objective, constraints, aggregation)
    return _score_trial(evaluation, merit, rules, aggregation)


def _invalid(reason: str) -> dict:
    return {"objective": None, "objective_limiting_field": None, "constraints": [], "feasible": False,
            "geometry_valid": False, "valid": False, "reason": reason}


def _measures(objective: _TrialMeasure, constraints: Iterable[_TrialMeasure], aggregation: str
              ) -> tuple[_TrialMeasure, tuple[_TrialMeasure, ...]]:
    if aggregation not in ("max", "mean"):
        raise SceneError("group objective aggregation must be 'max' or 'mean'")
    merit = objective if callable(objective) or isinstance(objective, GroupMeasure) else validate_measure(objective)
    rules = tuple(c if callable(c) or isinstance(c, GroupMeasure) else validate_measure(c, constraint=True)
                  for c in constraints)
    return merit, rules


def _group_value(measure: GroupMeasure, evaluation: GroupEvaluation, failed: str | None
                 ) -> tuple[float | None, str | None, str | None]:
    if failed is not None:
        return None, failed, evaluation.cases[failed].reason
    value = measure.callback(evaluation)
    case = None
    if isinstance(value, tuple):
        value, case = value
        if not isinstance(case, str) or case not in evaluation.cases:
            raise SceneError(f"group callback returned unknown limiting case {case!r}")
    number, reason = _callback_value(value)
    return number, case, reason


def _score_group(evaluation: GroupEvaluation, objective: _TrialMeasure, constraints: Sequence[_TrialMeasure],
                 aggregation: str) -> dict:
    case_objective = None if isinstance(objective, GroupMeasure) else objective
    case_constraints = tuple(c for c in constraints if not isinstance(c, GroupMeasure))
    cases: dict[str, dict] = {}
    failed = None
    for name, case in evaluation.cases.items():
        if case.reason is None:
            assert case.evaluation is not None
            score = _score(case.evaluation, case_objective, case_constraints)
        else:
            score = _invalid(case.reason)
            if failed is None:
                failed = name
        cases[name] = {**score, "rays_traced": case.rays_traced, "skipped": case.skipped,
                       "collision": case.collision, "params": case.evaluation.params if case.evaluation else None}

    field = None
    if isinstance(objective, GroupMeasure):
        value, objective_case, objective_problem = _group_value(objective, evaluation, failed)
    else:
        objective_case = next((name for name, s in cases.items() if s["objective"] is None), None)
        if objective_case is None:
            objective_case = max(cases, key=lambda name: cases[name]["objective"])
            values = [score["objective"] for score in cases.values()]
            value = sum(v / len(values) for v in values) if aggregation == "mean" else max(values)
            objective_problem = None
        else:
            value = None
            objective_problem = cases[objective_case]["reason"]
        field = cases[objective_case]["objective_limiting_field"]

    bounds = []
    case_index = 0
    for index, constraint in enumerate(constraints, 1):
        name, side, limit = _constraint_bound(constraint, index)
        bound: dict | None
        if isinstance(constraint, GroupMeasure):
            measured, limiting_case, problem = _group_value(constraint, evaluation, failed)
            bound = _bound(name, side, limit, measured, None, problem)
        else:
            per_case = {n: s["constraints"][case_index] for n, s in cases.items() if s["geometry_valid"]}
            case_index += 1
            limiting_case = next((n for n in cases if n not in per_case or per_case[n]["margin"] is None), None)
            if limiting_case is None:
                limiting_case = min(per_case, key=lambda n: per_case[n]["margin"])
            bound = per_case.get(limiting_case)
            if bound is None:
                bound = _bound(name, side, limit, None, None, cases[limiting_case]["reason"])
        bounds.append({**bound, "name": name, "limiting_case": limiting_case})

    reason, limiting_case = objective_problem, objective_case
    if failed is not None:
        reason, limiting_case = cases[failed]["reason"], failed
    elif reason is None:
        invalid = next((b for b in bounds if b["reason"] is not None), None)
        if invalid:
            reason, limiting_case = invalid["reason"], invalid["limiting_case"]
        else:
            violated = [b for b in bounds if not b["met"]]
            if violated:
                limiting_case = min(violated, key=lambda b: b["margin"] / max(1.0, abs(b["limit"])))["limiting_case"]
    if reason is not None and limiting_case is not None:
        reason = f"{limiting_case}: {reason}"
    return {"objective": value, "objective_limiting_field": field, "objective_limiting_case": objective_case,
            "constraints": bounds, "geometry_valid": failed is None, "valid": reason is None,
            "feasible": reason is None and all(b["met"] for b in bounds), "reason": reason,
            "limiting_case": limiting_case, "cases": cases}


def _score_trial(evaluation: Evaluation | GroupEvaluation, objective: _TrialMeasure,
                 constraints: Sequence[_TrialMeasure], aggregation: str) -> dict:
    if isinstance(evaluation, GroupEvaluation):
        return _score_group(evaluation, objective, constraints, aggregation)
    if isinstance(objective, GroupMeasure) or any(isinstance(c, GroupMeasure) for c in constraints):
        raise SceneError("GroupMeasure requires a GroupEvaluation")
    return _score(evaluation, objective, tuple(c for c in constraints if not isinstance(c, GroupMeasure)))
