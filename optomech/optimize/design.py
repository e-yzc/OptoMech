"""Bounded scalar design optimization and independent constraint scoring."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .. import mechanics
from ..design import Evaluation, GroupEvaluation
from ..scene import SceneError
from .progress import Progress

if TYPE_CHECKING:
    from ..rays.groups import FieldStats


class _Design(Protocol):
    def evaluate(self, params: dict[str, float]) -> Evaluation | GroupEvaluation: ...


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


def _rank(result: dict) -> tuple:
    if not result["geometry_valid"]:
        return (3,)
    violations = [max(0.0, -c["margin"]) / max(1.0, abs(c["limit"])) for c in result["constraints"]
                  if c["margin"] is not None]
    if not result["valid"]:
        # Known feasibility measurements can guide the search even when the merit has missing rays.
        missing = int(result["objective"] is None) + sum(c["margin"] is None for c in result["constraints"])
        return 2, missing, max(violations, default=0.0)
    if not result["feasible"]:
        return 1, max(violations), sum(violations), result["objective"]
    return 0, result["objective"]


def optimize_design(design: _Design, bounds: Mapping[str, tuple[float, float]], objective: _TrialMeasure, *,
                    constraints: Iterable[_TrialMeasure] = (), initial: Mapping[str, float] | None = None,
                    max_iterations: int = 100, max_rays: int | None = None, tolerance: float = 1e-5,
                    max_evaluations: int | None = None, aggregation: str = "max",
                    strategy: str = "hybrid", starts: int = 1, batch_size: int = 16) -> dict:
    """Search a bounded scalar merit with a derivative-free poll in normalized coordinates.

    ``design.evaluate(params)`` produces an Evaluation or GroupEvaluation that
    a caller may score directly. Bounds give absolute values, and ``initial`` defaults to
    their midpoints. Feasible trials rank ahead of infeasible ones. A separate
    final evaluation verifies the selected point, using ``design.verify(params)``
    if defined. A ray budget requires ``design.ray_cost``, a conservative integer
    bound per evaluation (including verification). ``max_evaluations`` likewise
    includes verification. Callback losses are minimized with their sign intact.
    Hybrid supplements polling with local constraint models. Set starts above
    one for Sobol screening and automatic restarts within the shared limits.
    Set batch_size=1 for serial evaluation.
    """
    if strategy not in ("poll", "hybrid"):
        raise SceneError("optimize_design: expected strategy hybrid or poll")
    if type(starts) is not int or not 1 <= starts <= 256:
        raise SceneError("optimize_design: starts must be an integer from 1 to 256")
    if type(batch_size) is not int or batch_size < 1:
        raise SceneError("optimize_design: batch_size must be a positive integer")
    if (isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1
            or _number(tolerance) is None or not 0 < tolerance < 0.25):
        raise SceneError("optimize_design: need positive max_iterations and a tolerance between 0 and 0.25")
    if max_iterations > np.iinfo(np.intc).max:
        raise SceneError(f"optimize_design: max_iterations must be at most {np.iinfo(np.intc).max}")
    if not bounds or any(not isinstance(n, str) or not n for n in bounds):
        raise SceneError("optimize_design: bounds must name at least one parameter")
    names = tuple(bounds)
    try:
        limits = np.asarray([[_number(v) for v in bounds[n]] for n in names], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SceneError("optimize_design: bounds must be finite (lower, upper) pairs") from exc
    if limits.shape != (len(names), 2) or not np.isfinite(limits).all():
        raise SceneError("optimize_design: bounds must be finite (lower, upper) pairs")
    lo, hi = limits.T
    width = hi - lo
    if not np.all((width > 0) & np.isfinite(width)):
        raise SceneError("optimize_design: each lower bound must be smaller than its upper bound")
    x = np.full(len(names), 0.5)
    if initial is not None:
        if initial.keys() != bounds.keys():
            raise SceneError("optimize_design: initial values must name the same parameters as bounds")
        values = np.asarray([_number(initial[n]) for n in names], dtype=np.float64)
        if not np.all((lo <= values) & (values <= hi)):
            raise SceneError("optimize_design: initial values must be within bounds")
        x = (values - lo) / width
    if max_evaluations is not None and (isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int)
                                        or max_evaluations < 2):
        raise SceneError("optimize_design: max_evaluations must allow the initial trace and verification")
    cost = 0
    if max_rays is not None:
        reservation = getattr(design, "ray_cost", None)
        if not isinstance(reservation, int) or isinstance(reservation, bool) or reservation <= 0:
            raise SceneError("optimize_design: max_rays requires a positive design.ray_cost reservation")
        cost = reservation
        if isinstance(max_rays, bool) or not isinstance(max_rays, int) or max_rays < 2 * cost:
            raise SceneError(f"optimize_design: max_rays must allow at least {2 * cost} rays for the start and verification")

    merit, rules = _measures(objective, constraints, aggregation)
    avoid = bool(getattr(design, "avoid_collisions", False))
    rays = evaluations = rejected = 0
    scored: dict[tuple, dict] = {}
    x0 = x.copy()

    def params(point: np.ndarray) -> dict[str, float]:
        if initial is not None and np.array_equal(point, x0):
            return {n: float(initial[n]) for n in names}
        values = np.where(point == 1.0, hi, np.clip(lo + width * point, lo, hi))
        return dict(zip(names, values.tolist()))

    def score(evaluation):
        nonlocal rejected
        if isinstance(evaluation, GroupEvaluation):
            record_launches(evaluation.rays_traced)
            rejected += int(any(case.collision for case in evaluation.cases.values()))
        else:
            record_launches(evaluation.result.rays_traced)
            if avoid:
                collisions = mechanics.primitive_collisions(evaluation.scene)["collisions"]
                if collisions:
                    rejected += 1
                    return _invalid(collisions[0]["message"])
        return _score_trial(evaluation, merit, rules, aggregation)

    def trial(point: np.ndarray, verify: bool = False) -> dict:
        nonlocal evaluations
        evaluate = getattr(design, "verify", design.evaluate) if verify else design.evaluate
        evaluations += 1
        try:
            evaluation = evaluate(params(point))
        except SceneError as error:
            record_launches(error.rays_traced)
            return _invalid(str(error))
        return score(evaluation)

    def record_launches(launched: int) -> None:
        nonlocal rays
        rays += launched
        if max_rays is not None and launched > cost:
            raise SceneError("optimize_design: design.ray_cost underestimated the rays launched")

    from .._native import native

    # Only the YAML adapter rounds parameters. Raw callbacks can depend on
    # every bit of the parameter vector, even when the poses look identical.
    cache_key = getattr(design, "_placement_key", None)

    def key(point):
        return tuple(point) if cache_key is None else cache_key(params(np.asarray(point)))

    progress = Progress()
    incumbent: tuple | None = None

    def remember(k, row):
        nonlocal incumbent
        rank = _rank(row)
        kind = "start" if incumbent is None else "accepted" if rank < incumbent else "rejected"
        if kind != "rejected":
            incumbent = rank
        progress.record(row["objective"], rays, kind, row["feasible"])
        scored[k] = row
        return row

    start = remember(key(x), trial(x))
    generator = np.random.default_rng(0)

    def rotate():
        return np.linalg.qr(generator.standard_normal((x.size, x.size)))[0].ravel().tolist()

    def probe(point):
        k = key(point)
        if k not in scored:
            if max_rays is not None and rays + 2 * cost > max_rays:
                return (), "ray_limit"
            if max_evaluations is not None and evaluations + 2 > max_evaluations:
                return (), "evaluation_limit"
            remember(k, trial(np.asarray(point)))
        return _rank(scored[k]), ""

    def measures(point):
        row = scored[key(point)]
        if not row["valid"]:
            return []
        return [row["objective"], *(c["margin"] for c in row["constraints"])]

    # A failed batch can launch rays before throwing. Under hard caps
    # individual evaluation keeps that recovery from spending verification.
    batch = getattr(design, "evaluate_many", None)
    chunk = min(batch_size, getattr(design, "_search_batch_size", 1))

    def prepare(points):
        nonlocal evaluations, rays
        if batch is None or chunk < 2 or max_rays is not None or max_evaluations is not None:
            return
        fresh = {}
        for point in points:
            k = key(point)
            if k not in scored:
                fresh.setdefault(k, params(np.asarray(point)))
        keys = list(fresh)
        for offset in range(0, len(keys), chunk):
            group = keys[offset:offset + chunk]
            if len(group) < 2:
                continue
            try:
                results = batch([fresh[k] for k in group])
            except SceneError as error:
                rays += error.rays_traced
                evaluations += len(group)
                # The ordinary probe callback isolates the invalid placement.
                continue
            evaluations += len(group)
            for k, evaluation in zip(group, results, strict=True):
                remember(k, score(evaluation))

    seeds = [x]
    status = ""
    if starts > 1:
        try:
            from scipy.stats import qmc
        except ImportError:
            raise SceneError("Sobol restarts require the search extra: uv sync --extra search") from None
        # Screen a power of two. Retain the supplied start even if a coarse
        # global sample appears better. No local search owns a private budget.
        samples = qmc.Sobol(len(names), scramble=True, seed=0).random_base2((4 * starts - 1).bit_length())
        prepare(samples)
        candidates: dict[tuple, np.ndarray] = {}
        for sample in samples:
            _, status = probe(sample)
            if status:
                break
            candidates.setdefault(key(sample), sample)
        candidates.pop(key(x), None)
        order = sorted(candidates, key=lambda k: _rank(scored[k]))
        seeds.extend(candidates[k] for k in order[:starts - 1])

    iterations = runs = 0
    winner = min(seeds, key=lambda p: _rank(scored[key(p)]))
    winner_status = "iteration_limit"
    for i, seed in enumerate(seeds):
        if status or iterations >= max_iterations:
            break
        # Unused iterations roll over after a local stall or convergence.
        allowance = max(1, (max_iterations - iterations) // (len(seeds) - i))
        row = scored[key(seed)]
        chosen, local, used = native.design_poll(
            seed.tolist(), _rank(row), row["valid"], allowance, tolerance, probe, rotate,
            measures, prepare, bool(rules) and strategy == "hybrid")
        iterations += used
        runs += 1
        if _rank(scored[key(chosen)]) <= _rank(scored[key(winner)]):
            winner = np.asarray(chosen)
            winner_status = local
        if local in ("ray_limit", "evaluation_limit"):
            status = local
    x = winner
    status = status or winner_status
    best = scored[key(x)]
    verified = trial(x, verify=True)
    search = progress.report(strategy, verified["objective"], rays, verified["feasible"],
                              valid=verified["valid"], converged=status == "converged")
    search["active_bounds"] = {name: "lower" if xi == 0 else "upper"
                               for name, xi in zip(names, x, strict=True) if xi in (0., 1.)}
    if best["valid"] and (not verified["valid"] or (best["feasible"] and not verified["feasible"])):
        status = "verification_failed"
    return {**verified, "search": search, "params": params(x), "initial_objective": start["objective"],
            "converged": status == "converged", "status": status, "iterations": iterations,
            "evaluations": evaluations, "rays_traced": rays, "collision_rejections": rejected,
            "starts_run": runs}
