"""Bounded scalar design optimization and independent constraint scoring."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .. import mechanics
from ..design import Evaluation, GroupEvaluation
from ..scene import SceneError
from .progress import Progress

if TYPE_CHECKING:
    pass
from .scoring import GroupMeasure as GroupMeasure
from .scoring import _invalid, _measures, _number, _score_trial, _TrialMeasure
from .scoring import score_design as score_design
from .scoring import validate_measure as validate_measure


class _Design(Protocol):
    def evaluate(self, params: dict[str, float]) -> Evaluation | GroupEvaluation: ...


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
