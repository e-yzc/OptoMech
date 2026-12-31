"""Connect scalar design search to the scene solver's bounded shifts and six-decimal scene output."""

from __future__ import annotations

from ..analysis import report as analysis
from ..design import Evaluation, prepare_scene
from ..engine.trace import trace
from ..scene import SceneError
from .design import optimize_design
from .report import _DIGITS


class _Placement:
    def __init__(self, problem, verify_scene=None) -> None:
        self.problem = problem
        self.verify_scene = verify_scene
        self.avoid_collisions = problem.avoid_collisions
        data = {k: v for k, v in problem.data.items() if k != "optimize"}
        # Repeated monitor hits need path history to select the first crossing as verification does.
        spec = problem.scene.optimize
        measured = {m["at"] for m in (spec.objective, *spec.constraints)}
        history = any(e.type == "monitor" and e.name in measured for e in problem.scene.elements)
        self.design = prepare_scene(data, history=history, wave=False, device="cpu", installed=problem.installed)
        self.ray_cost = self.design.ray_cost
        self._search_batch_size = self.design._search_batch_size
        self.names = [f"shift_{i}" for i in range(len(problem.variables))]
        self.final: Evaluation | None = None

    def values(self, params):
        return self.problem.values([params[key] for key in self.names], _DIGITS)

    def _placement_key(self, params):
        return tuple(self.values(params).items())

    def evaluate_many(self, candidates):
        return self.design.evaluate_many(
            {f"{name}.{key}": value for (name, key), value in self.values(p).items()} for p in candidates)

    def evaluate(self, params):
        # Search the same grid that can be written back to YAML, including at contacts.
        return self.design.evaluate({f"{name}.{key}": value for (name, key), value in self.values(params).items()})

    def verify(self, params):
        values = self.values(params)
        self.solved = self.problem.shifted_data(values)
        scene = self.verify_scene(values) if self.verify_scene else self.problem.verified_scene(self.solved)
        self.final = Evaluation(scene, trace(scene, device="cpu", dtype="float64", wave=False), params)
        return self.final


def solve_placement(problem, max_iterations, *, summarize=True, collision_mode="cad", use_vendor=False,
                    verify_scene=None, strategy="hybrid", starts=1):
    spec = problem.scene.optimize
    design = _Placement(problem, verify_scene)
    bounds = dict(zip(design.names, zip(problem.lo, problem.hi), strict=True))
    # Older saved scenes can start just outside a limit by a rounding unit.
    initial = {name: min(hi, max(lo, 0.0)) for name, (lo, hi) in bounds.items()}
    result = optimize_design(design, bounds, spec.objective, constraints=spec.constraints,
                             initial=initial, max_iterations=max_iterations,
                             max_rays=problem.max_rays, strategy=strategy, starts=starts)
    if design.final is None:
        raise SceneError(f"could not verify a placement ({result['status']})")
    end = design.final
    report = None
    if summarize:
        reached = analysis.reached_by_trace(end.scene, end.result) if problem.max_rays is not None else None
        report = analysis.summarize(end.scene, end.result, collisions=collision_mode, use_vendor=use_vendor,
                                    reached=reached)
    result["scene"] = end.scene.name
    values = design.values(end.params)
    start = problem.values([0.0] * len(problem.variables))
    shifts = {key: values[key] - start[key] for key in problem.output_limits}
    result["variables"] = [{"of": list(v.of), "vary": v.vary, "shift": shifts.get((v.of[0], v.vary), end.params[name])}
                           for name, v in zip(design.names, problem.variables)]
    # The file may land on a stop after rounding. Report the actual
    # shift and scene control names instead of internal shift indices.
    result["search"].pop("active_bounds")
    for v, low, high in zip(result["variables"], problem.lo, problem.hi, strict=True):
        v["allowed"] = [low, high]
        v["active_bound"] = "lower" if v["shift"] <= low + 5e-7 else "upper" if v["shift"] >= high - 5e-7 else None
        v["at_limit"] = v["active_bound"] is not None
    result.pop("params", None)
    result["scene_diagnostics"] = report["diagnostics"] if report else None
    result["collisions"] = report["collisions"] if report else None
    return result, design.solved, values
