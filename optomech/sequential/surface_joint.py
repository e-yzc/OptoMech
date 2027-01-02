"""Joint least squares in shared normalized surface coordinates."""

import math
from dataclasses import dataclass

import numpy as np

from .._native import native
from ..scene.values import SceneError
from .surface_optimize import _minimize, _step
from .surface_problem import _Problem


class Configuration(_Problem):
    """Retain the prescription and derivative workspace across trial points."""

    def __init__(self, prepared, label, apertures, case_count, *, physical_image=False):
        super().__init__(prepared, 65536, None, stream=True, physical_image=physical_image)
        self.label = label
        self.update_apertures = apertures
        # Budget saved ray prefixes across the entire assembly.
        count = self.rays * len(self.fields) * len(self.spec.wavelengths_nm)
        if count * case_count * 64 > 96 * 1024**2:
            self.derivatives.cacheable = False
        self.radii = None

    def evaluate(self, x, *, derivatives=True):
        try:
            # Numerical fallback probes must resize just like accepted trials.
            if self.update_apertures:
                self.update_apertures(self.spec, x)
                # Resizing can change the launch or a face upstream of the
                # first variable. Reuse prefixes only for identical apertures.
                radii = tuple(s.semi_diameter for s in self.spec.surfaces)
                if radii != self.radii:
                    self.derivatives.cache.clear()
                    self.radii = radii
            return super().evaluate(x, derivatives=derivatives)
        except (ValueError, ArithmeticError) as exc:
            raise SceneError(f"{self.label}: {exc}") from exc


@dataclass
class _JointTrial:
    merit: float
    scores: list[float]
    normal: tuple[np.ndarray, np.ndarray]
    target_met: bool
    deferred: list[int]

    def met(self):
        return self.target_met


class _WeightedProblem:
    def __init__(self, configurations, weights):
        self.configurations = configurations
        total = math.fsum(weights)
        self.weights = [w / total for w in weights]
        self.plan = {"max_iterations": 60}
        self.evaluations = 0
        self.probes = 0
        self.last_failure = None

    def evaluate(self, x):
        self.evaluations += 1
        scores = []
        hessian = np.zeros((len(x), len(x)))
        gradient = np.zeros_like(x)
        met = True
        deferred = []
        # Equivalent to stacking sqrt(weight) times each residual and
        # Jacobian, without keeping a pupil-sized array per condition.
        for case, weight in zip(self.configurations, self.weights, strict=True):
            trial = case.evaluate(x)
            scores.append(trial.merit)
            met = met and trial.met()
            if trial.normal is None and trial.columns is None:
                deferred.append(len(scores) - 1)
            else:
                h, g = case.normal_equations(x, trial)
                hessian += weight * h
                gradient += weight * g
            del trial
        return _JointTrial(math.sumprod(scores, self.weights), scores, (hessian, gradient), met, deferred)

    def attempt(self, x):
        try:
            return self.evaluate(x)
        except (ValueError, ArithmeticError) as exc:
            self.last_failure = str(exc)
            return None

    def normal_equations(self, x, current):
        # Only accepted, nonterminal iterates need numerical differences.
        # Replay one residual at a time to bound memory across temperatures.
        hessian, gradient = current.normal
        for i in current.deferred:
            case = self.configurations[i]
            trial = case.evaluate(x, derivatives=False)
            before = case.evaluations
            h, g = case.normal_equations(x, trial)
            self.probes += case.evaluations - before
            hessian += self.weights[i] * h
            gradient += self.weights[i] * g
            del trial
        current.deferred.clear()
        return current.normal


def _joint_step(model, slope, damping, lower, upper, projected):
    if projected:
        return _step(model, slope, damping, lower, upper, True)
    # bench_step exposes the native ordered prescription active-set solver.
    delta, _ = native.bench_step(model.ravel().tolist(), slope.tolist(), lower.tolist(), upper.tolist(), damping)
    return np.asarray(delta)


def solve_weighted(configurations, weights, x, strategy):
    """Minimize the weighted mean squared residual with common box bounds."""
    problem = _WeightedProblem(configurations, weights)
    start = problem.evaluate(x)
    chosen, end, stop, iterations, _ = _minimize(problem, x, start, strategy, solve_step=_joint_step)
    report = dict(
        initial_merit=start.merit, merit=end.merit, stop=stop,
        iterations=iterations, evaluations=problem.evaluations, converged=stop == "stationary",
        condition_evaluations=sum(c.evaluations for c in configurations), numerical_probes=problem.probes,
        cached_bundles=sum(c.derivatives.reuses for c in configurations),
        jacobians=dict(analytical=sum(c.derivatives.analytical for c in configurations),
                       numerical=sum(c.derivatives.numerical for c in configurations)),
    )
    return chosen, report, start.scores, end.scores
