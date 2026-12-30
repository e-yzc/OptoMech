"""Bounded least squares using validated prescription trials and native ray residuals."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .._native import native, workers
from ..optimize.solver import _damped_step
from ..scene import SceneError
from ..scene.sequential import validate_geometry
from .model import Objective, Prescription

if TYPE_CHECKING:
    from ..scene import Source
    from .design import PreparedPrescription

# Same order as om::ordered::Measure.
_MEASURES = ("rms_radius_mm", "focal_position_mm", "effective_focal_length_mm", "opd_rms_mm")


class _Trials:
    def __init__(self, prepared: PreparedPrescription, batch_size: int, fields_deg=None):
        from .design import normalize_fields

        fields = ((0., 0.),) if fields_deg is None else normalize_fields(fields_deg)
        self.explicit_fields = fields_deg is not None
        plan = prepared.spec.optimize
        if not plan:
            raise SceneError("Sequential optimization requires an optimize block with bounded variables")
        if type(batch_size) is not int or batch_size <= 0:
            raise SceneError("batch_size must be a positive integer")
        self.prepared = prepared
        self.batch_size = min(batch_size, prepared.rays)
        self.plan = plan
        self.variables = [(name, key) for name, key, *_ in plan.variables]
        self.lo, self.hi = np.array([v[2:] for v in plan.variables]).T
        lenses = {lens.name: lens for lens in prepared.spec.lenses}
        self.initial = np.array([getattr(lenses[name], attr) for name, attr in self.variables], dtype=float)
        self.targets = plan.objectives or (Objective("rms_radius_mm"),)
        self.rejected = 0
        self.spectra: list[tuple[Source, list[Objective], np.ndarray, tuple[float, float]]] = []
        for source in prepared.scene.sources:
            goals = [g for g in self.targets if g.wavelength_nm in (None, source.wavelength_nm)]
            if goals:
                args = np.array([(_MEASURES.index(g.measure), g.target, g.weight / (
                    len(prepared.scene.sources) if g.wavelength_nm is None else 1)) for g in goals], dtype=float)
                args[:, 2] /= len(fields)
                self.spectra.extend((source, goals, args, field) for field in fields)

    def prescription(self, x: np.ndarray) -> Prescription:
        change: dict[str, dict[str, Any]] = {}
        for (name, attr), value in zip(self.variables, x, strict=True):
            change.setdefault(name, {})[attr] = float(value)
        spec = self.prepared.spec
        return replace(spec, lenses=tuple(replace(lens, **change.get(lens.name, {})) for lens in spec.lenses))

    def _geometry(self, x):
        return self.prepared._geometry(validate_geometry(self.prescription(x)))

    def evaluate(self, x, derivatives, *, accepted=None):
        p = self.prepared
        geometries = [self._geometry(x)]
        spans = []
        if derivatives:
            for j, value in enumerate(x):
                step = 1e-5 * max(1., abs(value))
                points = []
                for sign in (-1, 1):
                    trial = x.copy()
                    trial[j] = np.clip(value + sign*step, self.lo[j], self.hi[j])
                    try:
                        geometry = self._geometry(trial)
                    except SceneError:
                        # A mechanically impossible perturbation leaves a one-sided slope.
                        geometry, trial[j] = geometries[0], value
                    geometries.append(geometry)
                    points.append(trial[j])
                spans.append(points[1]-points[0])

        blocks, values = [], []
        remaining = None
        if accepted is not None:
            # The accepted candidate has already passed the pupil checks.
            # Reuse its residuals in wavelength order while checking both slopes.
            remaining, values = accepted
        entries = 0
        spans_array = np.asarray(spans, dtype=float)
        for source, goals, args, field in self.spectra:
            # Mechanical variables leave all evaluated material indices unchanged.
            tables = np.repeat(p._tables[source.name][None], len(geometries), axis=0)
            tables[:, :, :3] = geometries
            try:
                block, measured = native.ordered_equations(
                    tables, source.position[0], p.spec.entrance_pupil_mm, p.rays, self.batch_size,
                    workers(), args, spans_array, remaining, field)
            except ValueError as exc:
                raise SceneError(str(exc)) from None
            entries += block.size
            if entries > 32_000_000:
                raise SceneError("Reduce rays, variables or wavelengths to bound the sequential Jacobian")
            if not np.isfinite(block).all():
                raise SceneError("Non-finite merit or slope at this prescription")
            blocks.append(block)
            if remaining is not None:
                remaining = remaining[block.shape[1]:]
            else:
                label = {"field_deg": list(field)} if self.explicit_fields else {}
                values.extend({**asdict(g), **label, "wavelength_nm": source.wavelength_nm, "value": float(v)}
                              for g, v in zip(goals, measured, strict=True))
        matrix = np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]
        return matrix[0], matrix[1:].T, values


def solve(prepared: PreparedPrescription, batch_size: int, fields_deg=None) -> tuple[Prescription, dict]:
    problem = _Trials(prepared, batch_size, fields_deg)
    x, scale = problem.initial, problem.hi - problem.lo
    damping = 1e-3
    converged = False
    residual, jac, values = problem.evaluate(x, True)
    merit = initial = float(residual @ residual)
    iterations = 0
    for iterations in range(1, problem.plan.max_iterations + 1):
        if merit <= 1e-24:
            converged = True
            break
        jac *= scale
        gradient = jac.T @ residual
        free = ~(((x == problem.lo) & (gradient > 0)) | ((x == problem.hi) & (gradient < 0)))
        if not free.any() or np.linalg.norm(gradient[free], ord=np.inf) <= 1e-14:
            converged = True
            break
        active = jac[:, free]
        hessian = active.T @ active
        g = gradient[free]

        def evaluate(candidate):
            nonlocal values, residual, jac, converged, x
            try:
                trial, _, measurements = problem.evaluate(candidate, False)
                score = float(trial @ trial)
                if score < merit:
                    converged = merit - score < 1e-10 * merit or score <= 1e-24
                    if not converged and iterations < problem.plan.max_iterations:
                        # Check the same pupil survives both perturbations before accepting.
                        residual, jac, measurements = problem.evaluate(candidate, True, accepted=(trial, measurements))
                    x, values = candidate, measurements
                return score
            except SceneError:
                problem.rejected += 1
                return float("inf")

        accepted, _, attempts, _, damping, merit = native.damped_search(
            x, problem.lo, problem.hi, scale, free, damping, merit, True, lambda d: _damped_step(hessian, g, d),
            evaluate, lambda: True)
        if not attempts:  # The first step was already below the resolution of the bounds.
            converged = True
        if converged or not accepted:
            break
    return problem.prescription(x), {
        "converged": converged, "iterations": iterations, "initial_merit": initial, "merit": merit,
        "rejected": problem.rejected, "objectives": values,
        "variables": [{"of": name, "vary": attr, "initial": float(a), "value": float(b)}
                      for (name, attr), a, b in zip(problem.variables, problem.initial, x, strict=True)],
    }
