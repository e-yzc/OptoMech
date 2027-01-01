"""Bounded sequential least squares using the shared native prescription search."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .._native import native, workers
from ..optimize.solver import _damped_step
from ..scene import SceneError

if TYPE_CHECKING:
    from .design import PreparedPrescription
    from .model import Prescription


class _Trials:
    def __init__(self, prepared: PreparedPrescription, batch_size: int, fields_deg=None):
        from .design import normalize_fields, prescription_data

        if type(batch_size) is not int or batch_size <= 0:
            raise SceneError("batch_size must be a positive integer")
        from .model import Prescription

        if not isinstance(prepared.spec, Prescription):
            raise SceneError("surface optimization requires explicit focus_gap_mm bounds")
        self.spec = prepared.spec
        if fields_deg is not None:
            grid = normalize_fields(fields_deg)
            self.spec = replace(self.spec, fields_deg=grid, field_weights=(1.,) * len(grid))
        fields = self.spec.fields_deg
        try:
            self.engine = native.OrderedDesign(
                json.dumps(prescription_data(self.spec)), list(prepared._tables.values()),
                prepared.rays, min(batch_size, prepared.rays), workers(), fields)
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        self.initial = np.array(self.engine.initial)

    def prescription(self, x) -> Prescription:
        from ..scene.sequential import prescription_lenses

        try:
            return replace(self.spec, lenses=prescription_lenses(self.engine.lenses(x)))
        except ValueError as exc:
            raise SceneError(str(exc)) from None

    def evaluate(self, x, derivatives):
        try:
            matrix, measured = self.engine.evaluate(x, derivatives)
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        return matrix[0], matrix[1:].T, json.loads(measured)


def _factor(transposed, active, gradient):
    """Keep the same BLAS layout and rank cutoff as other Python design solves."""
    columns = transposed[active].T
    hessian = columns.T @ columns
    g = np.asarray(gradient)[active]
    return lambda damping: _damped_step(hessian, g, damping).tolist()


def solve(prepared: PreparedPrescription, batch_size: int, fields_deg=None,
          strategy: str = "active-set", callback=None) -> tuple[Prescription, dict]:
    if strategy not in ("active-set", "trust-region", "projected", "classic", "v"):
        raise SceneError("Expected sequential strategy active-set, trust-region or projected")
    problem = _Trials(prepared, batch_size, fields_deg)
    try:
        if strategy in ("active-set", "trust-region", "v"):
            x, report = problem.engine.solve_v(trust=strategy == "trust-region", callback=callback)
        else:
            x, report = problem.engine.solve(lambda r: float(r @ r), lambda j, r: (j @ r).tolist(), _factor, callback)
    except ValueError as exc:
        raise SceneError(str(exc)) from None
    return problem.prescription(x), json.loads(report)
