"""Bounded sequential least squares using the shared native prescription search."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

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

        fields = [] if fields_deg is None else normalize_fields(fields_deg)
        if type(batch_size) is not int or batch_size <= 0:
            raise SceneError("batch_size must be a positive integer")
        self.spec = prepared.spec
        try:
            self.engine = native.OrderedDesign(
                json.dumps(prescription_data(self.spec)), list(prepared._tables.values()),
                prepared.rays, min(batch_size, prepared.rays), workers(), fields)
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        self.initial = np.array(self.engine.initial)

    def prescription(self, x) -> Prescription:
        changes: dict[str, dict[str, Any]] = {}
        assert self.spec.optimize is not None
        for (name, attr, *_), value in zip(self.spec.optimize.variables, x, strict=True):
            changes.setdefault(name, {})[attr] = float(value)
        return replace(self.spec, lenses=tuple(replace(lens, **changes.get(lens.name, {})) for lens in self.spec.lenses))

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
          strategy: str = "active-set") -> tuple[Prescription, dict]:
    if strategy not in ("active-set", "projected", "classic", "v"):
        raise SceneError("Expected sequential strategy active-set or projected")
    problem = _Trials(prepared, batch_size, fields_deg)
    try:
        if strategy in ("active-set", "v"):
            x, report = problem.engine.solve_v()
        else:
            x, report = problem.engine.solve(lambda r: float(r @ r), lambda j, r: (j @ r).tolist(), _factor)
    except ValueError as exc:
        raise SceneError(str(exc)) from None
    return problem.prescription(x), json.loads(report)
