"""The field of a group of beamlets on points of the detector plane: the sums (compiled, one thread per point),
its irradiance, the grids it is sampled on and the intensity image."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .._native import native, workers
from .beamlets import Beamlets, _copy_rows
from .launch import MIN_FIELD_POWER, FieldError
from .matrices import _C, _F


def field(b: Beamlets, pts: np.ndarray, grad: bool = False):
    """Field and optional x/y derivatives at m points. Scalar fields have shape (m,), polarized fields
    (m, 2 per independent copy). The derivatives add a final axis of length two."""
    pts = np.require(pts, dtype=_F, requirements=("C", "A"))
    copies: Sequence[slice | np.ndarray] = (slice(None),) if b.pol is None else _copy_rows(b)
    width = 1 if b.pol is None else 2
    E = np.empty((len(pts), width * len(copies)), dtype=_C)
    dE = np.empty((*E.shape, 2) if grad else (0, 0, 2), dtype=_C)
    paired = None
    if b.pol is not None and len(copies) == 2:
        # For unpolarized light the two copies often differ only in their Jones vectors.
        # Share the exponential only on an exact row-for-row match. Keep the two sums incoherent.
        first, second = copies
        if all(np.array_equal(x[first], x[second]) for x in (b.q, b.p, b.opl, b.Q, b.c)):
            paired = np.require(b.pol[second], dtype=_C, requirements=("C", "A"))
            copies, width = (first,), 4
    for i, rows in enumerate(copies):
        pol = None if b.pol is None else np.require(b.pol[rows], dtype=_C, requirements=("C", "A"))
        inputs = tuple(np.require(x[rows], dtype=dtype, requirements=("C", "A"))
                       for x, dtype in zip((b.q, b.p, b.opl, b.Q, b.c), (_F, _F, _F, _C, _C)))
        count = 1 if len(inputs[0]) * len(pts) < 8192 else workers()
        native.field_sum(*inputs, float(b.k), pts, grad, E, dE, pol, paired, i * width, count)
    if b.pol is None:
        return E[:, 0], (dE[:, 0] if grad else None)
    return E, (dE if grad else None)


def irradiance(E: np.ndarray) -> np.ndarray:
    """|E|^2 at each point of a field() (m,), summed over its components where it has them."""
    return np.abs(E) ** 2 if E.ndim == 1 else (np.abs(E) ** 2).sum(-1)


def field_at(b: Beamlets, pts: np.ndarray) -> np.ndarray:
    """irradiance() of the field at points (m, 2) of the plane."""
    return irradiance(field(b, pts)[0])


def _grid(cx, cy, hx, hy, n):
    xs = np.linspace(-1, 1, n, dtype=_F)
    X, Y = np.meshgrid(cx + hx * xs, cy + hy * xs, indexing="xy")
    return np.stack([X.ravel(), Y.ravel()], -1), (2 * hx / (n - 1)) * (2 * hy / (n - 1))


def _field_power(I: np.ndarray) -> np.ndarray:
    P = I.sum()
    if not (math.isfinite(float(P)) and float(P) > MIN_FIELD_POWER):
        raise FieldError(f"the beamlets sum to a field of power {float(P):.3g} on the grid around the rays: the light "
                         "arrives, but its field cancels or lies outside that grid, so it cannot be measured")
    return P


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def intensity(b: Beamlets, cx: float, cy: float, hx: float, hy: float, n: int = 160) -> np.ndarray:
    """|E|^2 on an n x n grid of the plane (rows along y), normalised to its peak."""
    pts, _ = _grid(cx, cy, hx, hy, n)
    I = field_at(b, pts)
    return (I / max(float(I.max()), MIN_FIELD_POWER)).reshape(n, n)
