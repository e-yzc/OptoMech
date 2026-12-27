"""The field of a group of beamlets on points of the detector plane: the sums (compiled, one thread per point),
its irradiance, the grids it is sampled on and the intensity image."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .. import _jit as nb
from .._native import backend
from ..engine.kernels import PARALLEL
from .beamlets import Beamlets, _copy_rows
from .launch import MIN_FIELD_POWER, FieldError
from .matrices import _C, _F


@nb.njit(parallel=True, cache=True)
def _field_sum(q, p, opl, Q, c, k, pts, grad, E, dE, pol=None, paired=None):
    """Sum each Gaussian once per point. Numba removes unused Jones components and copies."""
    for j in nb.prange(pts.shape[0]):
        x, y = pts[j, 0], pts[j, 1]
        e0, e1, e0x, e0y, e1x, e1y = 0j, 0j, 0j, 0j, 0j, 0j
        e2, e3, e2x, e2y, e3x, e3y = 0j, 0j, 0j, 0j, 0j, 0j
        for i in range(q.shape[0]):
            dx, dy = x - q[i, 0], y - q[i, 1]
            # Q delta and its quadratic form. Real offsets need only two products per complex scale.
            xx, xy, yy = Q[i, 0, 0], Q[i, 0, 1], Q[i, 1, 1]
            gx = complex(xx.real * dx + xy.real * dy, xx.imag * dx + xy.imag * dy)
            gy = complex(xy.real * dx + yy.real * dy, xy.imag * dx + yy.imag * dy)
            phase = (opl[i] + p[i, 0] * dx + p[i, 1] * dy) + 0.5 * (gx.real * dx + gy.real * dy)
            decay = 0.5 * (gx.imag * dx + gy.imag * dy)
            t = c[i] * np.exp(complex(-k * decay, k * phase))
            t0 = t if pol is None else t * pol[i, 0]
            e0 += t0
            if pol is not None:
                t1 = t * pol[i, 1]
                e1 += t1
            if paired is not None:
                t2, t3 = t * paired[i, 0], t * paired[i, 1]
                e2 += t2
                e3 += t3
            if grad:
                ax, ay = gx + p[i, 0], gy + p[i, 1]
                e0x += t0 * ax
                e0y += t0 * ay
                if pol is not None:
                    e1x += t1 * ax
                    e1y += t1 * ay
                if paired is not None:
                    e2x += t2 * ax
                    e2y += t2 * ay
                    e3x += t3 * ax
                    e3y += t3 * ay
        E[j, 0] = e0
        if pol is not None:
            E[j, 1] = e1
        if paired is not None:
            E[j, 2], E[j, 3] = e2, e3
        if grad:
            dE[j, 0, 0], dE[j, 0, 1] = e0x * (1j * k), e0y * (1j * k)
            if pol is not None:
                dE[j, 1, 0], dE[j, 1, 1] = e1x * (1j * k), e1y * (1j * k)
            if paired is not None:
                dE[j, 2, 0], dE[j, 2, 1] = e2x * (1j * k), e2y * (1j * k)
                dE[j, 3, 0], dE[j, 3, 1] = e3x * (1j * k), e3y * (1j * k)


def field(b: Beamlets, pts: np.ndarray, grad: bool = False):
    """Field and optional x/y derivatives at m points. Scalar fields have shape (m,), polarized fields
    (m, 2 per independent copy). The derivatives add a final axis of length two."""
    pts = np.require(pts, dtype=_F, requirements=("C", "A"))
    ext = backend()
    # Native buffers have fixed precision. Keep Numba's original input types for reference runs.
    real, cmplx = (_F, _C) if ext is not None else (None, None)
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
            paired = np.require(b.pol[second], dtype=cmplx, requirements=("C", "A"))
            copies, width = (first,), 4
    for i, rows in enumerate(copies):
        cols = slice(i * width, (i + 1) * width)
        pol = None if b.pol is None else np.require(b.pol[rows], dtype=cmplx, requirements=("C", "A"))
        inputs = tuple(np.require(x[rows], dtype=dtype, requirements=("C", "A"))
                       for x, dtype in zip((b.q, b.p, b.opl, b.Q, b.c), (real, real, real, cmplx, cmplx)))
        if ext is None:
            with PARALLEL:
                _field_sum(*inputs, float(b.k), pts, grad, E[:, cols], dE[:, cols], pol, paired)  # type: ignore[call-arg]
        else:
            # Different copies write separate columns of the same contiguous output.
            workers = 1 if len(inputs[0]) * len(pts) < 8192 else nb.get_num_threads()
            ext.field_sum(*inputs, float(b.k), pts, grad, E, dE, pol, paired, i * width, workers)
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
