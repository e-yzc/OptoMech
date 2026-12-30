"""Nearest neighbours and close pairs among points for beamlet launch and power.

Both are exact. `nearest` sorts the points of a plane into a grid of cells and searches the rings of cells around
each point until no nearer point can be left; `close_pairs` sorts the points along the axis they are spread
widest on and sweeps it.
"""

from __future__ import annotations

import numpy as np

from .._native import native


def nearest(points: np.ndarray, k: int, *, compact=False) -> np.ndarray:
    """(n, min(k, n - 1)): for each of n points of a plane (n, 2), the indices of its k nearest other points,
    nearest first; among points equally far, the lower index first."""
    pts = np.require(points, dtype=np.float64, requirements=("C", "A"))
    n = pts.shape[0]
    k = max(min(k, n - 1), 0)
    out = np.empty((n, k), dtype=np.int32 if compact and n <= 2**31 - 1 else np.int64)
    if k:
        native.spatial_nearest(pts, k, out)
    return out


def close_pairs(points: np.ndarray, radius: float = 1.0, *, max_pairs: int | None = None) -> np.ndarray:
    """(m, 2) index pairs i < j of the points (n, d) that lie within `radius` of each other on every axis (the
    Chebyshev distance), each pair once. Raise OverflowError before allocating more than max_pairs rows."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.zeros((0, 2), dtype=np.int64)
    if not np.isfinite(pts).all():
        raise ValueError("close_pairs needs finite points")
    # Sweep the axis the points spread widest along: the fewest candidates.
    spread = np.argmax(pts.max(0) - pts.min(0))
    pts = np.ascontiguousarray(np.roll(pts, -int(spread), axis=1))
    order = np.argsort(pts[:, 0], kind="stable").astype(np.int64, copy=False)
    sweep = native.spatial_sweep
    count = sweep(pts, order, float(radius), np.zeros((0, 2), dtype=np.int64))
    if max_pairs is not None and count > max_pairs:
        raise OverflowError(f"{count} close pairs exceed the limit of {max_pairs}")
    out = np.empty((count, 2), dtype=np.int64)
    if count:
        sweep(pts, order, float(radius), out)
    return out
