"""Nearest neighbours and close pairs among points for beamlet launch and power.

Both are exact. `nearest` sorts the points of a plane into a grid of cells and searches the rings of cells around
each point until no nearer point can be left; `close_pairs` sorts the points along the axis they are spread
widest on and sweeps it.
"""

from __future__ import annotations

import math

import numpy as np

from .. import _jit as nb
from .._native import backend


@nb.njit(cache=True)
def _nearest(pts, k, out):
    n = pts.shape[0]
    x0, x1, y0, y1 = pts[0, 0], pts[0, 0], pts[0, 1], pts[0, 1]
    for i in range(n):
        x0, x1 = min(x0, pts[i, 0]), max(x1, pts[i, 0])
        y0, y1 = min(y0, pts[i, 1]), max(y1, pts[i, 1])
    # About two points to a cell; an axis the points do not spread along gets one cell.
    side = math.sqrt(max((x1 - x0) * (y1 - y0), 0.0) / max(n / 2.0, 1.0))
    if not side > 0:
        side = max(x1 - x0, y1 - y0) / max(n / 2.0, 1.0)
    gx = min(max(int((x1 - x0) / side) + 1, 1), n) if side > 0 else 1
    gy = min(max(int((y1 - y0) / side) + 1, 1), n) if side > 0 else 1
    hx = (x1 - x0) / gx if gx > 1 else np.inf
    hy = (y1 - y0) / gy if gy > 1 else np.inf
    h = min(hx, hy)  # a point r rings of cells away is at least (r - 1) h away, and r h from the cell's edge
    cell = np.empty(n, dtype=np.int64)
    start = np.zeros(gx * gy + 1, dtype=np.int64)
    for i in range(n):
        cx = min(int((pts[i, 0] - x0) / hx), gx - 1) if gx > 1 else 0
        cy = min(int((pts[i, 1] - y0) / hy), gy - 1) if gy > 1 else 0
        cell[i] = cx * gy + cy
        start[cell[i] + 1] += 1
    for c in range(gx * gy):
        start[c + 1] += start[c]
    fill = start[:-1].copy()
    members = np.empty(n, dtype=np.int64)
    for i in range(n):  # in index order, so each cell's points are in index order
        members[fill[cell[i]]] = i
        fill[cell[i]] += 1
    best_d = np.empty(k)
    best_i = np.empty(k, dtype=np.int64)
    for i in range(n):
        cx, cy = cell[i] // gy, cell[i] % gy
        found = 0
        ring = 0
        while True:
            for a in range(cx - ring, cx + ring + 1):
                if a < 0 or a >= gx:
                    continue
                edge = a == cx - ring or a == cx + ring
                b = cy - ring
                while b <= cy + ring:
                    if 0 <= b < gy:
                        for m in range(start[a * gy + b], start[a * gy + b + 1]):
                            j = members[m]
                            if j == i:
                                continue
                            d = (pts[j, 0] - pts[i, 0]) ** 2 + (pts[j, 1] - pts[i, 1]) ** 2
                            # Insert into the k best, nearest first, the lower index first among equals.
                            if found < k or d < best_d[k - 1] or (d == best_d[k - 1] and j < best_i[k - 1]):
                                at = min(found, k - 1)
                                while at > 0 and (best_d[at - 1] > d or (best_d[at - 1] == d and best_i[at - 1] > j)):
                                    best_d[at], best_i[at] = best_d[at - 1], best_i[at - 1]
                                    at -= 1
                                best_d[at], best_i[at] = d, j
                                found = min(found + 1, k)
                    b += 1 if edge else max(2 * ring, 1)  # inside the ring's columns: its top and bottom cells only
            # Everything not yet seen lies beyond `ring` whole cells from this point's cell.
            reach = ring * h
            if found == k and best_d[k - 1] < reach * reach:
                break
            if cx - ring <= 0 and cx + ring >= gx - 1 and cy - ring <= 0 and cy + ring >= gy - 1:
                break
            ring += 1
        for m in range(k):
            out[i, m] = best_i[m]


def nearest(points: np.ndarray, k: int) -> np.ndarray:
    """(n, min(k, n - 1)): for each of n points of a plane (n, 2), the indices of its k nearest other points,
    nearest first; among points equally far, the lower index first."""
    pts = np.require(points, dtype=np.float64, requirements=("C", "A"))
    n = pts.shape[0]
    k = max(min(k, n - 1), 0)
    out = np.empty((n, k), dtype=np.int64)
    if k:
        ext = backend()
        if ext is None:
            if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
                raise ValueError("nearest needs finite points of shape (n, 2)")
            _nearest(pts, k, out)
        else:
            ext.spatial_nearest(pts, k, out)
    return out


@nb.njit(cache=True)
def _sweep(pts, order, radius, out):
    """Pairs within `radius` on every axis, swept along axis 0 of the points taken in `order`; written to out (two
    columns) where it is given. Returns how many."""
    n, dim = pts.shape
    count = 0
    fill = out.shape[0] > 0
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if pts[j, 0] - pts[i, 0] > radius:
                break
            near = True
            for d in range(1, dim):
                if abs(pts[j, d] - pts[i, d]) > radius:
                    near = False
                    break
            if near:
                if fill:
                    out[count, 0], out[count, 1] = min(i, j), max(i, j)
                count += 1
    return count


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
    ext = backend()
    sweep = _sweep if ext is None else ext.spatial_sweep
    count = sweep(pts, order, float(radius), np.zeros((0, 2), dtype=np.int64))
    if max_pairs is not None and count > max_pairs:
        raise OverflowError(f"{count} close pairs exceed the limit of {max_pairs}")
    out = np.empty((count, 2), dtype=np.int64)
    if count:
        sweep(pts, order, float(radius), out)
    return out
