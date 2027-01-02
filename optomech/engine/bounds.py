"""Conservative surface bounds for the native intersection search."""

from __future__ import annotations

import math


def _near_extent(s) -> float:
    """Distance from the axis within which a ray can hit the surface or count as passing near it (clipped)."""
    ap = s.aperture
    if s.stop_size is not None:
        return 2 * math.hypot(*s.stop_size)
    if ap is None:
        return 2 * max(s.aperture_radius, s.stop_radius) / s.aperture_cos
    if ap.shape == "polygon":
        return 2 * max(math.hypot(*p) for p in ap.points)
    if ap.shape == "rectangle":
        return 2 * math.hypot(*ap.size)
    if ap.shape == "ellipse":
        return 2 * max(ap.size)
    return 2 * ap.size[-1]


def _sag_bound(s, r: float) -> float:
    """An upper bound on |z| of the hittable part of the surface within distance r of its axis. It holds for a
    cylinder too: there the sag is that of the profile at |x| <= r. A toroid adds its sweep's circle at |y| <= r, as
    sag_reach in native/tracing/intersection.h does."""
    c, k1 = s.curvature, 1 + s.conic
    if c == 0:
        z = 0.0
    elif 1 - k1 * c * c * r * r > 0:
        z = abs(c) * r * r / (1 + math.sqrt(1 - k1 * c * c * r * r))
    else:  # only the half of a closed conic up to its equator is hit (k1 > 0 here)
        z = (1 + 1e-6) / (abs(c) * k1)
    z += sum(abs(a) * r ** (2 * i + 4) for i, a in enumerate(s.asphere))
    if s.curvature_y is not None and r > 0:
        cy = abs(s.curvature_y)
        kap = min(cy / (1 - cy * z) if cy * z < 1 else math.inf, 1 / r)
        z += kap * r * r / (1 + math.sqrt(max(1 - kap * kap * r * r, 0.0)))
    return z * (1 + 1e-6) + 1e-6


def _bound_r2(radius: float) -> float:
    return (radius * (1 + 1e-9) + 1e-6) ** 2
