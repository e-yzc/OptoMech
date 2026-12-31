"""Forward derivatives and fixed entrance paths for centered surface-table searches."""

import math

import numpy as np

from .._native import native, workers
from ..scene.values import SceneError


def variations(spec, variables):
    """Map surface numbers to native rows. Gaps translate the following suffix."""
    changes = []
    for row in variables:
        i, key = row["surface"], row["vary"]
        if not i:
            return None
        lo, hi = row["bounds"]
        scale = hi - lo
        if key == "thickness":
            changes.append((i, -2, scale))
        elif key in ("radius", "curvature"):
            if key == "radius":
                c = 1 / spec.surfaces[i].radius
                scale *= -c * c
            changes.append((i - 1, -1, scale))
        elif key == "conic":
            changes.append((i - 1, 0, scale))
        elif key.startswith("a") and key[1:].isdigit():
            changes.append((i - 1, int(key[1:]) // 2, scale))
        else:
            return None
    return changes


class SurfaceDerivatives:
    """One fixed launch, field list, spectrum and pupil sample set per solve."""

    def __init__(self, problem, count):
        self.cache = {}
        self.reuses = 0
        self.analytical = 0
        self.numerical = 0
        self.variables = problem.variables
        self.samples = problem.samples
        self.batch = problem.batch
        self.enabled = (
            problem.plan.get("jacobian", "auto") == "auto"
            and not problem.vignette
            and "focal_constraint" not in problem.plan
            and len(self.variables) <= 64
            and count * len(self.variables) <= 4_000_000
            and all(goal["measure"] in ("polychromatic_rms_mm", "rms_radius_mm", "centroid_x_mm", "centroid_y_mm")
                    for goal in problem.goals)
            and not any(s.transformed or s.coordinate_break for s in problem.spec.surfaces)
            and not any(v["vary"].startswith(("tilt_", "decenter_")) for v in self.variables)
        )
        # Cache only if every varied quantity is downstream of the stop.
        # Consequently no trial can change the launch, aim, or any face in
        # this prefix. The cache is never shared with verification or other solves.
        stop = next(i for i, s in enumerate(problem.spec.surfaces) if s.stop)
        self.cacheable = count * 8 * 8 <= 96 * 1024**2 and all(
            v["surface"] > stop or (v["surface"] == stop and v["vary"] == "thickness")
            for v in self.variables
        )

    def bundle(self, trace, i, field, power, changes):
        key = i, tuple(field)
        saved = self.cache.get(key)
        save = self.cacheable and saved is None
        try:
            data = native.surface_bundle(
                trace.tables[i], trace.launch, trace.distance, trace.pupil, power, field,
                trace.stop_index, trace.iterative, trace.a2, trace.mirror, trace.throughput,
                trace.rays, self.batch, workers(), changes, self.samples, saved, save,
            )
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        if data is None:
            return None
        rays, slopes, prefix = data
        if save:
            prefix.flags.writeable = False
            self.cache[key] = prefix
        if saved is not None:
            self.reuses += 1
        return rays, slopes.reshape(len(changes), trace.rays, 3)


def spot_columns(rays, slopes, measure, value, signed, target):
    """Differentiate power normalization and the centroid before taking RMS."""
    xy = rays[:, :2]
    weights = rays[:, 5] / rays[:, 5].sum()
    offset = xy - weights @ xy
    delta = slopes[:, :, :2]
    log = slopes[:, :, 2]
    center = np.einsum("n,mni->mi", weights, delta) + np.einsum("mn,ni->mi", log, offset * weights[:, None])
    if measure.startswith("centroid"):
        return center[:, int(measure == "centroid_y_mm")].reshape(1, -1)
    relative = log - np.einsum("mn,n->m", log, weights)[:, None]
    derivative = (delta - center[:, None, :]) + 0.5 * relative[:, :, None] * offset
    derivative *= np.sqrt(weights)[None, :, None]
    jac = derivative.reshape(len(slopes), -1).T
    if target == 0:
        return jac
    if not math.isfinite(value) or value <= 1e-15:
        return None
    return (signed @ jac / value).reshape(1, -1)
