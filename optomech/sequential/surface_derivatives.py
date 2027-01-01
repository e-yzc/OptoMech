"""Forward derivatives and fixed entrance paths for centered surface-table searches."""

import math
from bisect import bisect_left

import numpy as np

from .._native import native, workers
from ..scene.values import SceneError
from .path_derivatives import frame_motion

# Cap live raw tangents per field. The native kernel also bounds the
# number of simultaneous directions in each ray's working state.
_MAX_TANGENTS = 4_000_000
_GROUP_SIZE = 64


def variations(trace, variables, wave):
    """Map surface numbers to native rows. Gaps translate the following suffix."""
    spec = trace.system
    changes = []
    for row in variables:
        i, key = row["surface"], row["vary"]
        if not i:
            return None
        lo, hi = row["bounds"]
        scale = hi - lo
        k = bisect_left(trace.numbers, i)
        if key.startswith(("tilt_", "decenter_")):
            changes.append((k, -1, 0.))
        elif key == "thickness":
            changes.append((bisect_left(trace.numbers, i+1), -2, scale))
        elif key in ("radius", "curvature"):
            if key == "radius":
                c = 1 / spec.surfaces[i].radius
                scale *= -c * c
            changes.append((k, -1, scale))
        elif key in ("material", "abbe"):
            face = spec.surfaces[i]
            if face.abbe is not None:
                dn = native.model_glass_gradient(face.material, face.abbe, wave)
                scale *= dn[int(key == "abbe")]
            changes.append((k, -3, scale))
        elif key == "conic":
            changes.append((k, 0, scale))
        elif key.startswith("a") and key[1:].isdigit():
            changes.append((k, int(key[1:]) // 2, scale))
        else:
            return None
    return changes


class Directions:
    """Wavelength-specific index seeds and one shared dependent curvature."""

    def __init__(self, trace, seeds, constraint):
        self.seeds = seeds
        self.frames, self.motion = [], None
        self.dependent = None if constraint is None else constraint["surface"] - 1
        self.dc = None
        if constraint is not None:
            # F(x,c(x)) = target at the specified wavelength. The resulting
            # physical curvature (and its derivative) applies to all colours.
            i = trace.system.wavelengths_nm.index(constraint["wavelength_nm"])
            partial = self._partials(trace, i, constraint["measure"])
            if not math.isfinite(partial[-1]) or not partial[-1]:
                raise ValueError("singular dependent curvature")
            self.dc = -partial[:-1] / partial[-1]
            if not np.isfinite(self.dc).all():
                raise ValueError("nonfinite dependent curvature")

    def __len__(self):
        return len(self.seeds[0])

    def _partials(self, trace, i, name):
        changes = self.seeds[i]
        if self.dependent is not None:
            changes = [*changes, (self.dependent, -1, 1.0)]
        return np.asarray(native.surface_focal_gradient(
            trace.tables[i], trace.a2, trace.mirror, changes, name == "focal_position_mm"
        ))

    def focal(self, trace, i, name):
        try:
            partial = self._partials(trace, i, name)
        except (ValueError, ArithmeticError):
            return None
        if self.dc is None:
            return partial
        return partial[:-1] + partial[-1] * self.dc


class SurfaceDerivatives:
    """One fixed launch, field list, spectrum and pupil sample set per solve."""

    def __init__(self, problem, count):
        self.cache = {}
        self.reuses = 0
        self.analytical = 0
        self.numerical = 0
        self.workspace_bytes = problem.workspace_bytes
        self.variables = problem.variables
        self.samples = problem.samples
        self.batch = problem.batch
        self.constraint = problem.plan.get("focal_constraint")
        self.dispersive = any(v["vary"] in ("material", "abbe") for v in self.variables)
        self.focal_only = all(g["measure"] in ("effective_focal_length_mm", "focal_position_mm")
                              for g in problem.goals)
        self.vignette = problem.vignette
        self.opd = any(g["measure"] == "opd_rms_mm" for g in problem.goals)
        self.posed = (any(s.transformed or s.coordinate_break for s in problem.spec.surfaces)
                      or any(v["vary"].startswith(("tilt_", "decenter_")) for v in self.variables))
        self.full = self.posed or self.vignette or self.opd
        self.enabled = (
            problem.plan.get("jacobian", "auto") == "auto"
            and (not self.opd or count * len(self.variables) <= 1_000_000)
            and len(self.variables) <= 256
            and all(goal["measure"] in (
                "polychromatic_rms_mm", "rms_radius_mm", "centroid_x_mm", "centroid_y_mm",
                "effective_focal_length_mm", "focal_position_mm", "opd_rms_mm",
            ) for goal in problem.goals)
        )
        # Cache only if every varied quantity is downstream of the stop.
        # Consequently no trial can change the launch, aim, or any face in
        # this prefix. The cache is never shared with verification or other solves.
        stop = next(i for i, s in enumerate(problem.spec.surfaces) if s.stop)
        self.cacheable = not self.full and count * 8 * 8 <= 96 * 1024**2 and all(
            v["surface"] > stop or (v["surface"] == stop and v["vary"] == "thickness")
            for v in self.variables
        ) and (self.constraint is None or self.constraint["surface"] > stop)
        # The fixed-launch tangent kernel omits changes in pupil diameter
        # and in the primary marginal ray's intersection at the stop.
        if problem.spec.image_fno is not None or (
            problem.spec.aiming == "iterative" and problem.spec.aiming_reference == "marginal"
        ):
            self.enabled = self.cacheable = False

    def directions(self, trace):
        waves = trace.system.wavelengths_nm
        try:
            if self.dispersive:
                seeds = [variations(trace, self.variables, wave) for wave in waves]
            else:
                seeds = [variations(trace, self.variables, waves[0])] * len(waves)
            if not seeds[0] or (self.dispersive and any(
                not math.isfinite(scale) for rows in seeds for _, _, scale in rows
            )):
                return None
            changes = Directions(trace, seeds, self.constraint)
            if self.posed:
                changes.frames, changes.motion = frame_motion(trace, self.variables)
            return changes
        except (ValueError, ArithmeticError):
            return None

    def bundle(self, trace, i, field, power, changes, start=0, count=None):
        size = trace.rays if count is None else count
        points = None if self.samples is None else self.samples[start:start + size]
        key = i, tuple(field)
        saved = self.cache.get(key) if count is None else None
        save = count is None and self.cacheable and saved is None
        try:
            data = native.surface_bundle(
                trace.tables[i], trace.launch, trace.distance, trace.pupil, power, field,
                trace.stop_index, trace.iterative, trace.a2, trace.mirror, trace.throughput,
                size, self.batch, workers(), changes.seeds[i], points, saved, save, start, trace.rays, _GROUP_SIZE,
                changes.dependent, [] if changes.dc is None else changes.dc.tolist(),
                self.full, self.vignette, changes.frames,
                None if changes.motion is None else changes.motion.reshape(len(changes.frames), -1),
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
        return rays, slopes.reshape(len(changes), size, -1)

    def oversized(self, trace):
        return trace.rays * len(trace.powers) * len(self.variables) > self.capacity()

    def capacity(self):
        # The native per-call dimension guard is independent of the solve budget.
        width = 7 if self.full else 3
        return min(_MAX_TANGENTS * 3, self.workspace_bytes // 8) // width

    def blocks(self, trace, field, changes, bundles, slopes, index):
        """Replay oversized fields in ray windows, preserving global launch IDs."""
        for i in bundles if index is None else [index]:
            if i in slopes:
                yield bundles[i], np.ascontiguousarray(slopes[i][:, :, :3])
                continue
            size = max(1, self.capacity() // len(changes))
            for start in range(0, trace.rays, size):
                data = self.bundle(trace, i, field, trace.powers[i], changes, start, min(size, trace.rays - start))
                if data is None:
                    yield None
                    return
                rows, tangent = data
                if self.vignette and not np.array_equal(rows[:, 8], bundles[i][start:start+size, 8]):
                    yield None
                    return
                yield rows, np.ascontiguousarray(tangent[:, :, :3])
                del data, rows, tangent

    def reduce(self, trace, field, changes, bundles, slopes, index, rays, name, value, target):
        """Return JᵀJ and Jᵀr for one objective, before its scalar weight."""
        w = rays[:, 5]
        power = w.sum()
        center = tuple((w / power) @ rays[:, :2])
        mean = np.zeros((len(changes), 3))
        for block in self.blocks(trace, field, changes, bundles, slopes, index):
            if block is None:
                return None
            mean += native.surface_reduce(*block, center, power, None, False, workers())
            del block
        mean /= power
        if name.startswith("centroid"):
            row = mean[:, int(name == "centroid_y_mm")]
        else:
            if target and value <= 1e-15:
                return None
            gram = target == 0
            total = np.zeros((len(changes), len(changes) + 1 if gram else 1))
            for block in self.blocks(trace, field, changes, bundles, slopes, index):
                if block is None:
                    return None
                total += native.surface_reduce(*block, center, power, mean, gram, workers())
                del block
            if gram:
                return total[:, :-1], total[:, -1]
            row = total[:, 0] / value
        return np.outer(row, row), row * (value - target)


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
