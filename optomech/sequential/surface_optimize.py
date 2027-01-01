"""Bounded least squares for sequential interface tables using the native ray kernel."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .._native import native
from ..scene.values import SceneError, _check_keys, _is_number
from .design import PreparedPrescription, normalize_fields
from .exchange.model import Face, System
from .path_derivatives import opd_columns
from .surface_apertures import fit_apertures, validate_apertures
from .surface_derivatives import SurfaceDerivatives, spot_columns
from .surface_paraxial import focal as _focal
from .surface_paraxial import paraxial as _paraxial
from .surface_pupil import pupil_boundaries, pupil_samples, validate_pupil
from .surfaces import SurfaceTrace

_FOCAL = {"effective_focal_length_mm", "focal_position_mm"}
_SPOT = {"rms_radius_mm", "polychromatic_rms_mm", "opd_rms_mm"}
_POSE = {
    **{f"decenter_{a}_mm": ("decenter_mm", i) for i, a in enumerate("xy")},
    **{f"tilt_{a}_deg": ("tilt_deg", i) for i, a in enumerate("xyz")},
}
_VARIABLE = {"surface", "vary", "bounds"}
_DEFAULT = [{"measure": "polychromatic_rms_mm"}]


def _keys(row, allowed, required, name):
    if not isinstance(row, dict) or not all(isinstance(k, str) for k in row):
        raise SceneError(f"{name} must be a mapping with string keys")
    _check_keys(row, allowed, required, name)


def _parameter(face: Face, key: str, value: float | None = None) -> float:
    """Read or assign the physical value, keeping the serialized surface schema."""
    if key == "curvature":
        if value is not None:
            face.radius = 1 / value if value else math.inf
        return 1 / face.radius
    if key in _POSE:
        attr, i = _POSE[key]
        items = list(getattr(face, attr))
        if value is not None:
            items[i] = value
            setattr(face, attr, items)
        return items[i]
    if re.fullmatch(r"a(?:[468]|[1-9][02468])", key):
        i = int(key[1:]) // 2 - 2
        if value is not None:
            face.asphere.extend([0.0] * (i + 1 - len(face.asphere)))
            face.asphere[i] = value
        return face.asphere[i] if i < len(face.asphere) else 0.0
    if key not in {"radius", "thickness", "conic", "a2", "material", "abbe"}:
        raise SceneError(f"unknown surface variable {key!r}")
    if value is not None:
        setattr(face, key, value)
    return getattr(face, key)


def _bounded(key, value, lo, hi):
    # A serialized radius can round one representable curvature step past
    # the original bound. Do not relax bounds for physically different values.
    if key == "curvature":
        if value == math.nextafter(lo, -math.inf):
            return lo
        if value == math.nextafter(hi, math.inf):
            return hi
    return value


def validate(system: System) -> None:
    """Check the optimization plan without preparing or tracing another System."""
    plan = system.optimize
    if plan is None:
        return
    _keys(
        plan,
        {"variables", "objectives", "max_iterations", "focal_constraint", "min_power_fraction",
         "pupil", "min_ray_fraction", "vignetting_penalty_mm", "verification_rays", "min_clearance_mm", "jacobian",
         "adaptive_apertures"},
        {"variables"},
        "optimize",
    )
    steps, floor = plan.get("max_iterations", 30), plan.get("min_power_fraction", 0.0)
    if type(steps) is not int or not 1 <= steps <= 500:
        raise SceneError("optimize.max_iterations must be an integer from 1 to 500")
    if not _is_number(floor) or not 0 <= floor <= 1:
        raise SceneError("optimize.min_power_fraction must be in [0, 1]")
    margin = plan.get("min_clearance_mm", 0.0)
    if not _is_number(margin) or margin < 0:
        raise SceneError("min_clearance_mm must be finite and nonnegative")
    if plan.get("jacobian", "auto") not in ("auto", "finite-difference"):
        raise SceneError("jacobian must be auto or finite-difference")
    validate_pupil(plan)
    if "adaptive_apertures" in plan:
        validate_apertures(system, plan["adaptive_apertures"])
        if "pupil" in plan or plan.get("min_ray_fraction", 1.0) != 1:
            raise SceneError("adaptive apertures require an unvignetted full disk")
    fraction = plan.get("min_ray_fraction", 1.0)
    if not _is_number(fraction) or not 0 < fraction <= 1:
        raise SceneError("min_ray_fraction must be in (0, 1]")
    if fraction < 1 and not floor:
        raise SceneError("vignetting requires positive min_power_fraction")
    penalty = plan.get("vignetting_penalty_mm", 1.0)
    if not _is_number(penalty) or penalty <= 0:
        raise SceneError("vignetting_penalty_mm must be positive")
    if "verification_rays" in plan:
        rays = plan["verification_rays"]
        if type(rays) is not int or not 2 <= rays <= 5_000_000:
            raise SceneError("verification_rays must be an integer in [2, 5000000]")
    variables = plan["variables"]
    goals = plan.get("objectives", _DEFAULT)
    if not all(isinstance(rows, list) and rows for rows in (variables, goals)):
        raise SceneError("optimize variables and objectives must be nonempty lists")
    seen = set()
    poses = any(s.transformed or s.coordinate_break for s in system.surfaces)
    constraint = plan.get("focal_constraint")
    if "focal_constraint" in plan:
        if not isinstance(constraint, dict):
            raise SceneError("focal_constraint must be a mapping")
        keys = _VARIABLE | {"measure", "target", "wavelength_nm"}
        _keys(constraint, keys, keys, "focal_constraint")
        if (
            constraint["measure"] not in tuple(_FOCAL)
            or constraint["vary"] not in ("radius", "curvature")
            or not _is_number(constraint["target"])
            or not _is_number(constraint["wavelength_nm"])
            or constraint["wavelength_nm"] not in system.wavelengths_nm
        ):
            raise SceneError(
                "focal_constraint requires a focal measure, target, wavelength and dependent radius or curvature"
            )
    for row in variables + ([constraint] if constraint else []):
        if row is not constraint:
            _keys(row, _VARIABLE, _VARIABLE, "surface variable")
        i, key, bounds = row["surface"], row["vary"], row["bounds"]
        if type(i) is not int or not 0 <= i < len(system.surfaces) or not isinstance(key, str):
            raise SceneError("each surface variable needs a surface number and a vary name")
        face = system.surfaces[i]
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or not all(_is_number(v) for v in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise SceneError(f"surface {i}: expected increasing finite bounds for {key}")
        lo, hi = bounds
        slot = i, "radius" if key == "curvature" else key
        if slot in seen:
            raise SceneError(f"surface {i}: duplicate variable {key}")
        seen.add(slot)
        if (
            i == 0
            and key != "thickness"
            or i == len(system.surfaces) - 1
            and key not in _POSE
            or face.coordinate_break
            and key not in _POSE
            and key != "thickness"
        ):
            raise SceneError(f"surface {i}: cannot vary {key} on this surface")
        if key == "radius" and lo <= 0 <= hi:
            raise SceneError("radius bounds must exclude zero, use curvature for a plane")
        if (key in ("material", "abbe") or i == 0) and lo <= 0:
            raise SceneError(f"surface {i}: {key} requires positive bounds")
        if key == "material" and face.abbe is not None and lo <= 1:
            raise SceneError("model glass index bounds must exceed one")
        initial = _parameter(face, key)
        if key.startswith("a") and key != "abbe" and face.semi_diameter is None:
            raise SceneError(f"surface {i}: asphere optimization requires semi_diameter")
        if row is not constraint and (not _is_number(initial) or not lo <= _bounded(key, initial, lo, hi) <= hi):
            raise SceneError(f"surface {i}: {key} needs a numeric starting value within bounds")
        poses |= key in _POSE
    limited = 0
    for goal in goals:
        _keys(
            goal,
            {"measure", "target", "weight", "wavelength_nm", "tolerance_mm", "field_index"},
            {"measure"},
            "objective",
        )
        name, target, weight = goal["measure"], goal.get("target", 0.0), goal.get("weight", 1.0)
        if not isinstance(name, str) or name not in _FOCAL | _SPOT | {"centroid_x_mm", "centroid_y_mm"}:
            raise SceneError(f"unknown surface objective {name!r}")
        if not _is_number(target) or (name in _SPOT and target < 0) or not _is_number(weight) or weight <= 0:
            raise SceneError("objectives need finite targets, nonnegative spot sizes and positive weights")
        if "field_index" in goal and (type(goal["field_index"]) is not int or goal["field_index"] < 0):
            raise SceneError("expected a zero-based field_index")
        if "wavelength_nm" in goal:
            wave = goal["wavelength_nm"]
            if (
                name == "polychromatic_rms_mm"
                or not _is_number(wave)
                or not any(w == wave and a for w, a in zip(system.wavelengths_nm, system.wavelength_weights))
            ):
                raise SceneError("select an active wavelength only for a monochromatic objective")
        if "tolerance_mm" in goal:
            limited += 1
            tol = goal["tolerance_mm"]
            limits = tol if isinstance(tol, list) else [tol]
            if not limits or not all(_is_number(v) and v > 0 for v in limits):
                raise SceneError("expected positive tolerance_mm")
    if limited not in (0, len(goals)):
        raise SceneError("supply tolerance_mm for every objective or none")
    if poses and (constraint or any(g["measure"] in _FOCAL for g in goals)):
        raise SceneError("paraxial focal measures require centered surfaces without coordinate changes")


def _constrain(spec, constraint):
    i, key, wave = constraint["surface"], constraint["vary"], constraint["wavelength_nm"]
    name, target = constraint["measure"], constraint["target"]
    h, u, dh, du = _paraxial(spec, wave, i)
    if name == "effective_focal_length_mm":
        h, dh = 1.0, 0.0
    # (h + c*dh) + target * (u + c*du) = 0.
    if not dh + target * du:
        raise SceneError("singular focal_constraint, choose a powered dependent interface")
    c = -(h + target * u) / (dh + target * du)
    lo, hi = constraint["bounds"]
    if not c and key == "radius":
        raise SceneError("focal_constraint needs a plane, use curvature")
    value = _bounded(key, c if key == "curvature" else 1 / c, lo, hi)
    if not lo <= value <= hi:
        raise SceneError("infeasible focal_constraint outside bounds")
    face = spec.surfaces[i]
    _parameter(face, key, value)
    actual = _focal(spec, name, wave)
    if not math.isclose(actual, target, rel_tol=1e-10, abs_tol=1e-10):
        raise SceneError("ill-conditioned focal_constraint")
    return dict(**constraint, value=actual, error_mm=actual - target, radius_mm=face.radius if c else None, curvature=c)


def _check_glass(spec, margin=0.0):
    """Certify centered material boundaries over their common declared apertures."""
    from .._native import native

    limiting = None
    unchecked = []
    direction = 1
    previous = None
    gap = 0.0
    for i, face in enumerate(spec.surfaces[1:-1], 1):
        r = face.semi_diameter
        if r and (1 + face.conic) * (r / face.radius) ** 2 > 1 + 1e-13:
            raise SceneError(f"surface {i}: conic ends inside its clear aperture")
        # A stop in air is not a lens boundary. Accumulate its thickness
        # without letting it hide a crossing between the surrounding lenses.
        if face.mirror or face.coordinate_break:
            unchecked.append(i)
            previous = None
            if face.mirror:
                direction *= -1
        elif face.material is not None or spec.surfaces[i - 1].material is not None:
            if previous is not None:
                j, first = previous
                if not first.semi_diameter or not r or first.transformed or face.transformed:
                    unchecked.append(i)
                else:
                    radius = min(first.semi_diameter, r)
                    required = margin if first.material is None else 0.0
                    # Leave arithmetic headroom for edge contact and serialization.
                    guard = 64 * math.ulp(max(1.0, abs(gap), radius))
                    left, right = (first, face) if direction > 0 else (face, first)
                    try:
                        lower = native.profile_clearance(
                            direction * gap - required - guard, radius,
                            1 / left.radius, left.conic, left.asphere,
                            1 / right.radius, right.conic, right.asphere, right.a2 - left.a2,
                        )
                    except ValueError as exc:
                        raise SceneError(f"surfaces {j} and {i}: {exc}") from None
                    if not math.isfinite(lower) or lower <= 0:
                        medium = "glass" if first.material is not None else "air"
                        raise SceneError(
                            f"surfaces {j} and {i}: {medium} interfaces intersect or clearance "
                            f"cannot be certified within radius {radius:g} mm"
                        )
                    lower += required + guard
                    if limiting is None or lower < limiting["lower_bound_mm"]:
                        limiting = dict(surfaces=[j, i], lower_bound_mm=lower, aperture_radius_mm=radius)
            previous = i, face
            gap = 0.0
        gap += face.thickness
    if unchecked and margin:
        raise SceneError(f"min_clearance_mm cannot be verified at surfaces {unchecked}")
    return dict(limiting=limiting, unchecked_surfaces=unchecked, min_clearance_mm=margin)


def _spread(trace, i, rays, measure, mask=None, *, custom=False):
    """Signed per-ray residuals retain the derivative through perfect focus."""
    # Keep one residual slot per launch, even when clipping changes the mask.
    # Rejected rays carry no usable coordinates, OPL or power.
    if mask is not None:
        rays = rays[mask]
    w = rays[:, 5] / rays[:, 5].sum()
    if measure == "opd_rms_mm":
        from .surface_imaging import reference_sphere

        # An annulus or arbitrary point set need not contain the chief.
        # Never let an arbitrary first survivor define the image centre.
        origin = w @ rays[:, :2] if custom or mask is not None else None
        opd, _, _ = reference_sphere(trace, i, rays, origin=origin)
        residual = np.sqrt(w) * (opd - w @ opd)
    else:
        xy = rays[:, :2]
        center = w @ xy
        if measure.startswith("centroid"):
            return float(center[1 if measure == "centroid_y_mm" else 0]), None
        residual = (np.sqrt(w[:, None]) * (xy - center)).ravel()
    if mask is not None:
        width = residual.size // len(rays)
        full = np.zeros((len(mask), width))
        full[mask] = residual.reshape(-1, width)
        residual = full.ravel()
    return float(np.linalg.norm(residual)), residual


@dataclass
class _Trial:
    system: System
    residual: np.ndarray
    objectives: list[dict]
    rms_mm: float
    constraint: dict | None
    transmission: float
    clearance: dict
    throughput: list[dict]
    masks: tuple[bytes, ...]
    columns: np.ndarray | None = None
    normal: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def merit(self):
        return float(self.residual @ self.residual)

    def met(self):
        return all("tolerance_mm" in g and abs(g["value"] - g["target"]) <= g["tolerance_mm"] for g in self.objectives)


class _Problem:
    def __init__(self, prepared, batch_size, fields_deg, *, verify=False, stream=False):
        self.stream = stream
        # Keep large custom point sets outside per-trial geometry copies.
        if type(batch_size) is not int or batch_size < 1:
            raise SceneError("batch_size must be a positive integer")
        # The observer may still hold the prepared input. Snapshot anything
        # that determines the fixed prefix before the first callback.
        self.plan = deepcopy(prepared.spec.optimize)
        self.spec = deepcopy(replace(prepared.spec, optimize=None))
        self.rays = prepared.rays
        self.batch = batch_size
        if verify:
            self.rays = self.plan["verification_rays"]
        self.fraction = self.plan.get("min_ray_fraction", 1.0)
        self.vignette = self.fraction < 1
        self.last_failure = None
        self.goals = self.plan.get("objectives", _DEFAULT)
        self.variables = self.plan["variables"]
        self.fields = normalize_fields(self.spec.fields_deg if fields_deg is None else fields_deg)
        self.weights = self.spec.field_weights if fields_deg is None else [1.0] * len(self.fields)
        self.lo, self.hi = np.array([row["bounds"] for row in self.variables], dtype=float).T
        self.initial = np.array([
            _bounded(v["vary"], _parameter(self.spec.surfaces[v["surface"]], v["vary"]), *v["bounds"])
            for v in self.variables
        ])
        self.evaluations = 0
        self.rejected = 0
        for goal in self.goals:
            tol = goal.get("tolerance_mm")
            if isinstance(tol, list) and len(tol) != len(self.fields):
                raise SceneError("supply tolerance_mm in the order of the traced fields")
            if "field_index" in goal and (
                goal["field_index"] >= len(self.fields) or not self.weights[goal["field_index"]]
            ):
                raise SceneError("field_index must select an active traced field")
        count = self.rays * len(self.fields) * len(self.spec.wavelengths_nm)
        if self.rays < 2 or count > 5_000_000:
            raise SceneError("optimization needs at least two rays per pupil and at most 5000000 in total")
        try:
            self.workspace_bytes, model_bytes = native.ordered_memory()
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        # Budget for the dense fallback even when the normal equations can
        # usually be streamed. Zero-target spots have two rows per launch.
        colors = len(self.spec.wavelengths_nm)
        rows = len(self.fields) * colors if self.vignette else 0
        for goal in self.goals:
            fields = 1 if "field_index" in goal else len(self.fields)
            waves = 1 if "wavelength_nm" in goal else colors
            measure = goal["measure"]
            if measure in _SPOT and not goal.get("target", 0):
                rows += fields * waves * self.rays * (1 if measure == "opd_rms_mm" else 2)
            else:
                rows += fields * (1 if measure == "polychromatic_rms_mm" else waves)
        self.can_linearize = rows * (len(self.variables) + 1) * 8 <= model_bytes
        if rows * 8 > model_bytes or (not verify and not self.can_linearize):
            raise SceneError("optimization Jacobian is too large, reduce ray count, variables or objectives "
                             "or increase OPTOMECH_JACOBIAN_MIB")

        self.samples = pupil_samples(self.plan, self.rays)
        self.derivatives = SurfaceDerivatives(self, count)
        self.apertures = None if verify else self.plan.get("adaptive_apertures")
        if verify or self.apertures:
            self.derivatives.cacheable = False

    def values(self, x):
        values = np.clip(self.lo + (self.hi - self.lo) * x, self.lo, self.hi)
        return np.where(x == 1, self.hi, np.where(x == 0, self.lo, values))

    def evaluate(self, x, *, derivatives=True):
        self.evaluations += 1
        spec = deepcopy(self.spec)
        for row, value in zip(self.variables, self.values(x), strict=True):
            _parameter(spec.surfaces[row["surface"]], row["vary"], float(value))
        constraint = _constrain(spec, self.plan["focal_constraint"]) if "focal_constraint" in self.plan else None
        if self.apertures:
            fit_apertures(spec, self.apertures, self.rays, self.fields)
        clearance = _check_glass(spec, self.plan.get("min_clearance_mm", 0.0))
        # Keep the reference sphere continuous when a pose passes through zero.
        trace = SurfaceTrace(spec, self.rays, force_frames=self.derivatives.posed)
        changes = self.derivatives.directions(trace) if derivatives and self.derivatives.enabled else None
        focal_only = self.derivatives.focal_only
        deferred = bool(changes) and not focal_only and self.derivatives.oversized(trace)
        if deferred and not self.stream:
            # Explicit dense diagnostics keep their numerical fallback.
            changes = None
        if changes and self.stream:
            hessian = np.zeros((len(changes), len(changes)))
            gradient = np.zeros(len(changes))
        columns = []
        parts, scores, throughput, masks = [], [], [], []
        variance, transmission = 0.0, 1.0
        for j, (field, weight) in enumerate(zip(self.fields, self.weights, strict=True)):
            if not weight:
                continue
            a = weight / sum(self.weights)
            bundles = {}
            slopes = {}
            active = {}
            for i, power in enumerate(trace.powers):
                if not power:
                    continue
                data = None
                if changes and not deferred and not focal_only:
                    data = self.derivatives.bundle(trace, i, field, power, changes)
                if data is None:
                    # Oversized fields need the nominal centroid before replay.
                    # Otherwise retry failed tangents with full diagnostics.
                    if not deferred and not focal_only:
                        changes = None
                    block = trace.run(i, field, self.batch, detailed=True, samples=self.samples)
                    rays = block[-1]
                    hits, clipped, missed, tir, received = block[:5]
                else:
                    rays, slopes[i] = data
                    del data
                    clipped = int(np.count_nonzero(rays[:, 8])) if self.vignette else 0
                    hits, missed, tir = self.rays - clipped, 0, 0
                    received = float(rays[:, 5].sum())
                if self.vignette:
                    if missed or tir or hits + clipped != self.rays:
                        raise SceneError("only aperture clipping is allowed during vignetted optimization")
                    if hits < 2 or hits / self.rays < self.fraction:
                        raise SceneError("transmission below optimize.min_ray_fraction or fewer than two hits")
                    mask = rays[:, 8] == 0
                    if np.any(rays[mask, 5] <= 0):
                        raise SceneError("detected rays must have positive power")
                    active[i] = mask
                    masks.append(np.packbits(mask).tobytes())
                    # Penalize lost area with a separate, fixed-length term.
                    loss = self.plan.get("vignetting_penalty_mm", 1.0)
                    parts.append(np.array([loss * math.sqrt(a * power * clipped / self.rays)]))
                    if changes and not self.stream:
                        columns.append(np.zeros((1, len(changes))))
                elif hits != self.rays or np.any(rays[:, 5] <= 0):
                    raise SceneError(
                        "optimization requires an unvignetted pupil with positive power on every weighted ray"
                    )
                transmission = min(transmission, received / power)
                if transmission + 1e-14 < self.plan.get("min_power_fraction", 0.0):
                    raise SceneError("transmission below optimize.min_power_fraction")
                throughput.append(dict(field_index=j, wavelength_nm=spec.wavelengths_nm[i], hits=hits,
                                       clipped=clipped, ray_fraction=hits / self.rays, power_fraction=received / power))
                bundles[i] = rays
            combined = np.concatenate(list(bundles.values()))
            mask_all = np.concatenate(list(active.values())) if active else None
            rms, spot = _spread(trace, None, combined, "polychromatic_rms_mm", mask_all)
            variance += a * rms**2
            for goal in self.goals:
                if goal.get("field_index", j) != j:
                    continue
                name = goal["measure"]
                target, importance = goal.get("target", 0.0), goal.get("weight", 1.0)
                poly = name == "polychromatic_rms_mm"
                selected = (
                    [None]
                    if poly
                    else [
                        i
                        for i in bundles
                        if spec.wavelengths_nm[i] == goal.get("wavelength_nm", spec.wavelengths_nm[i])
                    ]
                )
                for index in selected:
                    wave = spec.wavelengths_nm[index] if index is not None else None
                    if index is None:
                        value, signed = rms, spot
                    elif name in _FOCAL:
                        value, signed = _focal(spec, name, wave), None
                    else:
                        value, signed = _spread(trace, index, bundles[index], name, active.get(index),
                                                custom=self.samples is not None)
                    scale = importance * a
                    if index is not None and "wavelength_nm" not in goal:
                        scale *= trace.powers[index]
                    error = signed if signed is not None and target == 0 else np.array([value - target])
                    parts.append(math.sqrt(scale) * error)
                    if changes and name == "opd_rms_mm":
                        mask = active.get(index)
                        rays, tangent = bundles[index], slopes[index]
                        if mask is not None:
                            rays, tangent = rays[mask], tangent[:, mask]
                        jac = opd_columns(trace, index, changes, rays, tangent, self.samples is not None or mask is not None)
                        if jac is None or not np.isfinite(jac).all() or (target and value <= 1e-15):
                            changes = None
                        else:
                            if target:
                                residual = signed if mask is None else signed[mask]
                                jac = (residual @ jac / value)[None, :]
                            elif mask is not None:
                                padded = np.zeros((len(mask), len(changes)))
                                padded[mask] = jac
                                jac = padded
                            if self.stream:
                                hessian += scale * (jac.T @ jac)
                                gradient += scale * (jac.T @ error)
                            else:
                                columns.append(math.sqrt(scale) * jac)
                    elif changes and name in _FOCAL:
                        row_derivative = changes.focal(trace, index, name)
                        if row_derivative is None or not np.isfinite(row_derivative).all():
                            changes = None
                        elif self.stream:
                            hessian += scale * np.outer(row_derivative, row_derivative)
                            gradient += scale * (value - target) * row_derivative
                        else:
                            columns.append(math.sqrt(scale) * row_derivative[None, :])
                    elif changes and self.stream:
                        normal = self.derivatives.reduce(
                            trace, field, changes, bundles, slopes, index,
                            combined if poly else bundles[index], name, value, target,
                        )
                        if normal is None:
                            changes = None
                        else:
                            hessian += scale * normal[0]
                            gradient += scale * normal[1]
                    elif changes:
                        source = combined if poly else bundles[index]
                        tangent = np.concatenate(list(slopes.values()), axis=1) if poly else slopes[index]
                        jac = spot_columns(source, tangent[:, :, :3], name, value, signed, target)
                        if jac is None or not np.isfinite(jac).all():
                            changes = None
                        else:
                            columns.append(math.sqrt(scale) * jac)
                    row = dict(
                        measure=name,
                        field_deg=list(field),
                        target=target,
                        weight=importance,
                        value=value,
                        wavelength_nm=wave,
                    )
                    if "tolerance_mm" in goal:
                        tol = goal["tolerance_mm"]
                        row["tolerance_mm"] = tol[j] if isinstance(tol, list) else tol
                    scores.append(row)
        residual = np.concatenate(parts)
        if not np.isfinite(residual).all() or not math.isfinite(float(residual @ residual)):
            raise SceneError("nonfinite merit in surface optimization")
        normal = None
        if changes and self.stream and np.isfinite(hessian).all() and np.isfinite(gradient).all():
            normal = hessian, gradient
        jacobian = (columns[0] if len(columns) == 1 else np.concatenate(columns)) if changes and columns else None
        return _Trial(spec, residual, scores, math.sqrt(variance), constraint, transmission, clearance,
                      throughput, tuple(masks), jacobian, normal)

    def attempt(self, x, *, derivatives=True):
        try:
            return self.evaluate(x, derivatives=derivatives)
        except (SceneError, ArithmeticError) as exc:
            self.last_failure = str(exc)
            self.rejected += 1
            return None

    def normal_equations(self, x, current):
        if current.normal is not None:
            self.derivatives.analytical += 1
            return current.normal
        jac = self.jacobian(x, current)
        return jac.T @ jac, jac.T @ current.residual

    def jacobian(self, x, current):
        if current.columns is not None:
            self.derivatives.analytical += 1
            return current.columns
        self.derivatives.numerical += 1
        jac = np.empty((len(current.residual), len(x)))
        for j in range(len(x)):
            # Use symmetric differences in scaled coordinates, falling back to
            # a one-sided derivative at a box bound or a physical boundary.
            for step in (1e-5, 1e-7, 1e-9):
                sides = []
                for sign in (-1, 1):
                    z = x.copy()
                    z[j] += sign * step
                    trial = self.attempt(z, derivatives=False) if 0 <= z[j] <= 1 else None
                    # A mask change is discontinuous. Shrink or use the
                    # unchanged side rather than differentiating a lost ray.
                    if trial is not None and trial.masks != current.masks:
                        trial = None
                    sides.append((z[j], trial.residual) if trial else (x[j], current.residual))
                (l, low), (h, high) = sides
                if h > l:
                    jac[:, j] = (high - low) / (h - l)
                    break
            else:
                raise SceneError(f"no valid perturbation of surface variable {j + 1}")
        return jac


def _step(hessian, gradient, damping, lower, upper, projected):
    """Solve a damped quadratic in the box, releasing bounds that oppose descent."""
    diagonal = np.maximum(np.diag(hessian), 1e-16)
    matrix = hessian + damping * np.diag(diagonal)
    step = np.zeros_like(gradient)
    fixed = np.zeros(len(step), dtype=bool)
    for _ in range(4 * len(step) + 2):
        free = ~fixed
        rhs = -gradient[free] - matrix[free][:, fixed] @ step[fixed]
        trial = step.copy()
        trial[free] = np.linalg.lstsq(matrix[free][:, free], rhs, rcond=None)[0]
        if projected:
            return np.clip(trial, lower, upper)
        outside = (trial < lower) | (trial > upper)
        if np.any(outside):
            # Stop at the first encountered bound, then optimize the remaining axes.
            bound = np.clip(trial, lower, upper)
            indices = np.flatnonzero(outside)
            fraction = (bound[outside] - step[outside]) / (trial[outside] - step[outside])
            first = int(np.argmin(fraction))
            j = indices[first]
            step += fraction[first] * (trial - step)
            step[j] = bound[j]
            fixed[j] = True
            continue
        step = trial
        slope = matrix @ step + gradient
        violation = np.where(fixed, np.where(step == lower, -slope, slope), 0.0)
        if violation.max() <= 1e-12 * np.max(np.abs(gradient)):
            break
        fixed[violation.argmax()] = False
    return np.clip(step, lower, upper)


def _stationarity(x, hessian, gradient, merit):
    """Project out downhill directions blocked by the box, in sensitivity units."""
    projected = np.where(((x == 0) & (gradient > 0)) | ((x == 1) & (gradient < 0)), 0.0, gradient)
    scale = np.sqrt(np.maximum(np.diag(hessian), 1e-24))
    norm = float(np.max(np.abs(projected) / scale))
    return scale, norm, 1e-10 * max(1.0, math.sqrt(merit))


def _verify(problem, x, check_stationarity):
    """Check both dense pupils at the same physical design, without prefix reuse."""
    def score(label, derivatives=False):
        try:
            trial = problem.evaluate(x, derivatives=derivatives)
        except SceneError as exc:
            raise SceneError(f"{label} pupil verification failed: {exc}") from None
        result = dict(rays=problem.rays, rms_mm=trial.rms_mm, merit=trial.merit,
                      throughput=trial.throughput, objectives=trial.objectives)
        if "tolerance_mm" in problem.goals[0]:
            result["target_met"] = trial.met()
        if derivatives:
            hessian, gradient = problem.normal_equations(x, trial)
            _, norm, threshold = _stationarity(x, hessian, gradient, trial.merit)
            result.update(projected_gradient_norm=norm, stationarity_threshold=threshold,
                          stationary=bool(norm <= threshold and np.all(np.diag(hessian) > 0)))
        return result, trial.system

    requested, system = score("requested", check_stationarity and problem.can_linearize)
    problem.samples = pupil_samples(problem.plan, problem.rays, verify=True)
    independent, _ = score("independent")
    # Preserve the original rotated verification metrics and expose the exact
    # requested trace separately. Both must satisfy any specified tolerance.
    report = dict(independent, requested=requested)
    if "target_met" in independent:
        report["independent_target_met"] = independent["target_met"]
        report["target_met"] = independent["target_met"] and requested["target_met"]
    if not problem.vignette:
        # Boundary probes are feasibility tests only. Never add them to the
        # objective or use their hit fraction to estimate transmitted power.
        rim = pupil_boundaries(problem.plan)
        trace = SurfaceTrace(system, len(rim), force_frames=problem.derivatives.posed)
        for j, (field, weight) in enumerate(zip(problem.fields, problem.weights, strict=True)):
            if not weight:
                continue
            for i, power in enumerate(trace.powers):
                if not power:
                    continue
                rays = trace.sample(i, field, rim)
                if np.any(rays[:, 8] != 0) or not np.all(rays[:, 5] > 0):
                    raise SceneError(f"pupil boundary verification failed at field {j}, "
                                     f"{trace.system.wavelengths_nm[i]} nm")
        report["boundary_rays_per_channel"] = len(rim)
    return report


def solve(
    prepared: PreparedPrescription, batch_size: int, fields_deg=None, strategy: str = "active-set", callback=None
) -> tuple[System, dict]:
    """Rebuild the physical tables at each trial, leaving the prepared input unchanged."""
    if not isinstance(prepared.spec, System) or prepared.spec.optimize is None:
        raise SceneError("surface optimization requires an optimize block with bounded variables")
    strategy = {"v": "active-set", "classic": "projected"}.get(strategy, strategy)
    if strategy not in ("active-set", "projected", "trust-region"):
        raise SceneError("expected sequential strategy active-set, projected or trust-region")
    validate(prepared.spec)
    problem = _Problem(prepared, batch_size, fields_deg, stream=True)
    x = (problem.initial - problem.lo) / (problem.hi - problem.lo)
    if "verification_rays" in problem.plan and problem.plan["verification_rays"] <= problem.rays:
        raise SceneError("verification_rays must exceed the optimization ray count")
    # Snapshot verification inputs before a callback can change the prepared prescription.
    verification = (_Problem(prepared, batch_size, fields_deg, verify=True, stream=True)
                    if "verification_rays" in problem.plan else None)
    current = problem.evaluate(x)
    initial_merit, initial_rms = current.merit, current.rms_mm
    iterations = 0
    damping = 1e-4
    trust = strategy == "trust-region"
    radius = 0.25 if trust else 1.0
    stop = "iteration_limit"
    def emit(event, **details):
        if callback is not None:
            callback(dict(event=event, iteration=iterations, evaluations=problem.evaluations, rejected=problem.rejected,
                          merit=current.merit, values=problem.values(x).tolist(), damping=damping,
                          min_power_fraction=current.transmission, clearance=current.clearance, **details))

    emit("initial")
    while iterations < problem.plan.get("max_iterations", 30) and not current.met():
        hessian, gradient = problem.normal_equations(x, current)
        # Normalize each component by its residual sensitivity, including small
        # asphere terms whose change in merit can be much less than one mm².
        scale, gradient_norm, threshold = _stationarity(x, hessian, gradient, current.merit)
        if callback is not None:
            emit("linearization", column_norms=np.sqrt(np.diag(hessian)).tolist(),
                 projected_gradient_norm=gradient_norm, stationarity_threshold=threshold)
        if gradient_norm <= threshold:
            stop = "stationary" if np.all(np.diag(hessian) > 0) else "unobservable"
            break
        # Box normalization alone leaves high-order asphere columns many
        # orders weaker than focus. In the normal equations their relative
        # magnitude is squared and lstsq can discard an entire direction.
        # Solve for scale * step so the active-set tests use the same
        # sensitivity units as the stationarity check.
        model = hessian / scale[:, None] / scale
        slope = gradient / scale
        iterations += 1
        for attempt in range(1, 17):
            lower, upper = np.maximum(-x, -radius), np.minimum(1 - x, radius)
            lo, hi = lower * scale, upper * scale
            delta = _step(model, slope, damping, lo, hi, strategy == "projected")
            # Preserve exact bound contact across the scale round trip.
            step = np.where(delta == lo, lower, np.where(delta == hi, upper, delta / scale))
            prediction = -float(step @ (2 * gradient + hessian @ step))
            if prediction > 0:
                candidate = np.clip(x + step, 0.0, 1.0)
                trial = problem.attempt(candidate)
                if trial is not None and trial.merit < current.merit:
                    agreement = (current.merit - trial.merit) / prediction
                    x, current = candidate, trial
                    emit("accepted", attempt=attempt, predicted_reduction=prediction, agreement=agreement)
                    damping = max(1e-12, damping * (0.25 if agreement > 0.75 else 2 if agreement < 0.25 else 1))
                    if trust:
                        radius = min(1.0, radius * (2 if agreement > 0.75 else 0.5 if agreement < 0.25 else 1))
                    break
                emit("rejected", attempt=attempt, predicted_reduction=prediction,
                     reason=problem.last_failure if trial is None else "no merit decrease")
            else:
                emit("rejected", attempt=attempt, reason="no predicted decrease")
            damping *= 8
            if trust:
                radius *= 0.5
        else:
            stop = "stalled"
            break
    if current.met():
        stop = "target_met"
    solved = replace(current.system, optimize=deepcopy(problem.plan))
    variables = [
        dict(**v, initial=float(start), value=float(value))
        for v, start, value in zip(problem.variables, problem.initial, problem.values(x), strict=True)
    ]
    report = dict(
        strategy=strategy,
        stop=stop,
        converged=stop == "stationary",
        valid=True,
        feasible=True,
        iterations=iterations,
        evaluations=problem.evaluations,
        jacobians=dict(analytical=problem.derivatives.analytical, numerical=problem.derivatives.numerical),
        cached_bundles=problem.derivatives.reuses,
        rejected=problem.rejected,
        initial_merit=initial_merit,
        merit=current.merit,
        initial_rms_mm=initial_rms,
        rms_mm=current.rms_mm,
        min_power_fraction=current.transmission,
        variables=variables,
        objectives=current.objectives,
        throughput=current.throughput,
        clearance=current.clearance,
        pupil=dict(rays=problem.rays, **deepcopy(problem.plan.get("pupil", {}))),
    )
    if verification is not None:
        # Verify the actual solved apertures, never refit them to the verification rays.
        if problem.apertures:
            for i in problem.apertures["surfaces"]:
                verification.spec.surfaces[i].semi_diameter = solved.surfaces[i].semi_diameter
        report["verification"] = _verify(verification, x, stop == "stationary")
        if stop == "stationary" and not report["verification"]["requested"].get("stationary"):
            report["converged"] = False
            stop = report["stop"] = ("verification_not_stationary" if verification.can_linearize
                                     else "verification_stationarity_unchecked")
    if current.constraint:
        report["focal_constraint"] = current.constraint
    if "tolerance_mm" in problem.goals[0]:
        report["target_met"] = current.met() and report.get("verification", {}).get("target_met", True)
        if stop == "target_met" and not report["target_met"]:
            stop = report["stop"] = "verification_missed_target"
    emit("stop", stop=stop)
    return solved, report
