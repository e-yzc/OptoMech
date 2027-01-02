"""Evaluate sequential surface trials and their derivatives."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .._native import native
from ..scene.values import SceneError
from .design import normalize_fields
from .exchange.model import System
from .path_derivatives import opd_columns
from .surface_apertures import fit_apertures
from .surface_derivatives import SurfaceDerivatives, spot_columns
from .surface_paraxial import focal as _focal
from .surface_pupil import pupil_samples
from .surface_validation import _DEFAULT, _FOCAL, _SPOT, _bounded, _check_glass, _constrain, _parameter
from .surfaces import SurfaceTrace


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
    def __init__(self, prepared, batch_size, fields_deg, *, verify=False, stream=False, physical_image=False):
        self.stream = stream
        self.physical_image = physical_image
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
        self._fit_key = None
        self._openings = {}
        if verify or self.apertures:
            self.derivatives.cacheable = False

    def values(self, x):
        values = np.clip(self.lo + (self.hi - self.lo) * x, self.lo, self.hi)
        return np.where(x == 1, self.hi, np.where(x == 0, self.lo, values))

    def evaluate(self, x, *, derivatives=True):
        self.evaluations += 1
        spec = deepcopy(self.spec)
        values = self.values(x)
        for row, value in zip(self.variables, values, strict=True):
            _parameter(spec.surfaces[row["surface"]], row["vary"], float(value))
        constraint = _constrain(spec, self.plan["focal_constraint"]) if "focal_constraint" in self.plan else None
        if self.apertures:
            # Motion of the unrestricted image plane cannot change upstream
            # footprints. A focal constraint can change a dependent surface.
            key = tuple(v for row, v in zip(self.variables, values, strict=True)
                        if row["vary"] != "thickness" or row["surface"] != len(spec.surfaces) - 2)
            if constraint is not None or key != self._fit_key:
                fit_apertures(spec, self.apertures, self.rays, self.fields)
                self._openings = {i: spec.surfaces[i].semi_diameter for i in self.apertures["surfaces"]}
                self._fit_key = key
            else:
                for i, opening in self._openings.items():
                    spec.surfaces[i].semi_diameter = opening
        clearance = _check_glass(spec, self.plan.get("min_clearance_mm", 0.0), physical_image=self.physical_image)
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
