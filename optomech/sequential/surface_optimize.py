"""Bounded least squares for sequential interface tables using the native ray kernel."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from ..scene.values import SceneError, _check_keys, _is_number
from .design import PreparedPrescription, normalize_fields
from .exchange.model import Face, System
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


def validate(system: System) -> None:
    """Check the optimization plan without preparing or tracing another System."""
    plan = system.optimize
    if plan is None:
        return
    _keys(
        plan,
        {"variables", "objectives", "max_iterations", "focal_constraint", "min_power_fraction"},
        {"variables"},
        "optimize",
    )
    steps, floor = plan.get("max_iterations", 30), plan.get("min_power_fraction", 0.0)
    if type(steps) is not int or not 1 <= steps <= 500:
        raise SceneError("optimize.max_iterations must be an integer from 1 to 500")
    if not _is_number(floor) or not 0 <= floor <= 1:
        raise SceneError("optimize.min_power_fraction must be in [0, 1]")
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
        if row is not constraint and (not _is_number(initial) or not lo <= initial <= hi):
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


def _paraxial(spec: System, wave: float, dependent=None) -> tuple[float, float, float, float]:
    """Unit collimated ray and its analytic derivative w.r.t. one dependent curvature."""
    h, u, dh, du = 1.0, 0.0, 0.0, 0.0
    n = spec.surfaces[0].index(wave)
    for i, face in enumerate(spec.surfaces[1:-1], 1):
        after = n if face.mirror else face.index(wave)
        ratio = -1.0 if face.mirror else n / after
        bend = (ratio - 1) * (2 * face.a2 + (0 if i == dependent else 1 / face.radius))
        u = ratio * u + bend * h
        du = ratio * du + bend * dh + ((ratio - 1) * h if i == dependent else 0.0)
        if i != len(spec.surfaces) - 2:
            h += face.thickness * u
            dh += face.thickness * du
        n = after
    return h, u, dh, du


def _focal(spec, name, wave):
    h, u, _, _ = _paraxial(spec, wave)
    if not u:
        raise SceneError("afocal prescription has no finite focal length")
    return -(h if name == "focal_position_mm" else 1.0) / u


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
    value = c if key == "curvature" else 1 / c
    if not lo <= value <= hi:
        raise SceneError("infeasible focal_constraint outside bounds")
    face = spec.surfaces[i]
    _parameter(face, key, value)
    actual = _focal(spec, name, wave)
    if not math.isclose(actual, target, rel_tol=1e-10, abs_tol=1e-10):
        raise SceneError("ill-conditioned focal_constraint")
    return dict(**constraint, value=actual, error_mm=actual - target, radius_mm=face.radius if c else None, curvature=c)


def _check_glass(spec):
    """Screen for impossible conics and crossing faces beyond the traced pupil."""
    for i, face in enumerate(spec.surfaces[1:-1], 1):
        r = face.semi_diameter
        if r and (1 + face.conic) * (r / face.radius) ** 2 > 1 + 1e-13:
            raise SceneError(f"surface {i}: conic ends inside its clear aperture")
        other = spec.surfaces[i + 1]
        if (
            face.material is None
            or not r
            or not other.semi_diameter
            or face.transformed
            or other.transformed
            or other.coordinate_break
        ):
            continue
        # Check both the axial and the edge samples of the common clear zone.
        r2 = np.linspace(0.0, min(r, other.semi_diameter) ** 2, 65)

        def sag(s):
            c = 1 / s.radius
            z = c * r2 / (1 + np.sqrt(np.maximum(0.0, 1 - (1 + s.conic) * c * c * r2)))
            return z + r2 * np.polynomial.polynomial.polyval(r2, [s.a2, *s.asphere])

        gap = face.thickness + sag(other) - sag(face)
        if not np.all(np.isfinite(gap)) or np.any(gap * np.sign(face.thickness) <= 0):
            raise SceneError(f"surface {i}: glass interfaces intersect within the clear aperture")


def _spread(trace, i, rays, measure):
    """Signed per-ray residuals retain the derivative through perfect focus."""
    w = rays[:, 5] / rays[:, 5].sum()
    if measure == "opd_rms_mm":
        from .surface_imaging import reference_sphere

        opd, _, _ = reference_sphere(trace, i, rays)
        residual = np.sqrt(w) * (opd - w @ opd)
    else:
        xy = rays[:, :2]
        center = w @ xy
        if measure.startswith("centroid"):
            return float(center[1 if measure == "centroid_y_mm" else 0]), None
        residual = (np.sqrt(w[:, None]) * (xy - center)).ravel()
    return float(np.linalg.norm(residual)), residual


@dataclass
class _Trial:
    system: System
    residual: np.ndarray
    objectives: list[dict]
    rms_mm: float
    constraint: dict | None
    transmission: float

    @property
    def merit(self):
        return float(self.residual @ self.residual)

    def met(self):
        return all("tolerance_mm" in g and abs(g["value"] - g["target"]) <= g["tolerance_mm"] for g in self.objectives)


class _Problem:
    def __init__(self, prepared, batch_size, fields_deg):
        self.spec = prepared.spec
        self.rays = prepared.rays
        self.batch = batch_size
        self.plan = self.spec.optimize
        self.goals = self.plan.get("objectives", _DEFAULT)
        self.variables = self.plan["variables"]
        self.fields = normalize_fields(self.spec.fields_deg if fields_deg is None else fields_deg)
        self.weights = self.spec.field_weights if fields_deg is None else [1.0] * len(self.fields)
        self.lo, self.hi = np.array([row["bounds"] for row in self.variables], dtype=float).T
        self.initial = np.array([_parameter(self.spec.surfaces[v["surface"]], v["vary"]) for v in self.variables])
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
        if count * len(self.goals) * len(self.variables) > 32_000_000:
            raise SceneError("optimization Jacobian is too large, reduce ray count, variables or objectives")

    def values(self, x):
        return np.clip(self.lo + (self.hi - self.lo) * x, self.lo, self.hi)

    def evaluate(self, x):
        self.evaluations += 1
        spec = deepcopy(self.spec)
        spec.optimize = None
        for row, value in zip(self.variables, self.values(x), strict=True):
            _parameter(spec.surfaces[row["surface"]], row["vary"], float(value))
        constraint = _constrain(spec, self.plan["focal_constraint"]) if "focal_constraint" in self.plan else None
        _check_glass(spec)
        trace = SurfaceTrace(spec, self.rays)
        parts, scores = [], []
        variance, transmission = 0.0, 1.0
        for j, (field, weight) in enumerate(zip(self.fields, self.weights, strict=True)):
            if not weight:
                continue
            a = weight / sum(self.weights)
            bundles = {}
            for i, power in enumerate(trace.powers):
                if not power:
                    continue
                block = trace.run(i, field, self.batch, detailed=True)
                rays = block[-1]
                if block[0] != self.rays or np.any(rays[:, 5] <= 0):
                    raise SceneError(
                        "optimization requires an unvignetted pupil with positive power on every weighted ray"
                    )
                transmission = min(transmission, block[4] / power)
                if transmission + 1e-14 < self.plan.get("min_power_fraction", 0.0):
                    raise SceneError("transmission below optimize.min_power_fraction")
                bundles[i] = rays
            combined = np.concatenate(list(bundles.values()))
            rms, spot = _spread(trace, None, combined, "polychromatic_rms_mm")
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
                        value, signed = _spread(trace, index, bundles[index], name)
                    scale = importance * a
                    if index is not None and "wavelength_nm" not in goal:
                        scale *= trace.powers[index]
                    error = signed if signed is not None and target == 0 else np.array([value - target])
                    parts.append(math.sqrt(scale) * error)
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
        return _Trial(spec, residual, scores, math.sqrt(variance), constraint, transmission)

    def attempt(self, x):
        try:
            return self.evaluate(x)
        except (SceneError, ArithmeticError):
            self.rejected += 1
            return None

    def jacobian(self, x, current):
        jac = np.empty((len(current.residual), len(x)))
        for j in range(len(x)):
            # Use symmetric differences in scaled coordinates, falling back to
            # a one-sided derivative at a box bound or a physical boundary.
            for step in (1e-5, 1e-7, 1e-9):
                sides = []
                for sign in (-1, 1):
                    z = x.copy()
                    z[j] += sign * step
                    trial = self.attempt(z) if 0 <= z[j] <= 1 else None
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


def solve(
    prepared: PreparedPrescription, batch_size: int, fields_deg=None, strategy: str = "active-set"
) -> tuple[System, dict]:
    """Rebuild the physical tables at each trial, leaving the prepared input unchanged."""
    if not isinstance(prepared.spec, System) or prepared.spec.optimize is None:
        raise SceneError("surface optimization requires an optimize block with bounded variables")
    strategy = {"v": "active-set", "classic": "projected"}.get(strategy, strategy)
    if strategy not in ("active-set", "projected", "trust-region"):
        raise SceneError("expected sequential strategy active-set, projected or trust-region")
    validate(prepared.spec)
    problem = _Problem(prepared, batch_size, fields_deg)
    x = (problem.initial - problem.lo) / (problem.hi - problem.lo)
    current = first = problem.evaluate(x)
    iterations = 0
    damping = 1e-4
    trust = strategy == "trust-region"
    radius = 0.25 if trust else 1.0
    stop = "iteration_limit"
    while iterations < problem.plan.get("max_iterations", 30) and not current.met():
        jac = problem.jacobian(x, current)
        hessian, gradient = jac.T @ jac, jac.T @ current.residual
        # Normalize each component by its residual sensitivity, including small
        # asphere terms whose change in merit can be much less than one mm².
        projected = np.where(((x == 0) & (gradient > 0)) | ((x == 1) & (gradient < 0)), 0.0, gradient)
        scale = np.sqrt(np.maximum(np.diag(hessian), 1e-24))
        if np.max(np.abs(projected) / scale) <= 1e-10 * max(1.0, math.sqrt(current.merit)):
            stop = "stationary" if np.all(np.diag(hessian) > 0) else "unobservable"
            break
        iterations += 1
        for _ in range(16):
            step = _step(
                hessian, gradient, damping, np.maximum(-x, -radius), np.minimum(1 - x, radius), strategy == "projected"
            )
            prediction = -float(step @ (2 * gradient + hessian @ step))
            if prediction > 0:
                candidate = np.clip(x + step, 0.0, 1.0)
                trial = problem.attempt(candidate)
                if trial is not None and trial.merit < current.merit:
                    agreement = (current.merit - trial.merit) / prediction
                    x, current = candidate, trial
                    damping = max(1e-12, damping * (0.25 if agreement > 0.75 else 2 if agreement < 0.25 else 1))
                    if trust:
                        radius = min(1.0, radius * (2 if agreement > 0.75 else 0.5 if agreement < 0.25 else 1))
                    break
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
        rejected=problem.rejected,
        initial_merit=first.merit,
        merit=current.merit,
        initial_rms_mm=first.rms_mm,
        rms_mm=current.rms_mm,
        min_power_fraction=current.transmission,
        variables=variables,
        objectives=current.objectives,
    )
    if current.constraint:
        report["focal_constraint"] = current.constraint
    if "tolerance_mm" in problem.goals[0]:
        report["target_met"] = current.met()
    return solved, report
