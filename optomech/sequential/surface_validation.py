"""Validate optimization variables, measures and glass constraints."""

from __future__ import annotations

import math
import re

from .._native import native
from ..scene.values import SceneError, _check_keys, _is_number
from .exchange.model import Face, System
from .surface_apertures import validate_apertures
from .surface_paraxial import focal as _focal
from .surface_paraxial import paraxial as _paraxial
from .surface_pupil import validate_pupil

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


def _check_image_plane(spec):
    """Require a planar sensor to clear each centered glass profile over its full aperture."""
    # A free stop adds spacing but cannot shield the sensor from a protruding
    # surface. An upstream lens may also be wider than the final element.
    gap = 0.0
    for i in range(len(spec.surfaces) - 2, 0, -1):
        face = spec.surfaces[i]
        gap += face.thickness
        if face.material is None and spec.surfaces[i - 1].material is None:
            continue
        radius = face.semi_diameter
        guard = 64 * math.ulp(max(1.0, gap, radius))
        clearance = native.profile_clearance(
            gap - guard, radius, 1 / face.radius, face.conic, face.asphere, 0, 0, [], -face.a2
        )
        if not math.isfinite(clearance) or clearance <= 0:
            raise SceneError(f"The image plane intersects S{i} or clearance cannot be certified "
                             f"within radius {radius:g} mm. Check the image gap and aperture.")


def _check_glass(spec, margin=0.0, *, physical_image=False):
    """Certify centered material boundaries over their common declared apertures."""

    limiting = None
    unchecked = []
    direction = 1
    previous = None
    gap = 0.0
    for i, face in enumerate(spec.surfaces[1:-1], 1):
        r = face.semi_diameter
        if r and (1 + face.conic) * (r / face.radius) ** 2 > 1 + 1e-13:
            limit = 2 * abs(face.radius) / math.sqrt(1 + face.conic)
            raise SceneError(
                f"Surface S{i}: the base conic ends inside its clear aperture. "
                f"Diameter {2*r:g} mm exceeds the real profile limit of {limit:g} mm. "
                "Reduce the pupil or diameter, increase the absolute radius, or lower the conic constant."
            )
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
                            f"Invalid geometry at surfaces {j} and {i}: {medium} interfaces intersect or clearance "
                            f"cannot be certified within radius {radius:g} mm. "
                            f"Increase the {gap:g} mm vertex spacing or reduce the surface sag or clear aperture."
                        )
                    lower += required + guard
                    if limiting is None or lower < limiting["lower_bound_mm"]:
                        limiting = dict(surfaces=[j, i], lower_bound_mm=lower, aperture_radius_mm=radius)
            previous = i, face
            gap = 0.0
        gap += face.thickness
    if unchecked and margin:
        raise SceneError(f"min_clearance_mm cannot be verified at surfaces {unchecked}")
    if physical_image:
        _check_image_plane(spec)
    return dict(limiting=limiting, unchecked_surfaces=unchecked, min_clearance_mm=margin)
