"""Optional CPU PyTorch gradients of centred spherical singlets and a bounded local spot search.

Optiland's backend switch is process-global. This independent meridional calculation uses local
float64 tensors and the same equal-area pupil quadrature as sequential.optiland. Every wavelength
and ring must reach the image. A zero-weight rim ray additionally checks the edge of the pupil.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..parts.materials import refractive_index
from ..scene import SceneError
from ..scene.sequential import _optimization, validate_geometry
from .bench import to_bench
from .model import Prescription

_RINGS = 2048


def _value_gradient(spec: Prescription, keys: list[tuple[str, str]]) -> tuple[float, np.ndarray]:
    """Mean squared geometric radius in mm² and its derivatives in physical units."""
    import torch

    validate_geometry(spec)
    lenses = {lens.name: lens for lens in spec.lenses}
    values = [getattr(lenses[name], attr) for name, attr in keys]
    x = torch.tensor(values, dtype=torch.float64, device="cpu", requires_grad=True)
    params = dict(zip(keys, x.unbind()))
    area = (torch.arange(_RINGS + 1, dtype=torch.float64, device="cpu") + 0.5) / _RINGS
    area[-1] = 1.0
    y = area.sqrt() * (spec.entrance_pupil_mm / 2)
    angle = torch.zeros_like(y)
    waves = np.asarray(spec.wavelengths_nm) / 1000
    for lens in spec.lenses:
        n = torch.as_tensor(refractive_index(lens.material, waves), dtype=torch.float64, device="cpu")[:, None]
        gap = params.get((lens.name, "gap_after"), lens.gap_after)
        for face, ratio, distance in (("r1", 1 / n, lens.thickness), ("r2", n, gap)):
            # y is the incoming line at this vertex plane. Substitute y + slope*z in the sphere
            # c*(y_hit² + z²) = 2*z and take the root continuous at c=0. The cross product of
            # the incident unit direction with the surface normal gives sin(incidence).
            c = 1 / params.get((lens.name, face), getattr(lens, face))
            q = c * y
            slope = angle.tan()
            disc = 1 - 2 * q * slope - q.square()
            if not (disc > 0).all():
                raise SceneError(f"'{lens.name}' {face} misses a pupil ray. Reduce entrance_pupil_mm")
            z = q * y / (1 - q * slope + disc.sqrt())
            hit = y + slope * z
            if (hit.abs() > lens.diameter / 2).any() or (c * z >= 1).any():
                raise SceneError(f"'{lens.name}' {face} clips the pupil at diameter {lens.diameter:g} mm. "
                                 "Increase diameter or reduce entrance_pupil_mm")
            sini = angle.sin() + q * angle.cos()
            if not ((sini.abs() < 1) & ((ratio * sini).abs() < 1)).all():
                raise SceneError(f"'{lens.name}' {face} has a grazing or internally reflected ray. Reduce pupil size")
            angle = angle + (ratio * sini).asin() - sini.asin()
            if not (angle.abs() < math.pi / 2).all():
                raise SceneError(f"'{lens.name}' {face} sends a ray backwards. Reduce pupil size")
            y = hit + (distance - z) * angle.tan()
    diameter = to_bench(spec)["elements"][-1]["diameter"]
    if (y.abs() > diameter / 2).any():
        raise SceneError(f"The {diameter:g} mm image sensor clips the pupil. Reduce entrance_pupil_mm")
    loss = y[:, :-1].square().mean()
    gradient = torch.autograd.grad(loss, x)[0]
    if not (loss.isfinite() and gradient.isfinite().all()):
        raise SceneError("Non-finite spot or gradient. Check the singlet radii and spacing")
    return loss.item(), gradient.detach().numpy()


def optimize(spec: Prescription, variables: list[tuple[str, str, float, float]],
             max_iterations: int = 40) -> tuple[Prescription, dict]:
    """Minimize polychromatic mean square spot by projected BFGS with monotone backtracking.

    Each variable is (lens name, r1/r2/gap_after, lower mm, upper mm). Scale each coordinate
    by its range. Keep the last feasible improvement if a bound, clipping or geometry stops a step.
    """
    rows = [{"of": name, "vary": attr, "bounds": [low, high]} for name, attr, low, high in variables]
    _optimization({"variables": rows, "max_iterations": max_iterations}, spec.lenses)
    lenses = {lens.name: lens for lens in spec.lenses}
    keys = [(name, attr) for name, attr, _, _ in variables]
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise SceneError("Autodiff needs PyTorch next to the 'design' extra: pip install torch (in a checkout: uv run --extra design --with torch)") from exc

    def changed(values: np.ndarray) -> Prescription:
        updates = dict(zip(keys, values.tolist()))
        return replace(spec, lenses=tuple(
            replace(lens, r1=updates.get((lens.name, "r1"), lens.r1), r2=updates.get((lens.name, "r2"), lens.r2),
                    gap_after=updates.get((lens.name, "gap_after"), lens.gap_after))
            for lens in spec.lenses
        ))

    lo, hi = np.array([(a, b) for _, _, a, b in variables], dtype=float).T
    scale = hi - lo
    start = np.array([getattr(lenses[name], attr) for name, attr in keys], dtype=float)
    x = start
    best = spec
    initial, gradient = _value_gradient(spec, keys)
    value, g = initial, gradient * scale
    identity = np.eye(len(keys))
    inverse = identity
    accepted = 0
    status = "iteration_limit"
    for _ in range(max_iterations):
        free = ~(((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0)))
        direction = np.zeros_like(g)
        direction[free] = -inverse[np.ix_(free, free)] @ g[free]
        size = float(np.max(np.abs(direction)))
        if size < 1e-14:
            status = "stationary"
            break
        step = min(1.0, 0.25 / size)
        for _ in range(32):
            trial = np.clip(x + step * direction * scale, lo, hi)
            delta = (trial - x) / scale
            candidate = changed(trial)
            try:
                merit, gradient = _value_gradient(candidate, keys)
            except SceneError:
                step *= 0.5
                continue
            if merit < value and merit <= value + 1e-4 * (g @ delta):
                break
            step *= 0.5
        else:
            status = "no_improvement"
            break
        dg = gradient * scale - g
        curvature = float(delta @ dg)
        if curvature > 1e-20:
            transform = identity - np.outer(delta, dg) / curvature
            inverse = transform @ inverse @ transform.T + np.outer(delta, delta) / curvature
        else:
            inverse = identity
        best, x, value, g = candidate, trial, merit, gradient * scale
        accepted += 1
    return best, {
        "backend": "torch", "version": str(torch.__version__), "device": "cpu", "dtype": "float64",
        "iterations": accepted, "status": status, "pupil_rings": _RINGS,
        "before_rms_spot_mm": math.sqrt(initial), "after_rms_spot_mm": math.sqrt(value),
        "variables": [{"lens": name, "attribute": attr, "before": float(a), "after": float(b)}
                      for (name, attr), a, b in zip(keys, start, x)],
    }
