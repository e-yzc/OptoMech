"""One coherent scalar path in air. Only the route comes from the rays.

The grid travels in a transverse frame reflected with the beam at each fold.
Apply masks at their own planes. Never rescale the surviving light to ray power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..engine.trace import TraceResult, trace
from ..scene import Scene, SceneError
from ..scene.model import Aperture, Source, Spectrum, Surface
from ..wave.angular import AngularGrid
from ..wave.launch import gaussian_beam
from ..wave.physical_path import physical_path


@dataclass
class PhysicalResult:
    """Complex amplitude in sqrt(power)/mm. Rows increase along y, columns along x."""

    field: np.ndarray
    x_mm: np.ndarray
    report: dict


def _launch(src: Source, grid: AngularGrid) -> np.ndarray:
    r2 = grid.x**2 + grid.x[:, None]**2
    if src.type == "gaussian":
        wavelength, _, _, w, curvature = gaussian_beam(src)
        amplitude = math.sqrt(2 * src.power / math.pi) / w
        field = amplitude * np.exp(r2 * (-1 / w**2 + 1j * math.pi * curvature / wavelength))
        if 2 * w * abs(curvature) * grid.pitch_mm >= wavelength / 2:
            grid.diagnostics.append("Source wavefront may be undersampled. Increase samples at fixed width_mm.")
    else:
        radius = src.diameter / 2
        field = (r2 <= radius**2).astype(complex) * (math.sqrt(src.power / math.pi) / radius)
        if grid.width_mm < src.diameter:
            raise SceneError("width_mm must contain the whole collimated source")
    if abs(grid.power(field) - src.power) > .01 * src.power:
        raise SceneError("Source power on the grid differs by over 1%. Check width_mm and samples.")
    return field


def _inside(ap: Aperture, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if ap.shape == "polygon":
        inside = np.zeros_like(x, dtype=bool)
        for (a, b), (c, d) in zip(ap.points, ap.points[1:] + ap.points[:1]):
            if b != d:
                inside ^= ((b > y) != (d > y)) & (x < a + (y - b) * ((c - a) / (d - b)))
        return inside
    if ap.shape == "rectangle":
        return (np.abs(x) <= ap.size[0]) & (np.abs(y) <= ap.size[1])
    if ap.shape == "ellipse":
        return (x / ap.size[0])**2 + (y / ap.size[1])**2 <= 1
    r2 = x*x + y*y
    return (r2 <= ap.radius**2) & (r2 >= ap.hole_radius**2)


def _fraction(value: float | Spectrum, wavelength: float, cosine: float) -> float:
    if isinstance(value, Spectrum):
        angle = math.degrees(math.acos(min(1., abs(cosine))))
        return float(value.at_angle(wavelength, angle)[0])
    return value


def _phase(s: Surface, x: np.ndarray, y: np.ndarray, wavelength_nm: float) -> np.ndarray:
    if s.kind == "ideal":
        # Same signed spherical path as the ray kernel, rationalized on axis.
        f = s.focal_length
        r2 = x*x + y*y
        return (-math.copysign(math.tau, f) * 1e6 / wavelength_nm) * r2 / (np.sqrt(f*f + r2) + abs(f))
    phase = np.zeros_like(x)
    for i, j, coefficient in s.phase_terms:
        phase += coefficient * x**i * y**j
    if s.phase_axicon:
        phase += s.phase_axicon * np.hypot(x, y)
    if s.phase_vortex:
        phase += s.phase_vortex * np.arctan2(y, x)
    return phase * (s.orders[0] * (s.design_wavelength_nm or wavelength_nm) / wavelength_nm)


def _apply(field: np.ndarray, grid: AngularGrid, s: Surface, ap: Aperture, x: np.ndarray, y: np.ndarray,
           cosine: float) -> None:
    inside = _inside(ap, x, y)
    if s.kind == "absorber":
        if s.stop_radius:
            inside |= x*x + y*y <= s.stop_radius**2
        if ap.hole_radius and 2 * ap.hole_radius < 12 * grid.pitch_mm:
            grid.diagnostics.append(f"Opening at '{s.element}' spans fewer than twelve pixels. Increase samples.")
        field[inside] = 0
        return
    field[~inside] = 0
    wavelength = grid.wavelength_nm
    if s.kind == "mirror":
        field *= -math.sqrt(_fraction(s.reflectance, wavelength, cosine))  # scalar mirror phase pi
    elif s.kind == "filter":
        t = (1 - _fraction(s.reflectance, wavelength, cosine) if s.transmittance is None
             else _fraction(s.transmittance, wavelength, cosine))
        if s.profile is None:
            field *= math.sqrt(t)
        else:
            field *= np.sqrt(t * s.profile.at(np.hypot(x, y)))
    elif s.kind in ("ideal", "phase"):
        if s.kind == "phase":
            field *= math.sqrt(_fraction(s.efficiencies[0], wavelength, cosine))
        phase = _phase(s, x, y, wavelength)
        # Raw phase differences catch even whole-cycle aliasing invisible in exp(i phi).
        # A vortex has a branch cut. Remove its atan2 jump for the sampling check.
        smooth = phase
        if s.phase_vortex:
            charge = s.phase_vortex * s.orders[0] * (s.design_wavelength_nm or wavelength) / wavelength
            smooth = phase - charge * np.arctan2(y, x)
        amplitude = np.abs(field)
        bright = amplitude > .01 * amplitude.max()
        if any(np.any((np.abs(np.diff(smooth, axis=axis)) >= math.pi) & mask)
               for axis, mask in enumerate((bright[1:] & bright[:-1], bright[:, 1:] & bright[:, :-1]))):
            grid.diagnostics.append(f"Phase changes by at least pi per pixel at '{s.element}'. Increase samples.")
        field *= np.exp(1j * phase)
    elif s.kind not in ("detector", "monitor"):
        raise SceneError(f"Unsupported physical surface '{s.element}'")


def physical_optics(scene: Scene, detector: str, *, source: str, width_mm: float, samples: int = 512,
                    padding: int = 2, result: TraceResult | None = None) -> PhysicalResult:
    """Follow a traced path, sampling the analytic source and each optical surface directly."""
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None:
        raise SceneError(f"Unknown physical source '{source}'")
    grid = AngularGrid(width_mm, samples, src.wavelength_nm, padding)
    if result is None:
        result = trace(scene, wave=False)
    steps = physical_path(scene, result, source, detector, width_mm=width_mm)
    field = _launch(src, grid)
    basis = np.array(src.frame[:2], dtype=float)
    launch = grid.power(field)
    path = []
    for step in steps:
        el = step.element
        s = el.surfaces[0]
        field = grid.propagate(field, step.distance_mm)
        incident = grid.power(field)
        normal = np.asarray(s.frame[2])
        cosine = float(step.axis @ normal)
        # Oblique incidence stretches the footprint on a folding mirror.
        projected = basis - np.outer(basis @ normal / cosine, step.axis)
        local = np.asarray(s.frame[:2])
        matrix = local @ projected.T
        offset = local @ step.offset_mm
        x, y = (a * grid.x + b * grid.x[:, None] + c for (a, b), c in zip(matrix, offset))
        _apply(field, grid, s, el.aperture, x, y, cosine)
        if s.kind == "mirror":
            basis -= 2 * np.outer(basis @ normal, normal)
        power = grid.power(field)
        if incident and not power:
            grid.diagnostics.append(f"No sampled light passes '{el.name}'. Check the aperture and grid pitch.")
        path.append(dict(element=el.name, kind=s.kind, distance_mm=float(step.distance_mm),
                         incident_power=incident, power=power))
    intensity = np.abs(field)**2
    total = float(intensity.sum())
    metrics = {}
    if total:
        profiles = np.stack((intensity.sum(axis=0), intensity.sum(axis=1))) / total
        centroid = profiles @ grid.x
        widths = 4 * np.sqrt(np.sum(profiles * (grid.x - centroid[:, None])**2, axis=1))
        metrics = dict(centroid_mm=centroid.tolist(), d4sigma_mm=widths.tolist())
        if min(widths) < 6 * grid.pitch_mm:
            grid.diagnostics.append("Spot spans fewer than six pixels. Increase samples and check convergence.")
    report = dict(model="angular_spectrum", source=source, detector=detector, wavelength_nm=src.wavelength_nm,
                  width_mm=width_mm, samples=samples, pitch_mm=grid.pitch_mm, padding=padding,
                  x_axis_world=basis[0].tolist(), y_axis_world=basis[1].tolist(),
                  input_power=src.power, sampled_power=launch, power=grid.power(field),
                  peak_irradiance=float(intensity.max()), **metrics, path=path,
                  diagnostics=list(dict.fromkeys(grid.diagnostics)))
    return PhysicalResult(field, grid.x, report)
