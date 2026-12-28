"""Coherent scalar fields along optical routes recovered from ray histories.

The grid travels in a transverse frame reflected with the beam at each fold.
Apply masks at their own planes. Never rescale the surviving light to ray power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..engine.packing import split_phase
from ..engine.trace import TraceResult, trace
from ..scene import Scene, SceneError
from ..scene.model import Aperture, Source, Spectrum, Surface
from ..wave.angular import AngularGrid
from ..wave.interfaces import surface_transfer
from ..wave.launch import gaussian_beam
from ..wave.physical_fiber import fiber_overlap
from ..wave.physical_path import PathStep, physical_paths


@dataclass
class PhysicalResult:
    """Complex amplitude in sqrt(power)/mm. Rows increase along y, columns along x."""

    components: tuple[np.ndarray, ...]
    x_mm: np.ndarray
    report: dict

    @property
    def field(self) -> np.ndarray:
        """A single complex grid, or a stack of mutually incoherent grids for mixed orientations."""
        return self.components[0] if len(self.components) == 1 else np.stack(self.components)

    @property
    def irradiance(self) -> np.ndarray:
        return _irradiance(self.components)


def _irradiance(components: tuple[np.ndarray, ...]) -> np.ndarray:
    intensity = np.abs(components[0])**2
    for component in components[1:]:
        intensity += np.abs(component)**2
    return intensity


def _launch(src: Source, grid: AngularGrid) -> np.ndarray:
    r2 = grid.x**2 + grid.x[:, None]**2
    if src.type == "gaussian":
        wavelength, _, _, w, curvature = gaussian_beam(src)
        amplitude = math.sqrt(2 * src.power / math.pi) / w
        field = amplitude * np.exp(r2 * (-1 / w**2 + 1j * math.pi * curvature / wavelength))
        if 2 * w * abs(curvature) * grid.pitch_mm >= wavelength / 2:
            grid.unresolved = True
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
           cosine: float, reflected: bool) -> None:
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
    elif s.kind == "split" and reflected:
        field *= complex(*split_phase(s.split_phase_deg)) * math.sqrt(_fraction(s.reflectance, wavelength, cosine))
    elif s.kind in ("filter", "split"):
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
            grid.unresolved = True
            grid.diagnostics.append(f"Phase changes by at least pi per pixel at '{s.element}'. Increase samples.")
        field *= np.exp(1j * phase)
    elif s.kind not in ("detector", "monitor", "refract"):
        raise SceneError(f"Unsupported physical surface '{s.element}'")


def _coordinates(step: PathStep, basis: np.ndarray, grid: AngularGrid) -> tuple[np.ndarray, np.ndarray]:
    """Intersect the incoming grid lines with the face, including oblique splitter footprints."""
    frame = np.asarray(step.surface.frame)
    normal = frame[2]
    projected = basis - np.outer(basis @ normal / (step.axis @ normal), step.axis)
    matrix = frame[:2] @ projected.T
    offset = frame[:2] @ step.offset_mm
    x, y = (a * grid.x + b * grid.x[:, None] + c for (a, b), c in zip(matrix, offset))
    return x, y


def _follow(steps: list[PathStep], initial: np.ndarray, grid: AngularGrid,
            src: Source) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    # propagate() returns a fresh grid even for zero distance. The shared launch is immutable.
    field = initial
    basis = np.array(src.frame[:2], dtype=float)
    index = 1.
    path: list[dict] = []
    for step in steps:
        s = step.surface
        field = grid.propagate(field, step.distance_mm, index=index)
        incident = grid.power(field)
        normal = np.asarray(s.frame[2])
        cosine = float(step.axis @ normal)
        x, y = _coordinates(step, basis, grid)
        ap = s.aperture or Aperture("circle", (s.aperture_radius,))
        _apply(field, grid, s, ap, x, y, cosine, step.reflected)
        entry = dict(element=step.element.name, kind=s.kind, distance_mm=float(step.distance_mm),
                     incident_power=incident)
        if s.kind == "refract" or (s.kind == "mirror" and (s.curvature or s.curvature_y or s.asphere)):
            incoming = index
            index = surface_transfer(field, grid, s, x, y, cosine, index)
            entry.update(surface=s.name, index_in=incoming, index_out=index)
        if s.kind == "split":
            entry["branch"] = "reflected" if step.reflected else "transmitted"
        if step.reflected:
            basis -= 2 * np.outer(basis @ normal, normal)
        power = grid.power(field)
        if incident and not power:
            grid.diagnostics.append(f"No sampled light passes '{s.name}'. Check the aperture and grid pitch.")
        entry["power"] = power
        path.append(entry)
    if not math.isclose(index, 1.):
        raise SceneError("The physical path must end in air")
    return field, basis, path


def _register(field: np.ndarray, basis: np.ndarray, reference: np.ndarray) -> tuple[int, np.ndarray]:
    """Align the spatial grid and group by transport of the unpolarized input.

    The cross term of two transported fields is weighted by tr(A Bᵀ)/2.
    For signed permutation matrices this is 0 unless A = ±B. Factor out
    the overall sign, leaving four mutually orthogonal orientations.
    """
    transform = basis @ reference.T
    axes = np.rint(transform).astype(int)
    if not np.allclose(transform, axes, atol=1e-9, rtol=0):
        raise SceneError("Coherent paths need transverse frames aligned to a multiple of 90 degrees")
    swap = bool(axes[0, 1])
    flip_x = axes[0].sum() < 0
    flip_y = axes[1].sum() < 0
    if flip_x:
        field = field[:, ::-1]
    if flip_y:
        field = field[::-1]
    if flip_x:
        field *= -1
    return 2 * int(swap) + int(flip_x != flip_y), field.T if swap else field


def physical_optics(scene: Scene, detector: str, *, source: str, width_mm: float, samples: int = 512,
                    padding: int = 2, result: TraceResult | None = None) -> PhysicalResult:
    """Sample the analytic source and combine the transmitted and reflected fields at the selected port."""
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None:
        raise SceneError(f"Unknown physical source '{source}'")
    grid = AngularGrid(width_mm, samples, src.wavelength_nm, padding)
    if result is None:
        result = trace(scene, wave=False, record_paths=True)
    routes = physical_paths(scene, result, source, detector, width_mm=width_mm)
    initial = _launch(src, grid)
    launch = grid.power(initial)
    field, basis, path = _follow(routes[0], initial, grid, src)
    end = routes[0][-1]
    paths = [path]
    channels = {0: field}
    for route in routes[1:]:
        if np.linalg.norm(route[-1].offset_mm - end.offset_mm) > 1e-9:
            raise SceneError("Coherent path grids must share a common centre at the detector")
        contribution, frame, branch = _follow(route, initial, grid, src)
        channel, aligned = _register(contribution, frame, basis)
        if channel in channels:
            channels[channel] += aligned
        else:
            channels[channel] = aligned
        paths.append(branch)
    reference = math.fsum(p[-1]["power"] for p in paths)
    components = tuple(channels.values())
    power = math.fsum(grid.power(c) for c in components)
    if len(paths) > 1 and power > launch * (1 + 1e-6):
        raise SceneError("Coherent port power exceeds the sampled launch. Check path geometry and sampling.")
    details = (dict(path=path) if len(paths) == 1 else
               dict(paths=paths, incoherent_power=reference, interference_power=power - reference,
                    field_components=len(components)))
    if np.linalg.norm(end.offset_mm) > 1e-9:
        details["detector_center_mm"] = (-basis @ end.offset_mm).tolist()
    if end.element.mode_field is not None:
        x, y = _coordinates(end, basis, grid)
        details.update(fiber_overlap(components, grid, end.element, x, y, reference_power=reference))
    intensity = _irradiance(components)
    total = float(intensity.sum())
    metrics = {}
    if total and power > 1e-12 * reference:
        profiles = np.stack((intensity.sum(axis=0), intensity.sum(axis=1))) / total
        centroid = profiles @ grid.x
        widths = 4 * np.sqrt(np.sum(profiles * (grid.x - centroid[:, None])**2, axis=1))
        metrics = dict(centroid_mm=centroid.tolist(), d4sigma_mm=widths.tolist())
        if min(widths) < 6 * grid.pitch_mm:
            grid.diagnostics.append("Spot spans fewer than six pixels. Increase samples and check convergence.")
    report = dict(model="angular_spectrum", source=source, detector=detector, wavelength_nm=src.wavelength_nm,
                  width_mm=width_mm, samples=samples, pitch_mm=grid.pitch_mm, padding=padding,
                  x_axis_world=basis[0].tolist(), y_axis_world=basis[1].tolist(),
                  input_power=src.power, sampled_power=launch, power=power,
                  peak_irradiance=float(intensity.max()), **metrics, **details,
                  diagnostics=list(dict.fromkeys(grid.diagnostics)))
    return PhysicalResult(components, grid.x, report)
