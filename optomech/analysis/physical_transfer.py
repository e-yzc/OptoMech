"""Scalar field masks, phase and coordinate transfer between interfaces."""

from __future__ import annotations

import math

import numpy as np

from .._native import native
from ..engine.packing import split_phase
from ..scene import SceneError
from ..scene.model import Aperture, Source, Spectrum, Surface
from ..wave.angular import AngularGrid
from ..wave.interfaces import surface_transfer
from ..wave.physical_path import PathStep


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
        return native.ideal_phase(np.ascontiguousarray(x), np.ascontiguousarray(y), s.focal_length, wavelength_nm)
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
            src: Source, output: AngularGrid | None = None,
            planes: dict[str, float] | None = None, *, adaptive: bool = False) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    # propagate() returns a fresh grid even for zero distance. The shared launch is immutable.
    field = initial
    basis = np.array(src.frame[:2], dtype=float)
    index = 1.
    path: list[dict] = []
    for step in steps:
        s = step.surface
        # Each width refers to arrival at the element, including each
        # subsequent visit on a folded path. Keep one grid inside a lens.
        destination = output if step is steps[-1] else None
        if planes and step.element.name in planes:
            width = planes[step.element.name]
            if width != grid.width_mm:
                destination = AngularGrid(width, grid.samples, grid.wavelength_nm, grid.padding)
        if adaptive and destination is not None and grid.width_mm == destination.width_mm:
            destination.diagnostics.extend(grid.diagnostics)
            destination.unresolved |= grid.unresolved
            grid, destination = destination, None
        if destination is not None:
            from ..wave.scaled import scaled_fresnel

            destination.diagnostics.extend(grid.diagnostics)
            field = scaled_fresnel(field, grid, destination, step.distance_mm, index=index)
            grid = destination
        else:
            field = grid.propagate(field, step.distance_mm, index=index)
        incident = grid.power(field)
        normal = np.asarray(s.frame[2])
        cosine = float(step.axis @ normal)
        x, y = _coordinates(step, basis, grid)
        ap = s.aperture or Aperture("circle", (s.aperture_radius,))
        _apply(field, grid, s, ap, x, y, cosine, step.reflected)
        entry = dict(element=step.element.name, kind=s.kind, distance_mm=float(step.distance_mm),
                     incident_power=incident)
        if planes:
            entry.update(width_mm=grid.width_mm, propagation="scaled" if destination is not None else "angular_spectrum")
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
