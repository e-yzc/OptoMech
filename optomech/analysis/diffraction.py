"""Scalar diffraction from a sampled complex pupil through an ideal Fourier lens.

HCIPy uses one consistent length unit. All its grids, focal lengths and wavelengths
here are in mm. Fields have units sqrt(power)/mm, with increasing y along rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..scene import SceneError


def _backend():
    try:
        import hcipy
    except ImportError as exc:
        raise SceneError("Diffraction needs HCIPy, the 'wave' extra: pip install \"optomech[wave]\" "
                         f"(in a checkout: uv sync --extra wave) ({exc})") from None
    return hcipy


def _positive(value, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise SceneError(f"{key} must be a finite positive number")
    return float(value)


def _grid_size(n: int, padding: int) -> None:
    if type(n) is not int or n < 8 or n % 2:
        raise SceneError("give an even number of pupil samples per side, at least 8")
    if type(padding) is not int or padding < 1 or padding * n > 2048:
        raise SceneError("padding must be a positive integer with samples * padding at most 2048")


@dataclass
class Focus:
    """A Fourier focus or a finite-distance observation plane, with coordinates in axis_mm."""
    field: np.ndarray
    pitch_mm: float
    wavelength_nm: float
    focal_length_mm: float | None
    input_power: float
    transmitted_power: float
    backend_version: str
    distance_mm: float | None = None
    boundary_power_fraction: float | None = None

    @property
    def axis_mm(self) -> np.ndarray:
        n = len(self.field)
        return (np.arange(n) - n // 2 + (0.5 if self.distance_mm is not None else 0.)) * self.pitch_mm

    @property
    def irradiance(self) -> np.ndarray:
        return np.abs(self.field)**2

    @property
    def power(self) -> float:
        return float(self.irradiance.sum()) * self.pitch_mm**2

    def encircled_energy(self, radius_mm: float) -> float:
        """Fraction of transmitted power in samples centred inside an on-axis circle."""
        radius = _positive(radius_mm, "radius_mm")
        if radius > self.axis_mm[-1]:
            raise SceneError(f"radius_mm exceeds the complete sampled radius of {self.axis_mm[-1]:g} mm")
        x2 = self.axis_mm**2
        inside = x2[:, None] + x2 <= radius**2
        return float(self.irradiance[inside].sum()) * self.pitch_mm**2 / self.transmitted_power


def focus(field: np.ndarray, *, pitch_mm: float, wavelength_nm: float, focal_length_mm: float,
          padding: int = 2, diameter_mm: float | None = None,
          slit_mm: tuple[float, float] | None = None) -> Focus:
    """Propagate a square, pixel-centred scalar pupil through an optional hard stop.

    Input centre is between four pixels. Padding refines output pitch without changing
    the sampled aperture or field of view. The complex output retains HCIPy's phase.
    """
    f = _positive(focal_length_mm, "focal_length_mm")
    pupil, incident, passed = _pupil(field, pitch_mm, wavelength_nm, padding, diameter_mm, slit_mm)
    h = _backend()
    grid, wavelength = pupil.grid, pupil.wavelength
    output = h.make_fft_grid(grid, q=padding).scaled(wavelength * f / (2 * math.pi))
    wavefront = h.FraunhoferPropagator(grid, output, f).forward(pupil)
    return Focus(np.asarray(wavefront.electric_field.shaped), float(output.delta[0]),
                 wavelength_nm, f, incident, passed, h.__version__)


def _pupil(field, pitch_mm, wavelength_nm, padding, diameter_mm, slit_mm):
    try:
        field = np.asarray(field, dtype=np.complex128)
    except (TypeError, ValueError):
        raise SceneError("field must be a square numeric array") from None
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise SceneError("field must be a square array of complex amplitudes")
    n = len(field)
    _grid_size(n, padding)
    if not np.isfinite(field).all():
        raise SceneError("field contains nonfinite amplitudes")
    width = n * _positive(pitch_mm, "pitch_mm")
    wavelength = _positive(wavelength_nm, "wavelength_nm") * 1e-6
    if diameter_mm is not None and slit_mm is not None:
        raise SceneError("choose a circular diameter_mm or a rectangular slit_mm")
    if diameter_mm is not None and _positive(diameter_mm, "diameter_mm") > width:
        raise SceneError(f"diameter_mm exceeds the {width:g} mm pupil window")
    if slit_mm is not None:
        if not isinstance(slit_mm, (tuple, list)) or len(slit_mm) != 2:
            raise SceneError("slit_mm needs [width, height] in mm")
        if max(_positive(v, "slit_mm") for v in slit_mm) > width:
            raise SceneError(f"slit_mm exceeds the {width:g} mm pupil window")
    h = _backend()
    grid = h.make_pupil_grid(n, width)
    pupil = h.Wavefront(h.Field(field.ravel().copy(), grid), wavelength)
    incident = float(pupil.total_power)
    if diameter_mm is not None:
        pupil.electric_field *= h.make_circular_aperture(diameter_mm)(grid)
    if slit_mm is not None:
        pupil.electric_field *= h.make_rectangular_aperture(slit_mm)(grid)
    passed = float(pupil.total_power)
    if not (math.isfinite(incident) and math.isfinite(passed) and passed > 0):
        raise SceneError("no finite positive pupil power after masking. Check the field and refine the aperture grid")
    return pupil, incident, passed


def fresnel(field: np.ndarray, *, pitch_mm: float, wavelength_nm: float, distance_mm: float,
            padding: int = 4, diameter_mm: float | None = None,
            slit_mm: tuple[float, float] | None = None) -> Focus:
    """Propagate in air, keeping the original field of view and sampling pitch.

    Zero padding separates periodic copies. Bound the phase change of the transfer
    function at Nyquist to pi per frequency bin and measure power at the outer rim.
    """
    z = _positive(distance_mm, "distance_mm")
    pupil, incident, passed = _pupil(field, pitch_mm, wavelength_nm, padding, diameter_mm, slit_mm)
    n = len(field)
    size = padding * n
    if padding < 2:
        raise SceneError("Fresnel propagation needs padding of at least 2 to separate periodic copies")
    limit = size * pitch_mm**2 / pupil.wavelength
    if z > limit:
        raise SceneError(f"distance_mm {z:g} exceeds the sampled Fresnel limit {limit:g} mm. "
                         "Increase padding or widen the window at fixed sample count")
    h = _backend()
    grid = h.make_pupil_grid(size, size * pitch_mm)
    margin = (size - n) // 2
    padded = np.pad(np.asarray(pupil.electric_field.shaped), margin)
    incoming = h.Wavefront(h.Field(padded.ravel(), grid), pupil.wavelength)
    propagator = h.FresnelPropagator(grid, z, num_oversampling=1, zero_padding=1)
    full = np.asarray(propagator.forward(incoming).electric_field.shaped)
    rim = max(1, size // 32)
    interior = full[rim:-rim, rim:-rim]
    edge = max(0., 1 - float(np.vdot(interior, interior).real) * pitch_mm**2 / passed)
    cropped = full[margin:-margin, margin:-margin].copy()
    return Focus(cropped, pitch_mm, wavelength_nm, None, incident, passed, h.__version__, z, edge)
