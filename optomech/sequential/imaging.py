"""Scalar on-axis imaging from the angular spectrum of a centred sequential prescription.

The phase of a plane wave at the centre of the image is its traced OPL minus the transverse
direction cosine times its ray height there. Keeping this term retains the specified defocus.
Rotational symmetry reduces the PSF to a Hankel transform. The incoherent MTF is calculated
independently by pupil autocorrelation so it includes light outside the tabulated PSF radius.
"""

from __future__ import annotations

import math
from importlib.metadata import version

import numpy as np

from ..scene import SceneError
from .model import Prescription
from .optiland import _trace_pupil

_INTERVALS = 4096
_RADIAL_SAMPLES = 48  # per wavelength / NA
_MAX_NA = 0.30
_MAX_SLOPE = 24.0  # waves per unit angular pupil radius


def _quadrature(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1]."""
    from scipy.special import roots_legendre

    x, w = roots_legendre(count)
    return (x + 1) / 2, w / 2


def _profiles(rho: np.ndarray, pupil: np.ndarray, slope: float) -> tuple[np.ndarray, ...]:
    """Dimensionless radius in wavelength/NA, intensity, frequency as a fraction of cutoff and MTF."""
    from scipy.special import j0

    # At normalized radius r the pupil contributes spatial frequencies up to one cycle per unit r.
    # Extend the plot past the outermost stationary point of the wavefront phase.
    radius = np.arange(1 + math.ceil((6 + slope) * _RADIAL_SAMPLES)) / _RADIAL_SAMPLES
    t, w = _quadrature(max(96, math.ceil(8 * (6 + slope))))
    radial = np.interp(t, rho, pupil)
    norm = float(np.sum(2 * t * w * np.abs(radial) ** 2))
    field = j0(2 * np.pi * radius[:, None] * t) @ (2 * w * t * radial)
    psf = np.abs(field) ** 2 / norm

    # Two unit pupils centred at (+/-f, 0). Their real overlap integral is symmetric in both
    # axes. On the positive quadrant let x+f = 1-(1-f)*t² to smooth the circular boundary.
    frequency = np.linspace(0, 1, 1 + max(64, math.ceil(8 * slope)))
    mtf = np.empty_like(frequency)
    mtf[0], mtf[-1] = 1, 0
    u, wu = _quadrature(max(64, math.ceil(5 * slope)))
    for i, f in enumerate(frequency[1:-1], 1):
        right = 1 - (1 - f) * t**2
        top = np.sqrt(1 - right**2)
        y = top[:, None] * u
        a = np.interp(np.hypot(right[:, None], y), rho, pupil)
        b = np.interp(np.hypot(right[:, None] - 2 * f, y), rho, pupil)
        overlap = np.sum((a * b.conj()).real * wu, axis=1)
        integral = np.sum(w * 2 * (1 - f) * t * top * overlap)
        mtf[i] = abs(4 * integral / (np.pi * norm))
    return radius, psf, frequency, mtf


def _image(spec: Prescription, nm: float) -> dict:
    entrance = np.linspace(0, 1, _INTERVALS + 1)
    _, rays, keep = _trace_pupil(spec, nm, entrance * (spec.entrance_pupil_mm / 2))
    label = f"Image at {nm:g} nm"
    if not keep.all():
        raise SceneError(f"{label}: {int((~keep).sum())} of {len(keep)} pupil samples lost. "
                         "Reduce entrance_pupil_mm until the full circular pupil passes")
    sine = -np.asarray(rays.M)
    na = float(sine[-1])
    if not (np.diff(sine) > 0).all() or not np.isfinite(rays.opd).all():
        raise SceneError(f"{label}: need a converging beam with strictly increasing exit angles. "
                         "Check the lens powers or reduce entrance_pupil_mm")
    if na > _MAX_NA:
        raise SceneError(f"{label}: NA {na:.4g} exceeds the scalar model limit {_MAX_NA}. Reduce entrance_pupil_mm")
    rho = sine / na
    # Conserve incident power in each angular annulus as the exit angles change nonlinearly.
    amplitude = np.sqrt(np.gradient(entrance**2, rho**2, edge_order=2))
    wavelength_mm = nm * 1e-6
    waves = (rays.opd - rays.opd[0] + rays.y * sine) / wavelength_mm
    slope = float(np.max(np.abs(np.diff(waves) / np.diff(rho))))
    if not np.isfinite(amplitude).all() or not slope <= _MAX_SLOPE or np.max(np.diff(rho)) > 0.002:
        raise SceneError(f"{label}: pupil varies too quickly for the imaging grid (maximum phase slope "
                         f"{slope:.4g} waves per radius, limit {_MAX_SLOPE:g}). Move the image closer to "
                         "focus or reduce entrance_pupil_mm")
    pupil = amplitude * np.exp(2j * np.pi * waves)
    radius, psf, frequency, mtf = _profiles(rho, pupil, slope)
    cutoff = 2 * na / wavelength_mm
    return {
        "wavelength_nm": nm, "numerical_aperture": na, "cutoff_lp_mm": cutoff,
        "on_axis_relative_intensity": float(psf[0]),
        "radius_um": (radius * wavelength_mm * 1000 / na).tolist(), "psf": psf.tolist(),
        "frequency_lp_mm": (frequency * cutoff).tolist(), "mtf": mtf.tolist(),
    }


def analyze_image(spec: Prescription) -> dict:
    """Separate monochromatic profiles for a uniform circular pupil. No coatings or polarization."""
    try:
        rows = [_image(spec, nm) for nm in spec.wavelengths_nm]
    except ModuleNotFoundError as exc:
        if exc.name not in ("optiland", "scipy"):
            raise
        raise SceneError("Imaging needs Optiland and SciPy, the 'design' extra: pip install \"optomech[design]\" (in a checkout: uv sync --extra design)") from exc
    return {
        "backend": "optiland", "version": version("optiland"), "scipy_version": version("scipy"),
        "pupil_samples": _INTERVALS + 1, "radial_samples_per_wavelength_over_na": _RADIAL_SAMPLES,
        "model": "on-axis scalar diffraction at fixed image plane, uniform incident circular pupil",
        "normalization": "PSF relative to ideal peak at equal power and NA, incoherent MTF relative to zero frequency",
        "wavelengths": rows,
    }
