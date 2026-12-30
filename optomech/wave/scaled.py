"""Separable chirp-z quadrature and absolute scalar Fresnel propagation on independent grids."""

from __future__ import annotations

import math

import numpy as np

from .._native import native, workers
from ..scene import SceneError, _is_number
from .angular import AngularGrid


def check_planes(planes, solver, output, samples, wavelength, padding):
    if not isinstance(planes, dict) or not all(isinstance(k, str) and k for k in planes):
        raise SceneError("plane_widths_mm must map element names to positive widths")
    if planes and (solver not in ("auto", "scaled") or output is None):
        raise SceneError("Intermediate widths need solver auto or scaled and an explicit output_width_mm")
    for width in planes.values():
        AngularGrid(width, samples, wavelength, padding)


def _axis(values: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or not 2 <= len(axis) <= 2048 or not np.isfinite(axis).all():
        raise SceneError(f"{name} needs 2 to 2048 finite samples on one axis")
    step = float(axis[-1] - axis[0]) / (len(axis) - 1)
    if not step or not math.isfinite(step) or not np.allclose(np.diff(axis), step, atol=0, rtol=1e-9):
        raise SceneError(f"{name} must be uniformly spaced with a nonzero pitch")
    return axis, step


def fourier(field: np.ndarray, x_mm: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Evaluate ∫ E(x,y) exp(-2πi(fx x + fy y)) dx dy, frequencies in cycles/mm.

    Each axis is uniform, shared by both dimensions. Origins and pitches of the
    input and output are independent, including for even pixel-centred grids.
    """
    x, _ = _axis(x_mm, "x_mm")
    f, _ = _axis(frequencies, "frequencies")
    n = len(x)
    a = np.ascontiguousarray(field, dtype=float if isinstance(field, np.ndarray) and field.dtype.kind == "f" else complex)
    if a.shape != (n, n) or not np.isfinite(a).all():
        raise SceneError(f"field must contain {n} × {n} finite amplitudes")
    return native.field_fourier(a, np.ascontiguousarray(x), np.ascontiguousarray(f), workers())


def scaled_fresnel(field: np.ndarray, start: AngularGrid, end: AngularGrid, distance_mm: float,
                   *, index: float = 1.) -> np.ndarray:
    """Advance a scalar field by Fresnel quadrature. FFT padding is internal to the convolution."""
    if start.wavelength_nm != end.wavelength_nm:
        raise SceneError("Fresnel propagation needs the same vacuum wavelength on both grids")
    if not _is_number(distance_mm) or distance_mm <= 0 or not _is_number(index) or index <= 0:
        raise SceneError("Fresnel propagation needs a positive finite distance and index")
    wavelength = start.wavelength_nm * 1e-6 / index
    span = wavelength * distance_mm
    if not span or not math.isfinite(math.tau * distance_mm / wavelength):
        raise SceneError("Fresnel propagation phase exceeds the numerical range")
    a = np.ascontiguousarray(field, dtype=float if isinstance(field, np.ndarray) and field.dtype.kind == "f" else complex)
    if a.shape != (start.samples, start.samples) or not np.isfinite(a).all():
        raise SceneError(f"field must contain {start.samples} × {start.samples} finite amplitudes")
    if start is not end:
        end.unresolved |= start.unresolved
    try:
        result, aliased, error, quartic = native.scaled_step(
            a, end.samples, start.width_mm, end.width_mm, distance_mm, wavelength, workers())
    except ValueError as exc:
        raise SceneError(str(exc)) from exc
    if aliased:
        end.unresolved = True
        end.diagnostics.append("Scaled Fresnel phase or frequency range exceeds Nyquist. Increase samples.")
    if error > 1e-4:
        end.diagnostics.append("Scaled Fresnel power reaches the grid edge or fails the power check. "
                               "Check both widths and sample counts.")
    if error > .01:
        end.unresolved = True

    # Upper bound on the quartic path correction over the two bright footprints.
    if quartic > .1:
        end.diagnostics.append("Fresnel phase error can exceed 0.1 rad over the illuminated area. "
                               "Check against nonparaxial propagation.")
    return result
