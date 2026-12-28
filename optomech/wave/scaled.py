"""Separable chirp-z quadrature and absolute scalar Fresnel propagation on independent grids."""

from __future__ import annotations

import math

import numpy as np

from ..scene import SceneError, _is_number
from .angular import AngularGrid, _norm2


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
    x, dx = _axis(x_mm, "x_mm")
    f, df = _axis(frequencies, "frequencies")
    n, m = len(x), len(f)
    a = np.asarray(field, dtype=complex)
    if a.shape != (n, n) or not np.isfinite(a).all():
        raise SceneError(f"field must contain {n} × {n} finite amplitudes")

    # Factor exp(-2πi dx df j k) using 2jk = j² + k² - (j-k)².
    # The convolution needs lags -(n-1) through m-1, without circular overlap.
    size = 1 << (n + m - 2).bit_length()
    j, k = np.arange(n), np.arange(m)
    c = math.pi * dx * df
    pre = abs(dx) * np.exp(-1j * j * (math.tau * dx * f[0] + c * j))
    post = np.exp(-1j * (math.tau * x[0] * f + c * k**2))
    kernel = np.zeros(size, dtype=complex)
    kernel[:m] = np.exp(1j * c * k**2)
    kernel[1-n:] = np.exp(1j * c * j[:0:-1]**2)
    kernel = np.fft.fft(kernel)
    work = np.empty((64, size), dtype=complex)

    def rows(data: np.ndarray) -> np.ndarray:
        out = np.empty((len(data), m), dtype=complex)
        for first in range(0, len(data), len(work)):
            strip = data[first:first + len(work)]
            buf = work[:len(strip)]
            np.multiply(strip, pre, out=buf[:, :n])
            buf[:, n:] = 0
            np.fft.fft(buf, out=buf)
            buf *= kernel
            np.fft.ifft(buf, out=buf)
            np.multiply(buf[:, :m], post, out=out[first:first + len(strip)])
        return out

    return rows(rows(a).T).T


def _chirp(field: np.ndarray, grid: AngularGrid, span: float) -> tuple[np.ndarray, float, bool]:
    """Quadratic phase factor, illuminated radius and phase sampling *before* wrapping."""
    phase = (math.pi / span) * grid.x**2
    threshold = .01 * float(np.abs(field).max())
    radius_sq = 0.
    aliased = False
    for first in range(0, len(field), 64):
        # One row overlaps the next strip to check the intervening phase step.
        strip = field[first:first + 65]
        bright = np.abs(strip) > threshold
        i, j = np.nonzero(bright)
        if not len(i):
            continue
        radius_sq = max(radius_sq, float(np.max(grid.x[first + i]**2 + grid.x[j]**2)))
        for a, b, mask, delta in (
            (strip[:, 1:], strip[:, :-1], bright[:, 1:] & bright[:, :-1], np.diff(phase)),
            (strip[1:], strip[:-1], bright[1:] & bright[:-1], np.diff(phase[first:first+65])[:, None]),
        ):
            difference = np.angle(a * b.conj()) + delta
            if np.any(mask & (np.abs(difference) >= math.pi)):
                aliased = True
    return np.exp(1j * phase), math.sqrt(radius_sq), aliased


def _interior(field: np.ndarray, grid: AngularGrid) -> float:
    rim = max(1, grid.samples // 32)
    return _norm2(field[rim:-rim, rim:-rim]) * grid.pitch_mm**2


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
    incident = start.power(field)
    if start is not end:
        end.unresolved |= start.unresolved
    if not incident:
        return np.zeros((end.samples, end.samples), complex)

    # Integral convention exp(+ikz)/(i λ z), with both quadratic phases retained.
    before, r1, alias1 = _chirp(field, start, span)
    pupil = field * before
    pupil *= before[:, None]
    result = fourier(pupil, start.x, end.x / span)
    del pupil
    after, r2, alias2 = _chirp(result, end, span)
    result *= after
    result *= (after * (np.exp(1j * math.tau * distance_mm / wavelength) / (1j * span)))[:, None]
    power = end.power(result)

    if alias1 or alias2 or max(start.pitch_mm * end.width_mm, end.pitch_mm * start.width_mm) > span * (1 + 1e-12):
        end.unresolved = True
        end.diagnostics.append("Scaled Fresnel phase or frequency range exceeds Nyquist. Increase samples.")
    edge = max(incident - _interior(field, start), power - _interior(result, end))
    error = max(abs(power - incident), edge) / incident
    if error > 1e-4:
        end.diagnostics.append("Scaled Fresnel power reaches the grid edge or fails the power check. "
                               "Check both widths and sample counts.")
    if error > .01:
        end.unresolved = True

    # Upper bound on the quartic path correction over the two bright footprints.
    if math.tau / (8 * span) * ((r1 + r2)**2 / distance_mm)**2 > .1:
        end.diagnostics.append("Fresnel phase error can exceed 0.1 rad over the illuminated area. "
                               "Check against nonparaxial propagation.")
    return result
