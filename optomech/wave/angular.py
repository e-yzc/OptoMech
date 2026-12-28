"""Scalar angular spectrum propagation in homogeneous media on a fixed, pixel-centred grid."""

from __future__ import annotations

import math

import numpy as np

from ..scene import SceneError, _is_number


def _norm2(a: np.ndarray) -> float:
    # No flattening copy of a crop from a larger, padded plane.
    return float(np.einsum("ij,ij->", a.real, a.real) + np.einsum("ij,ij->", a.imag, a.imag))


class AngularGrid:
    """Complex amplitudes in sqrt(power)/mm, increasing y along rows, x along columns.

    Each propagation zero-pads the input, advances all spatial frequencies with
    exp(+i kz z) and returns the original window. Power leaving this window is
    lost on the next step. Increase the width *and* samples to retain it.
    """

    def __init__(self, width_mm: float, samples: int, wavelength_nm: float, padding: int = 2):
        if type(samples) is not int or samples < 8:
            raise SceneError("samples must be an integer of at least 8 per side")
        if type(padding) is not int or padding < 1 or samples * padding > 2048:
            raise SceneError("padding must be a positive integer with samples * padding at most 2048")
        if not _is_number(width_mm) or width_mm <= 0 or not _is_number(wavelength_nm) or wavelength_nm <= 0:
            raise SceneError("width_mm and wavelength_nm must be positive finite numbers")
        self.width_mm = width_mm
        self.samples = samples
        self.wavelength_nm = wavelength_nm
        self.padding = padding
        self.pitch_mm = width_mm / samples
        if self.pitch_mm**2 == 0 or wavelength_nm * 1e-6 == 0:
            raise SceneError("Field pitch or wavelength is too small to represent in mm")
        self.x = (np.arange(samples) - (samples - 1) / 2) * self.pitch_mm
        self.diagnostics: list[str] = []
        # Severe wrap or clipping can produce a plausible but false mode match.
        self.unresolved = False
        if padding == 1:
            self.diagnostics.append("Without padding the field is periodic. Use padding of at least 2 to check for wrap.")

    def _field(self, field: np.ndarray) -> np.ndarray:
        try:
            a = np.asarray(field, dtype=np.complex128)
        except (ValueError, TypeError, OverflowError):
            raise SceneError("field must be a square numeric array") from None
        if a.shape != (self.samples, self.samples) or not np.isfinite(a).all():
            raise SceneError(f"field must contain {self.samples} × {self.samples} finite amplitudes")
        return a

    def power(self, field: np.ndarray) -> float:
        """Integral of the squared amplitude within the sampled window."""
        power = _norm2(self._field(field)) * self.pitch_mm**2
        if not math.isfinite(power):
            raise SceneError("Field power exceeds the numerical range")
        return power

    def _transfer(self, spectrum: np.ndarray, z: float, energy: float, index: float) -> None:
        """Apply the Helmholtz transfer function in strips to bound temporary memory."""
        size = len(spectrum)
        wavelength = self.wavelength_nm * 1e-6 / index
        phase = math.tau * z / wavelength
        if not math.isfinite(phase):
            raise SceneError("Propagation phase exceeds the numerical range")
        carrier = np.exp(1j * phase)
        u = np.abs(np.fft.fftfreq(size) * (wavelength / self.pitch_mm))
        nyquist = wavelength / (2 * self.pitch_mm)
        high = aliased = evanescent = 0.
        for start in range(0, size, 64):
            rows = slice(start, start + 64)
            block = spectrum[rows]
            v = u[rows, None]
            r2 = u**2 + v**2
            w = np.sqrt(np.maximum(0., 1 - r2))
            near = r2 > 1
            biggest = np.maximum(u, v)
            # A phase increment over pi per frequency bin gives a lateral
            # shift greater than half the padded width. Test occupied bins.
            wrap = (2 * z * biggest > self.padding * self.width_mm * w) & ~near
            weights = np.abs(block)**2
            high += weights[biggest > .9 * nyquist].sum()
            aliased += weights[wrap].sum()
            evanescent += weights[near].sum()
            # Rationalize w - 1 so tiny diffraction phases survive a long path.
            factor = carrier * np.exp(-1j * phase * r2 / (1 + w))
            factor[near] = np.exp(-phase * np.sqrt(r2[near] - 1))
            block *= factor

        threshold = 1e-4 * energy * size**2  # Parseval for the unscaled forward FFT
        if max(high, aliased) > .01 * energy * size**2:
            self.unresolved = True
        if high > threshold:
            self.diagnostics.append("Field spectrum approaches Nyquist. Increase samples at fixed width_mm.")
        if aliased > threshold:
            self.diagnostics.append(f"Angular spectrum may wrap over {z:g} mm. Increase padding or widen the grid "
                                    "at fixed pitch.")
        if evanescent > threshold:
            self.diagnostics.append("Evanescent components decay with distance. Check sampling and scalar validity.")

    def propagate(self, field: np.ndarray, distance_mm: float, *, index: float = 1.) -> np.ndarray:
        """Advance in a homogeneous medium. Both carrier and diffraction use the in-medium wavelength."""
        if not _is_number(index) or index <= 0:
            raise SceneError("Refractive index must be finite and positive")
        if not _is_number(distance_mm) or distance_mm < 0:
            raise SceneError("distance_mm must be finite and nonnegative")
        a = self._field(field)
        energy = _norm2(a)
        if not math.isfinite(energy):
            raise SceneError("Field power exceeds the numerical range")
        if distance_mm == 0 or energy == 0:
            return a.copy()

        n, size = self.samples, self.samples * self.padding
        # Translation invariance permits all padding on the far side if the
        # crop uses the same origin. Reuse a single full-size complex buffer.
        work = np.zeros((size, size), dtype=np.complex128)
        work[:n, :n] = a
        for axis in (1, 0):
            np.fft.fft(work, axis=axis, out=work)
        self._transfer(work, distance_mm, energy, index)
        for axis in (0, 1):
            np.fft.ifft(work, axis=axis, out=work)
        result = work[:n, :n].copy() if self.padding > 1 else work
        rim = max(1, n // 32)
        edge = max(energy - _norm2(a[rim:-rim, rim:-rim]), _norm2(work) - _norm2(result[rim:-rim, rim:-rim]))
        if edge > .01 * energy:
            self.unresolved = True
        if edge > 1e-4 * energy:
            self.diagnostics.append(f"Field power reaches or leaves the grid edge over {distance_mm:g} mm. "
                                    "Increase width_mm and samples together.")
        return result
