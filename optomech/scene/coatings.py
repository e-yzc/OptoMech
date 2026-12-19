"""Validate two-sided, flux-normalized plate coating tables without importing the external solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..parts.materials import refractive_index, valid_range_um
from .values import SceneError


@dataclass(frozen=True)
class PlateCoating:
    wavelengths: tuple[float, ...]
    intervals: int
    # Flattened wavelength, side, angle, coefficient. Tuples keep pose copies comparable.
    coefficients: tuple[float, ...]


def plate_table(data, substrate: str | float, who: str) -> PlateCoating:
    """One complex reflection and transmission coefficient per side, angle and polarization."""
    keys = {"wavelengths_nm", "substrate_indices", "front", "back"}
    if not isinstance(data, dict) or set(data) != keys:
        raise SceneError(f"{who}: tmm needs the complete coating table with {sorted(keys)}")

    def numbers(key: str) -> np.ndarray:
        try:
            arr = np.asarray(data[key])
            if arr.dtype.kind in "iuf" and np.isfinite(arr).all():
                return arr.astype(float)
        except (ValueError, TypeError, OverflowError):
            pass
        raise SceneError(f"{who}: tmm.{key} needs a rectangular array of finite numbers")

    wl = numbers("wavelengths_nm")
    if wl.ndim != 1 or not wl.size or wl[0] <= 0 or not (np.diff(wl) > 0).all():
        raise SceneError(f"{who}: tmm wavelengths_nm must be positive and strictly increasing")
    band = valid_range_um(substrate)
    if band is not None and (wl[0] / 1000 < band[0] or wl[-1] / 1000 > band[1]):
        raise SceneError(f"{who}: tmm samples must lie in the {band[0]*1000:g}-{band[1]*1000:g} nm substrate band")
    indices = numbers("substrate_indices")
    if (indices.shape != wl.shape or not (indices > 1).all()
            or not np.allclose(indices, refractive_index(substrate, wl / 1000), rtol=1e-8, atol=1e-10)):
        raise SceneError(f"{who}: regenerate tmm for substrate {substrate!r} at the given wavelengths")
    front, back = numbers("front"), numbers("back")
    if (front.shape != back.shape or front.ndim != 3 or front.shape[0] != wl.size or front.shape[2] != 8
            or not 3 <= front.shape[1] <= 4097 or front.shape[0] * front.shape[1] > 65536):
        raise SceneError(f"{who}: tmm front and back need matching [wavelength][angle][8] arrays "
                         "with 3 to 4097 angles and at most 65536 samples per side")
    both = np.stack((front, back), axis=1)
    if np.any(np.abs(both) > 1.00000001) or np.any(
            (both.reshape(-1, 2, 2, 2) ** 2).sum(axis=(1, 3)) > 1 + 1e-8):
        raise SceneError(f"{who}: tmm reflected plus transmitted power must not exceed 1 for either polarization")
    return PlateCoating(tuple(wl.tolist()), front.shape[1] - 1, tuple(both.ravel().tolist()))
