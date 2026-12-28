"""Projection of a coherent scalar field onto the receiving fibre's Gaussian mode."""

from __future__ import annotations

import math

import numpy as np

from ..scene import Element
from .angular import AngularGrid


def fiber_overlap(field: np.ndarray | tuple[np.ndarray, ...], grid: AngularGrid, element: Element, x: np.ndarray, y: np.ndarray,
                  *, reference_power: float) -> dict:
    """The field includes the detector aperture. The mode extends across the whole plane.

    x and y are detector-local coordinates in mm. The fraction uses coherent port
    power. The sum of individual path powers only sets the cancellation threshold.
    """
    if element.mode_field is None:
        return {}
    diameter = float(element.mode_field.diameter_mm(grid.wavelength_nm)[0])
    out: dict = {"mode_field_diameter_mm": diameter}

    def unavailable(reason: str) -> dict:
        grid.diagnostics.append(f"Fibre coupling unavailable at '{element.name}'. {reason}")
        return {**out, "coupling_error": reason}

    if diameter < 4 * grid.pitch_mm:
        return unavailable(f"The {diameter:g} mm mode diameter spans fewer than four samples. "
                           "Increase samples at fixed detector window size.")
    if grid.unresolved:
        return unavailable("The field is unresolved along the path. Check grid width, pitch and padding.")
    radius = diameter / 2
    mode = np.exp(-(x*x + y*y) / radius**2)
    norm = float(np.einsum("ij,ij->", mode, mode)) * grid.pitch_mm**2
    # Check the integral against the infinite plane before using the sampled norm.
    # A shifted or truncated mode must not be renormalized into a perfect match.
    if abs(norm / (math.pi * radius**2 / 2) - 1) > 2e-8:
        return unavailable("The fibre mode reaches outside the grid. Increase the detector window and samples together.")
    components = field if isinstance(field, tuple) else (field,)
    power = math.fsum(grid.power(c) for c in components)
    scale = grid.pitch_mm**2 / math.sqrt(norm)
    coupled = math.fsum(abs(np.einsum("ij,ij->", c, mode) * scale)**2 for c in components)
    if not math.isfinite(coupled) or coupled > power * (1 + 1e-10):
        return unavailable("The projection is inconsistent with the sampled power. Refine the grid.")
    out["coupled_power"] = min(power, coupled)
    if power <= 1e-12 * reference_power:
        return unavailable("The port is dark or nearly cancelled. The coupled fraction is ill-conditioned.")
    out["coupling"] = out["coupled_power"] / power
    return out
