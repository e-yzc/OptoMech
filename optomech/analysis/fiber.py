"""Coherent projection onto a scalar Gaussian fibre mode with HCIPy."""

from __future__ import annotations

import math

from ..scene import SceneError
from .diffraction import Focus, _backend, _positive


def _project(grid, field, wavelength, diameter, position=(0., 0.)) -> float:
    """HCIPy normalizes the mode on this grid. Keep the incident field's absolute power."""
    h = _backend()
    mode = h.make_gaussian_fiber_mode(diameter)
    injector = h.SingleModeFiberInjection(grid, mode, position=position)
    incoming = h.Wavefront(h.Field(field.ravel(), grid), wavelength)
    power = float(injector.forward(incoming).total_power)
    if not math.isfinite(power):
        raise SceneError("nonfinite fibre projection. Refine the sampling and check the field")
    return power


def fiber_overlap(image: Focus, mfd_um: float, *, offset_mm: tuple[float, float] = (0., 0.)) -> dict:
    """Project the complex observation plane onto a flat, normally incident fibre mode.

    The denominator is all power transmitted by the stop, including light outside a
    cropped Fresnel window. Input efficiency also includes the stop's loss.
    """
    diameter = _positive(mfd_um, "mfd_um") / 1000
    if (not isinstance(offset_mm, (tuple, list)) or len(offset_mm) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in offset_mm)):
        raise SceneError("offset_mm needs two finite coordinates in the observation plane")
    radius = diameter / 2
    if radius < 2 * image.pitch_mm:
        raise SceneError(f"mfd_um {mfd_um:g} spans fewer than four samples at {image.pitch_mm:g} mm pitch. "
                         "Increase padding for a Fourier focus or increase samples for Fresnel propagation")
    axis = image.axis_mm
    if any(min(x - axis[0], axis[-1] - x) < 3 * radius for x in offset_mm):
        raise SceneError("the fibre mode needs three radii of clearance to every grid edge. "
                         "Widen the Fresnel window or increase Fourier pupil samples")
    h = _backend()
    n = len(axis)
    grid = h.make_pupil_grid(n, n * image.pitch_mm)
    # HCIPy pupil grids straddle zero. A Fourier grid has a sample at zero instead.
    if image.distance_mm is None:
        grid = grid.shifted([-image.pitch_mm / 2] * 2)
    power = _project(grid, image.field, image.wavelength_nm * 1e-6, diameter, offset_mm)
    return dict(mfd_um=mfd_um, offset_mm=list(offset_mm), coupled_power=power,
                coupling=power / image.transmitted_power, input_efficiency=power / image.input_power)
