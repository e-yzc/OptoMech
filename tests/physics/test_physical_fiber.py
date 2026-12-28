"""Analytic controls for the scalar fibre projection."""

import math

import numpy as np
import pytest
from physics_bench import det, gaussian

from optomech import scene_from_dict
from optomech.wave.angular import AngularGrid
from optomech.wave.physical_fiber import fiber_overlap


def _receiver():
    table = dict(wavelengths_nm=[600, 666], values=[.1, .2])
    return scene_from_dict(dict(sources=[gaussian(.1)],
                                elements=[dict(det(10), mode_field_diameter=table)])).elements[0]


def test_displaced_mode_with_a_tilted_gaussian_and_destructive_interference():
    grid = AngularGrid(1, 128, 633)
    x, y = np.meshgrid(grid.x, grid.x)
    w, radius, offset, slope = .1, .075, .04, 20.
    field = np.exp(-(x*x + y*y) / w**2 + 1j * slope * y)
    power = grid.power(field)
    receiver = _receiver()
    out = fiber_overlap(field, grid, receiver, x - offset, y, reference_power=power)
    s = w*w + radius*radius
    eta = (2*w*radius/s)**2 * math.exp(-2*offset**2/s - (slope*w*radius)**2 / (2*s))
    assert out["mode_field_diameter_mm"] == pytest.approx(2*radius)
    assert out["coupling"] == pytest.approx(eta, abs=1e-12)
    assert out["coupled_power"] == pytest.approx(eta * math.pi*w*w/2, rel=1e-12)
    dark = fiber_overlap(field * 1e-8, grid, receiver, x - offset, y, reference_power=power)
    assert "coupling" not in dark and "coupling_error" in dark
    assert dark["coupled_power"] == pytest.approx(eta * power * 1e-16, abs=1e-28)


def test_truncated_and_unresolved_modes_are_not_normalized_into_a_match():
    receiver = _receiver()
    for n, shift in [(128, .49), (16, 0.)]:
        grid = AngularGrid(1, n, 633)
        x, y = np.meshgrid(grid.x - shift, grid.x)
        field = np.exp(-(x*x + y*y) / .075**2)
        out = fiber_overlap(field, grid, receiver, x, y, reference_power=grid.power(field))
        assert "coupling" not in out and "coupled_power" not in out
        assert out["coupling_error"] in grid.diagnostics[0]
