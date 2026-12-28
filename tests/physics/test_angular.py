"""Complex field propagation against plane-wave and Gaussian solutions."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.wave.angular import AngularGrid


def test_helmholtz_phase_and_evanescent_decay():
    # Exact periodic modes. The first has a large inclination, the second a
    # transverse wave number above k, so only the latter should lose power.
    grid = AngularGrid(.01, 64, 500, padding=1)
    phase = 2j * math.pi * grid.x / grid.width_mm
    inclined = np.exp(12 * phase + 6 * phase[:, None])
    near = np.exp(24 * phase + 0 * phase[:, None])
    z = .00027
    kz = 2 * math.pi * z / .0005
    expected = (inclined * np.exp(1j * kz * math.sqrt(1 - .6**2 - .3**2))
                + near * np.exp(-kz * math.sqrt(1.2**2 - 1)))
    np.testing.assert_allclose(grid.propagate(inclined + near, z), expected, atol=1e-13)
    assert any("Evanescent" in note for note in grid.diagnostics)


def test_padded_gaussian_agrees_with_paraxial_limit_at_one_rayleigh_range():
    grid = AngularGrid(1.29, 129, 500)
    waist, lam = .1, .0005
    z = math.pi * waist**2 / lam
    rho = (grid.x**2 + grid.x[:, None]**2) / waist**2
    actual = grid.propagate(np.exp(-rho), z)
    paraxial = np.exp(2j * math.pi * z / lam - rho / (1 + 1j)) / (1 + 1j)
    np.testing.assert_allclose(actual, paraxial, atol=5e-7)
    assert grid.power(actual) == pytest.approx(math.pi * waist**2 / 2, rel=1e-12)
    assert not grid.diagnostics


def test_undersampled_tilt_and_insufficient_padding_are_reported():
    grid = AngularGrid(1, 64, 500)
    grid.propagate(np.tile((-1.)**np.arange(64), (64, 1)), 100)
    assert any("Nyquist" in note for note in grid.diagnostics)
    assert any("wrap" in note for note in grid.diagnostics)
    with pytest.raises(SceneError, match="2048"):
        AngularGrid(1, 2048, 500)
