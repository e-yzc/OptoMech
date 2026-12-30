"""Complex field propagation against plane-wave and Gaussian solutions."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.wave.angular import AngularGrid


@pytest.mark.parametrize("samples", [63, 64])
def test_helmholtz_phase_and_evanescent_decay(samples):
    # Both signs of each spatial frequency share a phase. DC and the even
    # grid's Nyquist bin are self-reflected and must be advanced only once.
    grid = AngularGrid(.01, samples, 500, padding=1)
    phase = 2j * math.pi * grid.x / grid.width_mm
    inclined = np.exp(12 * phase - 6 * phase[:, None]) + .25j * np.exp(-12 * phase + 6 * phase[:, None])
    edge = samples // 2
    near = np.exp(-edge * phase + 0 * phase[:, None])
    z = .00027
    kz = 2 * math.pi * z / .0005
    expected = (np.exp(1j * kz) + inclined * np.exp(1j * kz * math.sqrt(1 - .6**2 - .3**2))
                + near * np.exp(-kz * math.sqrt((edge / 20)**2 - 1)))
    np.testing.assert_allclose(grid.propagate(1 + inclined + near, z), expected, atol=1e-13, rtol=0)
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


def test_complex_fft_rectangular_pupil_and_inverse():
    from optomech.wave.fft import transform

    field = np.zeros((17, 23), dtype=complex)
    field[4, 7] = 1 + 2j
    expected = (1 + 2j) * np.exp(-2j * math.pi * (np.arange(17)[:, None] * 4/17 + np.arange(23) * 7/23))
    original = field.copy()
    np.testing.assert_allclose(transform(field), expected, atol=4e-14, rtol=0)
    np.testing.assert_allclose(transform(field, inverse=True), original, atol=2e-15, rtol=0)
