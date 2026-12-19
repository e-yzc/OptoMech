"""HCIPy free-space propagation checked against the complex Gaussian and a square slit."""

import importlib.util
import math

import numpy as np
import pytest

from optomech.analysis.diffraction import fresnel
from optomech.scene import SceneError

pytestmark = pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")


def test_gaussian_complex_field_at_one_rayleigh_range():
    n, pitch, waist, lam = 128, .01, .1, .0005
    z = math.pi * waist**2 / lam
    axis = (np.arange(n) - 63.5) * pitch
    r2 = axis[:, None]**2 + axis**2
    field = np.exp(-r2 / waist**2)
    result = fresnel(field, pitch_mm=pitch, wavelength_nm=500, distance_mm=z)
    expected = np.exp(2j*math.pi*z/lam) / (1+1j) * np.exp(-r2 / (waist**2 * (1+1j)))
    np.testing.assert_allclose(result.axis_mm, axis)
    np.testing.assert_allclose(result.field, expected, atol=2e-9)
    assert result.power == pytest.approx(math.pi * waist**2 / 2, rel=1e-10)
    assert result.boundary_power_fraction < 1e-10


def test_square_slit_against_fresnel_integrals_and_padding():
    from scipy.special import fresnel as integrals

    # Two separable one-dimensional Fresnel integrals for a 0.4 mm square at 50 mm.
    pitch, z, lam = .005, 50, .0005
    images = [fresnel(np.ones((256, 256)), pitch_mm=pitch, wavelength_nm=500,
                      distance_mm=z, padding=q, slit_mm=(.4, .4)) for q in (4, 6)]
    result = images[0]
    assert images[1].power == pytest.approx(result.power, rel=.001)
    x = result.axis_mm
    scale = math.sqrt(2 / (lam*z))
    s1, c1 = integrals((.2 - x) * scale)
    s0, c0 = integrals((-.2 - x) * scale)
    intensity = ((c1-c0)**2 + (s1-s0)**2) / 2
    np.testing.assert_allclose(result.irradiance[96:160, 128], intensity[96:160] * intensity[128], atol=.004)
    assert result.transmitted_power == pytest.approx(.16)
    assert 0 < result.power < result.transmitted_power


def test_fresnel_refuses_aliased_transfer_and_unpadded_grid():
    for z, q in [(0, 2), (1, 1), (1000, 4)]:
        with pytest.raises(SceneError):
            fresnel(np.ones((64, 64)), pitch_mm=.01, wavelength_nm=500, distance_mm=z, padding=q)
