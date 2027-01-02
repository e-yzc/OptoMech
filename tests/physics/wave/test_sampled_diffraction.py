"""Absolute Fourier scaling and independent analytic controls for HCIPy."""

import importlib.util
import math

import numpy as np
import pytest

from optomech.analysis.diffraction import focus
from optomech.scene import SceneError

pytestmark = pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")

PARAMS = dict(wavelength_nm=500, focal_length_mm=100)


def test_slit_power_and_sinc_zeros_with_independent_padding():
    pupil = np.ones((64, 64), complex)
    for pad in (1, 4):
        image = focus(pupil, pitch_mm=4/64, padding=pad, slit_mm=(1, 2), **PARAMS)
        assert image.input_power == pytest.approx(16.)
        assert image.transmitted_power == pytest.approx(2.)
        assert image.power == pytest.approx(2., abs=1e-12)
        assert image.pitch_mm == pytest.approx(.05 / (4 * pad))
        c = 32 * pad
        assert image.irradiance[c, c] == pytest.approx((2 / .05)**2)
        assert image.irradiance[c, c + 4*pad] < 1e-20
        assert image.irradiance[c + 2*pad, c] < 1e-20
        assert image.irradiance[c, c + 2*pad] / image.irradiance[c, c] == pytest.approx((2/math.pi)**2, rel=.005)
    assert np.all(pupil == 1)


def test_phase_ramp_displaces_peak_and_preserves_complex_phase():
    n = 64
    y, x = np.indices((n, n))
    pupil = np.exp(2j * math.pi * (2*x - y) / n)
    a = focus(pupil, pitch_mm=2/n, **PARAMS)
    b = focus(1j*pupil, pitch_mm=2/n, **PARAMS)
    iy, ix = np.unravel_index(a.irradiance.argmax(), a.field.shape)
    assert a.axis_mm[ix] == pytest.approx(.05)
    assert a.axis_mm[iy] == pytest.approx(-.025)
    np.testing.assert_allclose(b.field, 1j*a.field, atol=1e-11)


@pytest.mark.parametrize("n,pad", [(64, 8), (128, 8), (128, 4)])
def test_round_stop_airy_first_dark_ring(n, pad):
    image = focus(np.ones((n, n)), pitch_mm=4/n, padding=pad, diameter_mm=1, **PARAMS)
    assert image.transmitted_power == pytest.approx(math.pi/4, rel=.04)
    assert image.power == pytest.approx(image.transmitted_power, rel=1e-12)
    radius = 1.21966989 * .05
    assert image.encircled_energy(radius) == pytest.approx(.837785, abs=.002)
    c = n * pad // 2
    line = image.irradiance[c, c:]
    first = np.flatnonzero(np.diff(line) > 0)[0]
    # Peak location has half a focal pixel of rounding plus the effective diameter error
    # of the binary pupil. At 16 samples across, its area is 0.8125 instead of pi/4.
    effective_diameter = math.sqrt(4 * image.transmitted_power / math.pi)
    tolerance = image.pitch_mm / 2 + radius * abs(1/effective_diameter - 1)
    assert first * image.pitch_mm == pytest.approx(radius, abs=tolerance)


def test_invalid_and_unresolved_pupils():
    for bad in (dict(padding=0), dict(padding=2048), dict(slit_mm=(0, 1)), dict(diameter_mm=5),
                dict(diameter_mm=.001), dict(slit_mm=(1, 2), diameter_mm=1)):
        with pytest.raises(SceneError):
            focus(np.ones((16, 16)), pitch_mm=.25, **PARAMS, **bad)
