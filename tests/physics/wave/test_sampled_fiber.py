"""Gaussian projection with power, displacement, phase curvature and defocus controls."""

import importlib.util
import math

import numpy as np
import pytest

from optomech.analysis.diffraction import focus, fresnel
from optomech.analysis.fiber import fiber_overlap
from optomech.scene import SceneError

pytestmark = pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")


def test_fourier_fibre_matches_size_and_displacement():
    x = (np.arange(128) - 63.5) / 16
    field = np.exp(-(x[:, None]**2 + x**2))
    image = focus(field, pitch_mm=1/16, wavelength_nm=500, focal_length_mm=100, padding=4)
    w = .05 / math.pi
    for radius, offset in [(w, 0), (w, w), (2*w, w/2)]:
        result = fiber_overlap(image, 2000*radius, offset_mm=(offset, 0.))
        s = w*w + radius*radius
        expected = (2*w*radius/s)**2 * math.exp(-2*offset**2/s)
        assert result["coupling"] == pytest.approx(expected, abs=1e-6)
        assert result["coupled_power"] == pytest.approx(expected*math.pi/2, abs=2e-6)
    with pytest.raises(SceneError, match="four samples"):
        fiber_overlap(image, 1)
    with pytest.raises(SceneError, match="clearance"):
        fiber_overlap(image, 100, offset_mm=(.4, 0.))


def test_fresnel_defocus_keeps_phase_in_the_overlap():
    x = (np.arange(128)-63.5) * .01
    field = np.exp(-(x[:, None]**2+x**2)/.1**2)
    zr = math.pi*.1**2/.0005
    image = fresnel(field, pitch_mm=.01, wavelength_nm=500, distance_mm=zr)
    assert fiber_overlap(image, 200)["coupling"] == pytest.approx(1/(1+.5**2), abs=1e-8)


def test_aperture_loss_is_separate_from_mode_mismatch():
    image = focus(np.ones((128,128)), pitch_mm=1/32, slit_mm=(1, 2), wavelength_nm=500, focal_length_mm=100,
                  padding=4)
    result = fiber_overlap(image, 60)
    assert 0 < result["coupling"] < 1
    assert result["input_efficiency"] == pytest.approx(result["coupling"] / 8)
