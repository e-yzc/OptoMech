"""Independent phase, normalization and sampling checks on scaled propagation."""

import math

import numpy as np
import pytest

from optomech.wave.angular import AngularGrid
from optomech.wave.scaled import fourier, scaled_fresnel


def test_scaled_fourier_matches_direct_sum_off_centre():
    x = np.linspace(-.1, .7, 67)
    f = np.linspace(8., -4., 42)
    field = np.exp(3j * x - 5 * x[:, None]**2 + 2 * x * x[:, None])
    kernel = np.exp(-2j * math.pi * np.outer(f, x)) * (x[1] - x[0])
    np.testing.assert_allclose(fourier(field, x, f), kernel @ field @ kernel.T, atol=2e-14)


def test_scaled_gaussian_in_glass_and_alias_guard():
    start = AngularGrid(.8, 128, 633)
    end = AngularGrid(1.6, 159, 633)
    waist, n = .08, 1.5
    wavelength = start.wavelength_nm * 1e-6 / n
    z = 2 * math.pi * waist**2 / wavelength
    field = np.exp(-(start.x**2 + start.x[:, None]**2) / waist**2)
    actual = scaled_fresnel(field, start, end, z, index=n)
    q = 1 + 2j
    expected = np.exp(2j * math.pi * z / wavelength - (end.x**2 + end.x[:, None]**2) / (waist**2 * q)) / q
    np.testing.assert_allclose(actual, expected, atol=3e-12)
    assert end.power(actual) == pytest.approx(start.power(field), rel=1e-12)
    assert not end.unresolved and not end.diagnostics
    scaled_fresnel(field, start, end, z/100, index=n)
    assert end.unresolved and any("Nyquist" in s for s in end.diagnostics)


def test_auto_samples_gaussian_focus_on_a_separate_grid():
    from physics_bench import det, gaussian, ideal

    from optomech import scene_from_dict, trace_report

    waist, f = .4, 100
    scene = scene_from_dict(dict(sources=[gaussian(waist, rays=256)], elements=[ideal(f, f), det(2*f)],
                                 field=dict(model="physical", source="src", detector="det", samples=256)))
    result = trace_report(scene)["physical"]
    assert result["solver"] == "scaled"
    assert result["power"] == pytest.approx(1.)
    diameter = 2 * .000633 * f / (math.pi * waist)
    assert result["d4sigma_mm"] == pytest.approx([diameter, diameter], rel=1e-5)
