"""Check optical path propagation against independent scalar diffraction results."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, gaussian, ideal

from optomech import physical_optics, scene_from_dict, trace_report


def test_pinhole_at_gaussian_focus_counts_diffracted_light():
    # Geometric rays cross at the centre. The finite waist only partly fits.
    radius, f, w = .06, 100, .25
    stop = dict(name="hole", type="block", aperture={"annulus": [2 * radius, 5]},
                position=[2 * f, 0, 0], axis=[1, 0, 0])
    scene = scene_from_dict(dict(sources=[gaussian(w, rays=256)], elements=[ideal(f, f), stop, det(205)],
                                 field=dict(model="physical", source="src", detector="det", width_mm=3, samples=512)))
    report = trace_report(scene)
    waist = .000633 * f / (math.pi * w)
    expected = 1 - math.exp(-2 * (radius / waist)**2)
    assert report["detectors"]["det"]["power"] == pytest.approx(1.)
    physical = report["physical"]
    assert physical["path"][1]["power"] == pytest.approx(expected, abs=.01)
    assert physical["power"] == pytest.approx(expected, abs=.01)


def test_phase_ramp_and_fold_transport_the_field_frame():
    mirror = dict(name="fold", type="mirror", diameter=6, position=[20, 0, 0], yaw_deg=135, reflectance=.8)
    ramp = dict(name="ramp", type="phase_plate", reflects=False, diameter=6, position=[20, 10, 0], axis=[0, 1, 0],
                phase={"ramp": {"period_um": 100}}, efficiency=.5)
    scene = scene_from_dict(dict(sources=[gaussian(.18, rays=256)], elements=[mirror, ramp, det(20, 60, axis=(0, 1, 0))]))
    result = physical_optics(scene, "det", source="src", width_mm=2, samples=128)
    # Grid x reflects from +y to +x. Plate x is -x, so the spot moves left.
    assert result.report["x_axis_world"] == pytest.approx([1., 0., 0.])
    assert result.report["centroid_mm"] == pytest.approx([-50 * .633 / 100, 0.], abs=1e-5)
    assert result.report["power"] == pytest.approx(.4, abs=1e-8)


def test_flat_top_first_airy_minimum_and_encircled_energy():
    src = dict(CHIEF_ONLY, diameter=1, wavelength_nm=500, rays=256)
    scene = scene_from_dict(dict(sources=[src], elements=[ideal(.001, 100), det(100.001)]))
    out = physical_optics(scene, "det", source="src", width_mm=2, samples=384)
    r = np.hypot(out.x_mm, out.x_mm[:, None])
    minimum = 1.21967 * .0005 * 100
    intensity = np.abs(out.field)**2
    assert intensity[np.abs(r - minimum) < .001].max() < .001 * intensity.max()
    assert intensity[r < minimum].sum() * (2 / 384)**2 == pytest.approx(.8378, abs=.003)
