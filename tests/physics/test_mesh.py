"""Tilted, displaced objective against its paraxial Gaussian limit."""

import math

import pytest
from physics_bench import det, gaussian, monitor, window

from optomech import physical_optics, scene_from_dict


def test_tilted_decentred_lens_at_back_focus():
    y, z, tilt = .025, -.012, .001
    thickness, index, waist = 9., 1.5, .25
    f = 50 / (index - 1)
    lens = dict(name="L", type="lens", position=[f + thickness/2, y, z], axis=[1, tilt, 0],
                material=index, thickness=thickness, diameter=4, r1=50, r2=math.inf)
    detector = det(2*f + thickness*(1 - 1/index))
    scene = scene_from_dict(dict(sources=[gaussian(waist, rays=256)], elements=[lens, detector]))
    report = physical_optics(scene, "det", source="src", samples=256, output_width_mm=.7).report

    assert report["solver"] == "mesh"
    # The lens pivots about its midpoint. The front vertex moves by -tθ/2,
    # and refraction adds the lateral plate shift tθ(1 - 1/n).
    expected_y = y + thickness*tilt*(.5 - 1/index)
    diameter = 2 * .000633 * f / (math.pi * waist)
    assert report["centroid_mm"] == pytest.approx([expected_y, z], abs=2e-6)
    assert report["d4sigma_mm"] == pytest.approx([diameter]*2, rel=.0002)
    assert report["power"] == pytest.approx(.96**2, rel=.0001)


def test_plate_shift_in_a_broad_beam_and_upstream_monitor():
    scene = scene_from_dict(dict(sources=[gaussian(.5, rays=256)],
                                 elements=[monitor(20), window(1.5, yaw=15), det(100)]))
    upstream = physical_optics(scene, "back", source="src", samples=128).report
    assert upstream["solver"] == "angular_spectrum"
    report = physical_optics(scene, "det", source="src", width_mm=6, samples=512).report
    theta = math.radians(15)
    refracted = math.asin(math.sin(theta) / 1.5)
    shift = 10 * math.sin(theta - refracted) / math.cos(refracted)
    assert report["mesh_method"] == "forward"
    assert report["centroid_mm"] == pytest.approx([shift, 0], abs=2e-6)
