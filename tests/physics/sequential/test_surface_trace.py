"""Closed-form tests for native ordered tracing through a table of individual faces."""
import math

import numpy as np
import pytest

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System


def _trace(faces, count, *, field=(0., 0.), pupil=4.):
    system = System("Test", pupil, [550.], faces, fields_deg=[list(field)])
    prepared = PreparedPrescription(system, rays=count)
    return prepared.trace(detailed=True, batch_size=7)["by_source"]["source_1"]


def test_finite_laminated_window():
    # A point 30 mm ahead of an air stop. Two plane layers meet without an air gap.
    count = 41
    block = _trace([Face(thickness=30), Face(stop=True, thickness=3, semi_diameter=2),
                    Face(thickness=4, material=1.5, semi_diameter=5),
                    Face(thickness=6, material=1.8, semi_diameter=5),
                    Face(thickness=12, semi_diameter=5), Face()], count)
    assert block["hits"] == count
    rows = block["rays"]
    radius = 2 * np.sqrt(np.linspace(0, 1, count))
    # Snell invariant p = n sin(theta) is constant along every ray. Each
    # axial distance t contributes t tan(theta) in radius and nt/cos(theta) in path.
    p = radius / np.hypot(30., radius)
    n = np.array([1., 1.5, 1.8, 1.])[:, None]
    thickness = np.array([33., 4., 6., 12.])[:, None]
    cosine = np.sqrt(1 - (p / n)**2)
    expected_radius = (thickness * p / (n * cosine)).sum(axis=0)
    expected_path = (thickness * n / cosine).sum(axis=0)
    np.testing.assert_allclose(np.hypot(rows[:, 0], rows[:, 1]), expected_radius, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rows[:, 4], cosine[-1], rtol=1e-13)
    np.testing.assert_allclose(rows[:, 6], expected_path, rtol=1e-13)
    # Fresnel reflection of the unpolarized mean at each of the three interfaces.
    ys, yp = n * cosine, n / cosine
    rs = ((ys[1:] - ys[:-1]) / (ys[1:] + ys[:-1]))**2
    rp = ((yp[1:] - yp[:-1]) / (yp[1:] + yp[:-1]))**2
    transmission = np.prod(1 - (rs + rp) / 2, axis=0)
    np.testing.assert_allclose(rows[:, 5] * count, transmission, rtol=1e-12)
    assert block["power"] == pytest.approx(transmission.mean(), abs=1e-13)


def test_stop_behind_glass_sets_entrance_pupil():
    # Seen through a plane entrance face, the paraxial stop depth is t/n.
    # The actual ray then crosses the glass at the exact Snell angle.
    angle = math.radians(15)
    block = _trace([Face(thickness=math.inf), Face(thickness=6, material=1.5, semi_diameter=5),
                    Face(stop=True, thickness=20, semi_diameter=2), Face()], 1, field=(15., 0.))
    assert block["hits"] == 1
    glass_angle = math.asin(math.sin(angle) / 1.5)
    x = (20 - 6 / 1.5) * math.tan(angle) + 6 * math.tan(glass_angle)
    np.testing.assert_allclose(block["rays"][0, :5], [x, 0., math.sin(angle), 0., math.cos(angle)], atol=1e-12, rtol=0)


def test_plane_wave_phase_in_immersion():
    # In a homogeneous medium the optical path gradient across a detector
    # is the transverse component of the wave vector divided by vacuum k.
    n, angle = 1.5, math.radians(15)
    block = _trace([Face(thickness=math.inf, material=n),
                    Face(stop=True, thickness=20, material=n, semi_diameter=3), Face()],
                   41, field=(15., 0.))
    assert block["hits"] == 41
    rows = block["rays"]
    opd = n * math.sin(angle) * (rows[:, 0] - rows[0, 0])
    np.testing.assert_allclose(rows[:, 6] - rows[0, 6], opd, atol=1e-12, rtol=0)


@pytest.mark.parametrize("depth", [6., 60.])
def test_powered_entrance_sets_signed_pupil_depth(depth):
    # Gaussian refraction at a single face, looking back from the stop:
    # 1/z_pupil = n/depth - (n-1)/R. Include both sides of the focal plane.
    n, curvature, a2 = 1.5, .08, .01
    block = _trace([Face(thickness=math.inf),
                    Face(thickness=depth, radius=1 / curvature, a2=a2, material=n, semi_diameter=3),
                    Face(stop=True, thickness=10, semi_diameter=2), Face()], 1, field=(1., 0.))
    expected = 1 / (n / depth - (n - 1) * (curvature + 2 * a2))
    assert block["hits"] == 1
    assert block["entrance_pupil_z_mm"] == pytest.approx(expected, abs=1e-12)


def test_each_aperture_reports_its_own_losses_and_keeps_the_rim():
    # Sample i has r^2 = i/8. Three decreasing clear radii coincide with
    # samples 18, 8 and 2, including a hard aperture on the image itself.
    block = _trace([Face(thickness=math.inf), Face(thickness=2, material=1.5, semi_diameter=3),
                    Face(thickness=2, material=1.5, stop=True, semi_diameter=1.5),
                    Face(thickness=5, semi_diameter=1), Face(semi_diameter=.5)], 33)
    assert (block["hits"], block["clipped"], block["missed"], block["tir"]) == (3, 30, 0, 0)
    np.testing.assert_array_equal(block["rays"][:, 7], [3]*9 + [2]*10 + [1]*14)
    np.testing.assert_array_equal(block["rays"][:, 8], [0]*3 + [1]*30)
    assert block["power"] == pytest.approx((3 / 33) * .96**2, abs=1e-13)


@pytest.mark.parametrize("f,radius,clear", [(20., 2., 3.), (30., 40., 40.)])
def test_quadratic_mirror_has_exact_focus_and_constant_path(f, radius, clear):
    # z = -r^2/(4f) reflects an axial plane wave to (0,0,-f).
    # The distance from any point on the paraboloid to the focus is f - z.
    # The larger mirror reaches z=-13.33 mm, behind the usual launch plane.
    block = _trace([Face(thickness=math.inf),
                    Face(thickness=-f, mirror=True, stop=True, semi_diameter=clear, a2=-1 / (4 * f)),
                    Face()], 67, pupil=2 * radius)
    assert block["hits"] == 67
    rays = block["rays"]
    assert np.all(rays[:, 4] < 0)
    np.testing.assert_allclose(rays[:, :2], 0., atol=1e-10)
    np.testing.assert_allclose(rays[:, 6], max(10., clear) + f, atol=1e-10, rtol=0)
    assert block["power"] == pytest.approx(1., abs=1e-13)


def test_scalar_transmission_and_reflection_preserve_the_incident_medium_at_a_mirror():
    # The selected path folds inside glass. The coated entrance and mirror have
    # specified efficiencies, and the return interface has its bare Fresnel loss.
    block = _trace([Face(thickness=math.inf),
                    Face(thickness=3, material=1.5, stop=True, semi_diameter=3,
                         transmittance=.81, reflectance=.17),
                    Face(thickness=-2, mirror=True, semi_diameter=3, transmittance=.02, reflectance=.90),
                    Face(thickness=-4, semi_diameter=3), Face()], 11)
    assert block["hits"] == 11
    assert block["power"] == pytest.approx(.81 * .90 * .96, abs=1e-13)
    np.testing.assert_allclose(block["rays"][:, 6], 10 + 1.5 * (3 + 2) + 4, atol=1e-12, rtol=0)


def test_coordinate_break_persists_to_detector():
    # The chief ray stays parallel to global z. The detector origin is displaced by
    # (dx,dy) and then advanced 20 mm along the rotated frame's positive z.
    dx, dy, tilt = 1.5, -2., math.radians(10)
    block = _trace([Face(thickness=math.inf), Face(stop=True, thickness=5, semi_diameter=3),
                    Face(coordinate_break=True, thickness=20, tilt_deg=[0., 10., 0.], decenter_mm=[dx, dy]),
                    Face()], 1)
    assert block["hits"] == 1
    c, s = math.cos(tilt), math.sin(tilt)
    expected = [-(dx + 20 * s) / c, -dy, -s, 0., c]
    np.testing.assert_allclose(block["rays"][0, :5], expected, atol=1e-12, rtol=0)
    assert block["mean_opl_mm"] == pytest.approx(15 + (20 + dx * s) / c, abs=1e-12)


def test_tilt_on_one_face_leaves_the_following_plane_in_place():
    # Plane wedge. At the first face the transmitted ray bends toward the
    # tilted normal. At the second face the incidence angle is the global tilt.
    tilt = math.radians(10)
    block = _trace([Face(thickness=math.inf), Face(stop=True, thickness=2, semi_diameter=3),
                    Face(thickness=4, material=1.5, semi_diameter=4, tilt_deg=[0., 10., 0.]),
                    Face(thickness=10, semi_diameter=4), Face()], 1)
    assert block["hits"] == 1
    theta = tilt - math.asin(math.sin(tilt) / 1.5)
    out = math.asin(1.5 * math.sin(theta))
    expected = [4 * math.tan(theta) + 10 * math.tan(out), 0., math.sin(out), 0., math.cos(out)]
    np.testing.assert_allclose(block["rays"][0, :5], expected, atol=1e-12, rtol=0)


def test_tilted_exit_in_total_internal_reflection():
    # Every incident ray is parallel to z in the glass. The local incidence
    # exceeds asin(1 / 1.5), and the clear aperture contains the full footprint.
    block = _trace([Face(thickness=math.inf), Face(stop=True, thickness=6, material=1.5, semi_diameter=3),
                    Face(thickness=8, semi_diameter=4, tilt_deg=[0., 50., 0.]), Face()], 17)
    assert (block["hits"], block["clipped"], block["missed"], block["tir"]) == (0, 0, 0, 17)
    assert block["power"] == 0
    np.testing.assert_array_equal(block["rays"][:, 7:], np.tile([1, 3], (17, 1)))
