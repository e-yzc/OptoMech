"""Closed-form checks of meridional phase, angular throughput and pupil spreading."""

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, window

from optomech import scene_from_dict
from optomech.scene import Surface
from optomech.wave.surface_transport import pupil_map

AXIS = np.array([1., 0., 0.])


def test_parabolic_mirror_collimates_its_focus_and_conserves_angular_flux():
    # A paraboloid maps r = 2f tan(theta/2). Its focus-to-exit-plane
    # path is constant, and the geometric Jacobian is stereographic.
    mirror = Surface("M", "M", "mirror", (10, 0, 0), ((0, 1, 0), (0, 0, -1), (-1, 0, 0)),
                     5., curvature=.05, conic=-1., reflectance=.81)
    p = pupil_map([mirror], AXIS, 10., 633, samples=128)
    t = p.radius_mm / 20
    np.testing.assert_allclose(p.sine, 2*t/(1 + t*t))
    np.testing.assert_allclose(p.exit_sine, 0., atol=1e-14)
    np.testing.assert_allclose(p.opl_mm, 10 + 25/40, atol=1e-13, rtol=0)
    np.testing.assert_allclose(p.amplitude, .9/(10*(1 + t*t)), rtol=1e-13)


def test_oblique_plate_shift_and_fresnel_transmission():
    # The slab displaces the rays by thickness times tan(theta_in_glass).
    scene = scene_from_dict(dict(sources=[CHIEF_ONLY], elements=[window(1.5), det(100)]))
    faces = scene.elements[0].surfaces
    p = pupil_map(faces, AXIS, 45., 633, samples=512)
    si, st = p.sine, p.sine / 1.5
    ci, ct = np.sqrt(1 - si*si), np.sqrt(1 - st*st)
    np.testing.assert_allclose(p.radius_mm, 45*si/ci + 10*st/ct)
    np.testing.assert_allclose(p.opl_mm, 45/ci + 15/ct)
    np.testing.assert_allclose(p.exit_sine, si, atol=1e-14)
    rs = (ci - 1.5*ct)/(ci + 1.5*ct)
    rp = (1.5*ci - ct)/(1.5*ci + ct)
    np.testing.assert_allclose(p.transmission, (1 - (rs*rs + rp*rp)/2)**2)
    # Reusing a scene after a prescription change must invalidate the cached aperture.
    with pytest.raises(ValueError):
        p.radius_mm[0] = 1.
    faces[-1].aperture_radius = 3.
    q = pupil_map(faces, AXIS, 45., 633, samples=512)
    assert q.radius_mm[-1] == pytest.approx(3., abs=1e-6)
