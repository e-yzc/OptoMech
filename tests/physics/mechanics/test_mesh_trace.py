"""Prescribed pupil transport through shared native intersection and interaction code."""

import math

import numpy as np

from optomech.scene import Aperture, Surface
from optomech.wave.mesh_trace import trace_mesh


def test_oblique_mirror_folds_a_rectangular_pupil():
    # The mirror plane x - z = 10 reflects +x into +z. Its clear half width
    # along the incidence plane projects to sqrt(2) mm on the launch plane.
    c = math.sqrt(.5)
    frame = ((0., 1., 0.), (c, 0., c), (c, 0., -c))
    mirror = Surface("M", "M", "mirror", (10, 0, 0), frame, math.hypot(1, 2),
                     aperture=Aperture("rectangle", (1., 2.)), reflectance=.81)
    y, z = np.meshgrid([-.8, 0., 1.1], [-1.5, -.2, 1.3])
    origins = np.stack((np.zeros_like(y), y, z), axis=-1)
    hit, out, opl, power, valid = trace_mesh([mirror], origins, np.array([1., 0., 0.]), 633)
    expected = (abs(y) <= 1) & (abs(z) <= math.sqrt(2))
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_allclose(power, .81 * expected)
    np.testing.assert_allclose(opl[valid], 10 + z[valid])
    np.testing.assert_allclose(hit[valid], np.stack((10 + z, y, z), axis=-1)[valid])
    np.testing.assert_allclose(out[valid], np.tile([0., 0., 1.], (valid.sum(), 1)), atol=1e-15)
