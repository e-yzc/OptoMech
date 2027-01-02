"""Vertex-plane transfer against Gaussian and conic solutions."""

import math

import numpy as np
import pytest
from physics_bench import det, gaussian

from optomech import physical_optics, scene_from_dict
from optomech.scene import Surface
from optomech.wave.angular import AngularGrid
from optomech.wave.interfaces import surface_transfer


def test_thick_plano_convex_focus_and_fresnel_power():
    # Radius 50 in n=1.5 gives f=100. Glass of thickness 9 contributes a
    # reduced distance of 6 from the powered surface to the plane face.
    lens = dict(name="L", type="lens", position=[104.5, 0, 0], axis=[1, 0, 0], diameter=4,
                material=1.5, thickness=9, r1=50, r2=math.inf)
    scene = scene_from_dict(dict(sources=[gaussian(.2, rays=256)], elements=[lens, det(203)]))
    out = physical_optics(scene, "det", source="src", width_mm=2, samples=80, tolerance=1e-4, max_samples=160)
    assert out.report["convergence"]["converged"]
    assert out.report["convergence"]["samples"] == [80, 160]
    waist = .000633 * 100 / (math.pi * .2)
    assert out.report["d4sigma_mm"] == pytest.approx([2*waist]*2, rel=1e-4)
    assert out.report["power"] == pytest.approx(.96**2, abs=1e-10)
    assert not out.report["diagnostics"]


def test_curved_mirror_has_signed_round_trip_phase():
    # A paraboloid with R=100 has sag r²/200. Seen against the normal it
    # shortens the round trip by r²/100, the phase of a lens of f=50.
    mirror = Surface("M", "M", "mirror", (0, 0, 0), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
                     1., curvature=.01, conic=-1.)
    grid = AngularGrid(1, 64, 500)
    x, y = np.meshgrid(grid.x, grid.x)
    field = np.ones_like(x, dtype=complex)
    surface_transfer(field, grid, mirror, x, y, -1., 1.)
    np.testing.assert_allclose(field, np.exp(-2j*math.pi * (x*x + y*y) / (.0005 * 100)), atol=1e-12)
