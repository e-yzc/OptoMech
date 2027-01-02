"""Paraxial focal guides in the editor are positioned relative to the optical center."""

import math

import pytest
from physics_bench import CHIEF_ONLY

from optomech import scene_from_dict
from optomech.view.bench.payload import focal_offsets


def _guide(**spec):
    element = dict(name="L", position=[50, 0, 0], axis=[1, 0, 0], diameter=10, **spec)
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [element]})
    return focal_offsets(scene.elements[0], 633)


def test_foci_include_principal_plane_shift_and_flip():
    # R/(n-1) = 100 mm. Through the plane side the glass removes t/n
    # from the back focal distance. The vertices lie 3 mm from center.
    spec = dict(type="lens", r1=50, r2=math.inf, thickness=6, material=1.5)
    assert _guide(**spec) == pytest.approx((-103, 99))
    assert _guide(**spec, flip=True) == pytest.approx((-99, 103))
    assert _guide(**spec, cylinder_deg=0) is None


def test_diverging_ideal_lens_has_virtual_rear_focus():
    assert _guide(type="ideal_lens", focal_length=-50) == (50, -50)
