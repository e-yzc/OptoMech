"""Closed-form checks for moving optical surfaces in installed supports."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, lens, mirror, mounted, mounted_scene

from optomech import SceneError, scene_from_dict, trace
from optomech.scene import Nominal
from optomech.scene.articulation import adjustment_limits

_TABLE = {"part": "GT-4560", "corner": [-150, -225]}
_STACK = {"post": "GP-25", "post_holder": "GH-40", "base": "GB-60"}


@pytest.mark.parametrize("turn", [-2., 1., 4.])
def test_adjuster_at_pivot_turns_reflection_twice(turn):
    fold = {**mirror(), "yaw_deg": 135, "adjust_yaw_deg": turn}
    sensor = {"name": "cam", "type": "detector", "position": [100, 100, 75], "axis": [0, 1, 0], "diameter": 50}
    scene = mounted_scene([fold, sensor])
    result = trace(scene)
    assert result.seg_end[-1] == pytest.approx([100 - 100*math.tan(math.radians(2*turn)), 100, 75])
    assert scene.elements[0].position == (100., 0., 75.)


def test_swivel_rotates_around_the_post_and_not_the_mirror():
    # BB1-E02 is seated 7 - 6 = 1 mm below the KM100 face. Its post
    # is 16 mm behind that face, hence a 15 mm orbit for the vertex.
    el = mounted_scene([{**mirror(), "adjust_post_deg": 90, "adjust_height_mm": 2}]).elements[0]
    assert el.install_position == (100., 0., 75.)
    assert el.position == pytest.approx([115., -15., 77.])
    assert el.axis == pytest.approx([0., -1., 0.], abs=1e-12)
    assert el.surfaces[0].origin == el.position


def test_carriage_axes_follow_post_and_translate_all_lens_faces():
    optic = {"name": "L", "type": "lens", "position": [100, 0, 75], "axis": [1, 0, 0], "diameter": 25.4,
             "r1": 150, "r2": -150, "thickness": 5, "material": 1.5, "mount": {**_STACK, "optic_mount": "GXYZ-25"},
             "adjust_post_deg": 90, "adjust_x_mm": .25, "adjust_y_mm": -.3, "adjust_axial_mm": -.5,
             "adjust_height_mm": 1}
    el = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [optic], "table": _TABLE}).elements[0]
    assert el.position == pytest.approx([99.75, -.5, 75.7])
    assert el.surfaces[0].origin == pytest.approx([99.75, -3., 75.7])
    assert el.surfaces[1].origin == pytest.approx([99.75, 2., 75.7])
    assert el.edge.origin == el.position
    assert adjustment_limits(el)["adjust_height_mm"] == pytest.approx((-2., 13.))


def test_rotary_carriage_turns_waveplate_polarization():
    src = {**CHIEF_ONLY, "position": [0, 0, 75], "wavelength_nm": 537, "polarization": {"linear_deg": 0}}
    plate = {"name": "HWP", "part": "GWPH25-537", "position": [50, 0, 75], "axis": [1, 0, 0],
             "fast_axis_deg": 15, "adjust_roll_deg": 10, "mount": {**_STACK, "optic_mount": "GRM-25"}}
    detector = {"name": "cam", "type": "detector", "position": [100, 0, 75], "axis": [1, 0, 0], "diameter": 10}
    scene = scene_from_dict({"sources": [src], "elements": [plate, detector], "table": _TABLE})
    field = np.asarray(trace(scene).detector_hits["cam"]["jones"][0])
    power = np.abs(field)**2
    assert power[0]/power.sum() == pytest.approx(math.cos(math.radians(2*(15+10)))**2)
    assert plate["fast_axis_deg"] == 15


@pytest.mark.parametrize("key,value", [("adjust_yaw_deg", 4.001), ("adjust_pitch_deg", 3.1),
                                       ("adjust_yaw_deg", True), ("adjust_yaw_deg", math.nan),
                                       ("adjust_height_mm", -10), ("adjust_axial_mm", .1)])
def test_impossible_adjustment_rejected(key, value):
    with pytest.raises(SceneError, match=key):
        mounted_scene([{**mirror(pitch=1.), key: value}])


def test_adjustment_requires_compatible_mount():
    with pytest.raises(SceneError, match="requires a mounted"):
        mounted_scene([
            {"name": "L", "part": "LA1509", "axis": [1, 0, 0], "position": [50, 0, 75], "adjust_yaw_deg": 1}])
    with pytest.raises(SceneError, match="unavailable"):
        mounted_scene([{**lens("L", 50), "adjust_pitch_deg": 1}])


def test_derived_trials_preserve_adjustments_on_changed_installation():
    optic = {**mirror(), "adjust_pitch_deg": 1, "adjust_post_deg": 15}
    nominal = Nominal(mounted([optic]))
    data = mounted([{**optic, "position": [80., 0., 75.], "yaw_deg": 160}])
    assert nominal.copy(data).elements == scene_from_dict(data).elements
