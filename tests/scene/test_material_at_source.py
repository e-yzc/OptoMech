"""Every index the tracer computes is checked at every source wavelength: a pole of a scene material's formula that
falls between the samples of its range is refused where a source sits on it."""

import pytest

from optomech import scene_from_dict
from optomech.scene import SceneError

# Sellmeier n^2 = 1.25 + B l^2 / (l^2 - C): a pole at l^2 = C = 0.515625 um^2, between the samples of range_nm.
POLE = {"formula": 1, "coefficients": [1.25, 0.000001, 0.515625], "range_nm": [400, 800]}


def _scene(wavelength_nm, material="bad"):
    return {"materials": {"bad": POLE},
            "sources": [{"name": "laser", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                         "diameter": 1, "wavelength_nm": wavelength_nm}],
            "elements": [{"name": "L1", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "r1": 50,
                          "r2": -50, "thickness": 3, "diameter": 10, "material": material}]}


def test_a_source_on_a_pole_is_refused_by_name():
    with pytest.raises(SceneError, match=r"'L1'.*'bad'.*515\.625 nm.*'laser'.*pole"):
        scene_from_dict(_scene(515.625))


def test_the_same_material_away_from_its_pole_is_accepted():
    scene_from_dict(_scene(600))


def test_a_constant_index_below_one_is_refused():
    with pytest.raises(SceneError, match=r"'L1'.*0\.5 is below 1.*'laser'"):
        scene_from_dict(_scene(600, material=0.5))
