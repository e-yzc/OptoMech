"""A scene's own `materials:` block: validated like materials.yaml records, named without clashing with them."""

import math

import pytest

from optomech.parts import materials
from optomech.scene import SceneError, scene_from_dict

CAUCHY = {"formula": 5, "coefficients": [1.52, 0.006, -2], "range_nm": [400, 1000]}


def _scene(block, material="resin", wavelength_nm=600):
    src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 2,
           "wavelength_nm": wavelength_nm}
    lens = {"name": "L", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "r1": 50, "r2": math.inf,
            "thickness": 3, "diameter": 10, "material": material}
    return scene_from_dict({"materials": block, "sources": [src], "elements": [lens]})


def test_a_scene_material_is_found_by_its_name_as_any_material_is():
    scene = _scene({"Resin": CAUCHY}, material="RESIN")
    used = scene.elements[0].surfaces[0].material_after
    assert used.startswith("Resin [scene ")
    assert float(materials.refractive_index(used, 0.6)) == pytest.approx(1.52 + 0.006 / 0.36)


def test_two_scenes_may_give_one_name_different_data():
    a = _scene({"resin": CAUCHY}).elements[0].surfaces[0].material_after
    b = _scene({"resin": {**CAUCHY, "coefficients": [1.6, 0.006, -2]}}).elements[0].surfaces[0].material_after
    assert a != b
    assert float(materials.refractive_index(b, 0.6)) > float(materials.refractive_index(a, 0.6))


@pytest.mark.parametrize("block, message", [
    ({"N-BK7": CAUCHY}, "already a known material"),
    ({"resin": {**CAUCHY, "formula": 12}}, "formulas 1 to 9"),
    ({"resin": {**CAUCHY, "coefficients": [1.5, 0.01]}}, "do not fit formula"),
    ({"resin": {**CAUCHY, "range_nm": [1000, 400]}}, "range_nm"),
    ({"resin": {**CAUCHY, "coefficients": [-3, 0, -2]}}, "check the coefficients"),
    ({"resin": {**CAUCHY, "colour": "blue"}}, "colour"),
])
def test_a_bad_scene_material_is_refused(block, message):
    with pytest.raises(SceneError, match=message):
        _scene(block)


def test_a_scene_material_below_index_one_anywhere_in_its_range_is_refused():
    """Cauchy n = c0 + lambda (um): with c0 -0.5, 0.1 mid-band (600 nm) and -0.1 at 400 nm, the minimum, which a
    check at the middle alone let through. Every wavelength of range_nm, ends included, must give n >= 1."""
    block = {"resin": {"formula": 5, "coefficients": [-0.5, 1, 1], "range_nm": [400, 800]}}
    with pytest.raises(SceneError, match=r"material 'resin'.* index of -0\.1 at 400 nm"):
        _scene(block)
    # n = 0.5 + lambda: 1.1 at 600 nm (mid-band), 0.9 at 400 nm (the low end only).
    with pytest.raises(SceneError, match=r"index of 0\.9 at 400 nm.*at least 1"):
        _scene({"resin": {"formula": 5, "coefficients": [0.5, 1, 1], "range_nm": [400, 800]}})
    _scene({"resin": {"formula": 5, "coefficients": [0.6, 1, 1], "range_nm": [400, 800]}})  # 1.0 at 400 nm: taken


def test_a_scene_material_is_not_extrapolated():
    with pytest.raises(SceneError, match="400-1000 nm only"):
        _scene({"resin": CAUCHY}, wavelength_nm=1310)
