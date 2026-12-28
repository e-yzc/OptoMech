"""Spline bounds can rule out nearby hardware before a solid is needed."""

import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from physics_bench import CHIEF_ONLY

from optomech import load_scene, scene_from_dict
from optomech.mechanics import cad

pytestmark = pytest.mark.skipif(find_spec("build123d") is None, reason="requires CAD")


@pytest.mark.parametrize("setup, owner", [("example_confocal", "objective"), ("parabolic_mirror", "parabola")])
def test_spline_bounds_clear_the_scene_and_enclose_the_solid(setup, owner, monkeypatch):
    scene = load_scene(Path(__file__).parents[2] / "examples" / f"{setup}.yaml")
    element = next(el for el in scene.elements if el.name == owner)
    solids = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "build123d", None)
        result = cad.scene_collisions(scene, use_vendor=False, solids=solids)
        assert result["collisions"] == [] and solids == {}
        bounds = cad._spline_bounds(element)

    assert bounds is not None
    actual = cad.optic_solid(element).bounding_box()
    for center, size, low, high in zip(bounds.center, bounds.size, actual.min, actual.max):
        assert center - size / 2 <= low <= high <= center + size / 2


def test_collision_beyond_all_spline_samples():
    # The 17 samples reach only x = 59.901 mm. Between them the spline reaches 60.687 mm,
    # enclosing the whole block at x = 60.1 to 60.3 mm.
    scene = scene_from_dict({
        "sources": [CHIEF_ONLY],
        "elements": [{"type": "mirror", "name": "optic", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "diameter": 400, "thickness": 60, "asphere": [2.25e-7, -5.2675e-12]}],
        "obstacles": [{"name": "block", "center": [60.2, 168.8, 0], "size": [0.2, 4, 10]}]})
    [hit] = cad.scene_collisions(scene, use_vendor=False)["collisions"]
    assert hit["overlap_mm3"] == pytest.approx(8)
