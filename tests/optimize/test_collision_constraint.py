"""Primitive collision constraints on optical alignment and chief-ray pre-alignment."""

import pytest
import yaml

from optomech import SceneError
from optomech.mechanics import primitive_collisions
from optomech.optimize.solver import optimize, optimize_dict
from optomech.scene import scene_from_dict


def bench(y=-3.0):
    # Centring the detector at y=0 would put its rim 1 mm into the block. With the primitive check's
    # 0.05 mm contact tolerance the closest feasible centre is y=-0.95 mm.
    return {
        "sources": [{"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "diameter": 0.5, "wavelength_nm": 633, "rays": 1}],
        "elements": [
            {"name": "det", "type": "detector", "position": [100, y, 0], "axis": [1, 0, 0], "diameter": 10},
            {"name": "stop", "type": "block", "position": [100, 6, 0], "axis": [1, 0, 0], "diameter": 4},
        ],
        "optimize": {"variables": [{"of": "det", "vary": "y", "range": 10}],
                     "targets": [{"at": "det", "measure": "centroid_mm"}]},
    }


def test_rejects_overlaps_and_keeps_best_clear_layout():
    data = bench()
    result, solved = optimize_dict(data)
    assert result["all_targets_met"]
    assert primitive_collisions(scene_from_dict(solved))["max_depth_mm"] == pytest.approx(1)
    data["optimize"]["avoid_collisions"] = True
    result, solved = optimize_dict(data, summarize=False)
    assert not result["all_targets_met"]
    assert result["status"] == "collision_limit"
    assert solved["elements"][0]["position"][1] == pytest.approx(-0.95, abs=1e-5)
    assert not primitive_collisions(scene_from_dict(solved))["collisions"]
    assert any("det" in msg and "stop" in msg and "mm" in msg for msg in result["diagnostics"])
    text_result, text = optimize(yaml.safe_dump(data))
    assert yaml.safe_load(text) == solved
    assert text_result["status"] == result["status"]


def test_prealignment_also_rejects_collisions():
    data = bench(-6.0)
    data["optimize"]["avoid_collisions"] = True
    result, solved = optimize_dict(data, prealign=True)
    assert result["prealign"]["captured"]
    assert 1 < result["prealign"]["shifts"][0] <= 5.05
    assert not primitive_collisions(scene_from_dict(solved))["collisions"]


def test_clear_start_and_boolean_required():
    data = bench(0.0)
    data["optimize"]["avoid_collisions"] = 1
    with pytest.raises(SceneError, match="avoid_collisions.*true or false"):
        scene_from_dict(data)
    data["optimize"]["avoid_collisions"] = True
    with pytest.raises(SceneError, match="avoid_collisions.*det.*stop.*mm"):
        optimize_dict(data)
