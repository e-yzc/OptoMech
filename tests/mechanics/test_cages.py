"""Shared supports in the two-level cage example: a lens under its sensor, two fold mirrors, two lift mirrors."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech import mechanics
from optomech.engine.trace import trace
from optomech.mechanics import cad
from optomech.scene import SceneError, scene_from_dict
from optomech.scene.derive import Nominal


@pytest.fixture
def data():
    return yaml.safe_load(Path("examples/cage_stack.yaml").read_text())


def test_supported_return(data):
    scene = scene_from_dict(data)
    built = mechanics.build(scene)
    assert not built["unmounted"] and not built["diagnostics"]
    assert built["assemblies"]["steer"]["reachable"]
    assert built["cages"]["readout"]["members"] == ["lens", "sensor"]
    assert built["cages"]["lift"]["bolt_hole_mm"] == [150, -50]  # the nearest hole to the cage at [150, -54]
    assert sum(s.role.startswith("cage_") for s in built["shapes"]) == 27  # 3 x (base, 4 rods), 2 clamps an optic
    assert not built["hole_contentions"] and not mechanics.off_table(scene)
    assert not mechanics.primitive_collisions(scene)["collisions"]
    assert not cad.scene_collisions(scene, use_vendor=False)["collisions"]
    mounted = trace(scene)
    del data["cages"], data["table"]
    del data["elements"][0]["mount"]
    bare = trace(scene_from_dict(data))
    assert len(mounted.detector_hits["sensor"]["power"]) > 0
    for key, values in bare.detector_hits["sensor"].items():
        np.testing.assert_array_equal(mounted.detector_hits["sensor"][key], values)


def test_cage_conflicts(data):
    data["cages"]["fold"].remove("fold_upper")
    data["cages"]["other"] = ["fold_upper"]
    scene = scene_from_dict(data)
    assert mechanics.build(scene)["hole_contentions"]
    assert mechanics.primitive_collisions(scene)["collisions"]


def test_cage_fit(data):
    nominal = Nominal(data)
    installed = Nominal(data, installed=True)
    fold_lower = data["elements"][2]
    fold_lower["position"][0] += 1
    with pytest.raises(SceneError, match="same x,y"):
        nominal.copy(data)
    shifted = installed.copy(data)
    assert shifted.elements[2].position[0] == installed.scene.elements[2].position[0] + 1
    assert mechanics.build(shifted)["shapes"] == mechanics.build(installed.scene)["shapes"]
    data["cages"]["other"] = ["lift_upper"]
    fold_lower["position"][0] -= 1
    with pytest.raises(SceneError, match="one cage"):
        scene_from_dict(data)
    del data["cages"]["other"]
    fold_lower["position"][2] = 145
    with pytest.raises(SceneError, match="133.3"):  # 150 mm less the mirror's 12.7 mm and its 4 mm plate
        scene_from_dict(data)
