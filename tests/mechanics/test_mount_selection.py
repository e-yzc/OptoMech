"""Automatic hardware should respect the actual fit, and apply as a deterministic proposal."""

import math
from dataclasses import replace

import pytest
from physics_bench import cylinder_lens

from optomech import mechanics
from optomech.mechanics.selection import installed_scene, suggest_mounts
from optomech.parts import catalog
from optomech.scene import SceneError, scene_from_dict

SOURCE = dict(name="laser", type="collimated", position=[0, 0, 75], axis=[1, 0, 0],
              wavelength_nm=633, diameter=2, rays=10)
TABLE = {"part": "MB4560/M", "corner": [-112.5, -137.5]}
LENS = {"name": "L1", "part": "LA1509-A", "position": [80, 0, 75], "axis": [1, 0, 0]}
CAMERA = {"name": "Camera", "part": "CS165MU/M", "position": [180, 0, 75], "axis": [1, 0, 0]}


def _bench(*elements, **data):
    return scene_from_dict({"sources": [SOURCE], "elements": list(elements), **data})


def test_whole_bench_preview_uses_real_hardware_and_distinct_holes():
    monitor = dict(name="P", type="monitor", diameter=5.0, axis=[1, 0, 0], position=[200, 0, 75])
    scene = _bench(LENS, CAMERA, monitor)
    plan = suggest_mounts(scene)
    assert {item["name"] for item in plan["items"]} == {"Camera", "L1"}
    lens, camera = plan["items"]
    assert lens["mount"]["optic_mount"]
    assert len(lens["alternatives"]) > 0
    assert "optic_mount" not in camera["mount"]
    assert camera["mount"]["adapter"] == "AE4M6M"
    assert all(item["assembly"]["reachable"] for item in plan["items"])
    assert lens["assembly"]["bolt_hole_mm"] != camera["assembly"]["bolt_hole_mm"]
    installed = installed_scene(scene, plan)
    assert not mechanics.primitive_collisions(installed)["collisions"]
    assert not suggest_mounts(installed)["items"]
    assert all(el.mount is None for el in scene.elements)
    assert scene.table is None
    assert installed.table["part"] == plan["table"]["part"]


def test_reselection_keeps_compatible_stack_then_solves_new_height_without_moving_optic():
    initial = _bench(LENS, table=TABLE)
    proposal = suggest_mounts(initial)
    installed = installed_scene(initial, proposal)
    first = installed.elements[0]
    moved = replace(installed, elements=[replace(first, position=(80, 0, 75.5))])
    assert suggest_mounts(moved, ["L1"])["items"][0]["mount"] == first.mount
    moved = replace(installed, elements=[replace(first, position=(80, 0, 85))])
    locked = suggest_mounts(moved, ["L1"], locks={"L1": first.mount})["items"][0]
    assert locked["mount"] is None and "nearest range" in locked["error"]
    choice = suggest_mounts(moved, ["L1"])
    assert choice["items"][0]["mount"] != first.mount
    assert choice["items"][0]["mount"]["optic_mount"] == first.mount["optic_mount"]
    checked = installed_scene(moved, choice)
    assert checked.elements[0].position == moved.elements[0].position
    assert mechanics.build(checked)["assemblies"]["L1"]["reachable"]


def test_blocked_post_does_not_get_suggested():
    scene = _bench(LENS, CAMERA, table=TABLE,
                   obstacles=[{"name": "Keep-out", "center": [80, 0, 19], "size": [30, 30, 25]}])
    lens, camera = suggest_mounts(scene, locks={"L1": {"base": "BA1S/M"}})["items"]
    assert lens["mount"] is None and "Keep-out" in lens["error"]
    assert camera["mount"] is not None


def test_clamp_hole_reach_is_measured_from_the_offset_post_axis():
    scene = _bench({**cylinder_lens(size=[10, 12]), "position": [50, 0, 75]}, table=TABLE)
    result = suggest_mounts(scene, locks={"C": {"base": "BA1S/M"}})
    item, = result["items"]
    assert item["mount"]["optic_mount"] == "CH1A"
    assembly = item["assembly"]
    base = catalog.load_part("BA1S/M")["mechanical"]
    reach = math.dist(assembly["bolt_hole_mm"], assembly["post_position_mm"])
    assert base["reach_min"] <= reach <= base["reach_max"]
    assert not mechanics.primitive_collisions(installed_scene(scene, result))["collisions"]


def test_automatic_catalog_matches_the_bench_vendor():
    scene = _bench({**LENS, "part": "GPX25-204"}, CAMERA)
    result = suggest_mounts(scene)
    assert catalog.load_part(result["table"]["part"])["vendor"] == "Generic"
    assert all(catalog.load_part(p)["vendor"] == "Generic" for p in result["items"][0]["mount"].values())
    assert result["items"][1]["mount"] is None and "different vendor" in result["items"][1]["error"]


@pytest.mark.parametrize("invalid", [
    {"names": "L1"},
    {"locks": {"L1": {"made_up": None}}},
    {"locks": {"L1": False}},
    {"locks": {"L1": {"base": 100}}},
    {"vendor": "not a vendor"},
    {"table": {"part": "MB4560/M", "corner": [0, float("inf")]}},
    {"table": {"part": "TR30/M"}},
])
def test_malformed_options_are_scene_errors(invalid):
    with pytest.raises(SceneError):
        suggest_mounts(_bench(LENS), **invalid)
