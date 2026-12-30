"""A laser box turned with its source is found by the CAD collision check wherever it reaches: the first pass takes
the upright box around the turned body, not the body's own unturned box."""

import sys

import pytest

from optomech import scene_from_dict
from optomech.mechanics import cad


def _scene(block_z):
    # Pointing straight down from z = 100: the 100 mm long body stands from z = 100 to 200 (its 20 mm height now
    # lies along x); unturned it would span z 140 to 160 only.
    return scene_from_dict({
        "sources": [{"name": "laser", "type": "collimated", "position": [0, 0, 100], "axis": [0, 0, -1],
                     "diameter": 1, "wavelength_nm": 633, "body": {"size": [100, 40, 20]}}],
        "elements": [], "obstacles": [{"name": "block", "center": [0, 0, block_z], "size": [10, 10, 10]}]})


def test_first_pass_box_of_a_vertical_laser_spans_its_length():
    (box,) = [i.bounds for i in cad._items(_scene(185), False, False) if i.role == "laser"]
    assert box.center[2] - box.size[2] / 2 == pytest.approx(100)
    assert box.center[2] + box.size[2] / 2 == pytest.approx(200)


@pytest.mark.parametrize("block_z, hit", [(185, True), (230, False)])
def test_block_inside_the_turned_body_collides(block_z, hit, monkeypatch):
    # These exact boxes need only the OpenCascade bindings.
    monkeypatch.setitem(sys.modules, "build123d", None)
    out = cad.scene_collisions(_scene(block_z), use_vendor=False)
    assert bool(out["collisions"]) is hit
    if hit:
        assert {out["collisions"][0]["a"]["element"], out["collisions"][0]["b"]["element"]} == {"block", "laser"}
        assert out["collisions"][0]["overlap_mm3"] == pytest.approx(1000.0, rel=1e-6)  # the whole 10 mm cube
        assert out["collisions"][0]["depth_mm"] == 10.0
