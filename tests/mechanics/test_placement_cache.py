"""The base placement (`mechanics._place_bases`) is cached on its inputs and looks only at the holes and bodies near a
post: both must give what the exhaustive, uncached placement gives, hole for hole and diagnostic for diagnostic."""

import copy
from pathlib import Path

import pytest
import yaml
from physics_bench import lens, mirror, mounted

from optomech import mechanics
from optomech.scene import scene_from_dict

EXAMPLES = sorted(Path(__file__).resolve().parents[2].glob("examples/*.yaml"))


def _bench() -> dict:
    """Two lenses and a mirror on a breadboard, each on a post whose base takes a table hole."""
    return mounted([lens("L1", 100), lens("L2", 200), {**mirror(), "position": [300, 0, 75]}])


def _assert_same_placement(scene):
    """Check the cache miss made by build, then a hit with the same inputs."""
    real = mechanics._place_bases

    def checked(sc, table, fixed, diagnostics):
        want_said: list[str] = []
        want = mechanics._placement(sc, table, fixed, want_said, exhaustive=True)
        said: list[str] = []
        got = real(sc, table, fixed, said)
        assert got == want and said == want_said
        for hole, _direction in got.values():
            if hole is not None:
                hole[0] += 1000.0  # mutating a returned hole must leave the cache alone
        start = len(diagnostics)
        again = real(sc, table, fixed, diagnostics)
        assert again == want and diagnostics[start:] == want_said
        return again

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mechanics, "_place_bases", checked)
        return mechanics.build(scene)


def _moved(data: dict, dx: float):
    """The scene with every mounted element moved by dx along x and dx / 2 along y (an edit between calls)."""
    data = copy.deepcopy(data)
    for e in data["elements"]:
        if e.get("mount") is not None:
            e["position"] = [e["position"][0] + dx, e["position"][1] + dx / 2, e["position"][2]]
            # Cable waypoints are world coordinates. Translate the route with the installed plug.
            for point in e.get("cable", {}).get("route_mm", []):
                point[0] += dx
                point[1] += dx / 2
    return data


def _check(data: dict):
    mechanics._PLACEMENTS.clear()
    first = _assert_same_placement(scene_from_dict(copy.deepcopy(data)))
    for dx in (0.3, 7.0, 13.0):
        _assert_same_placement(scene_from_dict(_moved(data, dx)))
    # The original again after the edits: the cache holds both, each to its own inputs.
    assert mechanics.build(scene_from_dict(copy.deepcopy(data))) == first


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_cached_placement_equals_exhaustive_on_examples(path):
    _check(yaml.safe_load(path.read_text()))


def test_an_edit_between_calls_is_placed_anew():
    """base_deg and a base's part are inputs too: a scene edited in them is placed again, not read from the cache."""
    data = _bench()
    based = [e for e in data["elements"] if (e.get("mount") or {}).get("base")]
    assert based
    mechanics._PLACEMENTS.clear()
    first = mechanics.build(scene_from_dict(copy.deepcopy(data)))
    edited = copy.deepcopy(data)
    name = based[0]["name"]
    turned = (first["assemblies"][name]["base_deg"] + 90.0) % 360.0
    next(e for e in edited["elements"] if e["name"] == name)["base_deg"] = turned
    again = mechanics.build(scene_from_dict(edited))
    assert again["assemblies"][name]["base_deg"] != first["assemblies"][name]["base_deg"]
    _assert_same_placement(scene_from_dict(edited))
    assert mechanics.build(scene_from_dict(copy.deepcopy(data)))["assemblies"] == first["assemblies"]


def test_the_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(mechanics, "_PLACEMENTS_MAX", 4)
    data = _bench()
    mechanics._PLACEMENTS.clear()
    for i in range(10):
        mechanics.build(scene_from_dict(_moved(data, 0.01 * i)))
        assert len(mechanics._PLACEMENTS) <= 4
    assert len(mechanics._PLACEMENTS) == 4
