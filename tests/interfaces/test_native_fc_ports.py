"""Native YAML path for connector-mounted Gaussian fibres and cable blockers."""

import json
from pathlib import Path

import pytest

from optomech import geometric_trace, load_scene, scene_from_dict, summarize, trace
from optomech._native import native
from optomech.geometric import _material, _part

RELAY = Path(__file__).resolve().parents[2] / "examples/fiber_ports.yaml"


def report(data, primitives=False):
    text = data if isinstance(data, str) else json.dumps(data)
    return json.loads(native.inline_report(text, _part, _material, 2, primitives))


def pair(angle=0, clock=-90):
    def port(name, x):
        return dict(name=name, part="SM1FCA2" if angle else "SM1FC", fiber="780HP", position=[x, 0, 0],
                    axis=[1, 0, 0], fiber_end=dict(angle_deg=angle, clock_deg=clock, fiber_index=1.45))
    return dict(sources=[dict(port("launch", 0), type="gaussian", wavelength_nm=850, rays=500, power=2)],
                elements=[port("receive", .01)])


def check_ports(result, scene):
    assert set(result["fiber_ports"]) == {item.name for item in [*scene.sources, *scene.elements] if item.fiber_port}
    for item in [*scene.sources, *scene.elements]:
        if not item.fiber_port:
            continue
        actual = result["fiber_ports"][item.name]
        for key, val in item.fiber_port.report().items():
            assert actual[key] == (val if isinstance(val, str) else pytest.approx(val, abs=1e-12))


@pytest.mark.parametrize("angle,clock", [(0, 0), (8, -90), (8, 0), (8, 41)])
def test_native_fc_waists_and_power(angle, clock):
    # This short optical gap isolates the mode projection. Its plates would physically intersect.
    data = pair(angle, clock)
    data["elements"][0]["fiber_end"]["tip_offset_mm"] = .001
    scene = scene_from_dict(data)
    native_report = report(data)
    check_ports(native_report, scene)
    got = native_report["detectors"]["receive"]["wave"]
    expected = summarize(scene, trace(scene), collisions="skipped")["detectors"]["receive"]["wave"]
    for key in ("coupling", "coupled_power", "facet_transmission", "guided_power"):
        assert got[key] == pytest.approx(expected[key], abs=1e-6)
    assert got["guided_power"] == pytest.approx(got["coupled_power"] * got["facet_transmission"], abs=1e-6)


def test_native_mounted_fc_relay():
    scene = load_scene(RELAY)
    detailed = report(RELAY.read_text(), primitives=True)
    geometric = geometric_trace(RELAY)
    python = summarize(scene, trace(scene), collisions="primitives")
    assert detailed["mechanics"]["collision_bodies"] == python["mechanics"]["collision_bodies"]
    assert detailed["collisions"] == python["collisions"] == []
    for name, item in detailed["mechanics"]["assemblies"].items():
        assert item["post_position_mm"] == python["mechanics"]["assemblies"][name]["post_position_mm"]
    assert detailed["detectors"]["receive"]["wave"]["guided_power"] == pytest.approx(
        python["detectors"]["receive"]["wave"]["guided_power"], abs=1e-6)
    for result in (detailed, geometric):
        check_ports(result, scene)
        stacks = result["mechanics"]["assemblies"]
        assert stacks["send"]["mount_offset_mm"] == pytest.approx(3.8608)
        assert stacks["receive"]["mount_offset_mm"] == pytest.approx(2.599987)
        assert any("P3 key" in note for note in result["diagnostics"])
        wave = result["detectors"]["receive"]["wave"]
        assert 0 < wave["guided_power"] < wave["coupled_power"]
    assert geometric["detectors"]["receive"]["wave"]["guided_power"] == pytest.approx(
        detailed["detectors"]["receive"]["wave"]["guided_power"], abs=2e-6)


@pytest.mark.parametrize("cable", [
    {}, {"length_mm": 887}, {"length_mm": 5, "route_mm": [[-80, 0, 0]]},
    {"route_mm": []}, {"route_mm": [[-100, 0, 1]]}, {"route_mm": [[-100, 0, 0], [-100, 0, 0]]},
    {"route_mm": [[-100, 0, 0], [-80, 0, 0]]}, {"route_mm": [[-70, 0, 0], [-70, 50, 0]]},
    {"route_mm": [[-100, 0, 0], [-100, 1, 0]]}, {"route_mm": [[-100, 0, 0]], "bend_radius_mm": 1.5},
    {"part": "P3-780A-FC-1", "length_mm": 10},
])
def test_native_cable_validation(cable):
    data = pair()
    data["sources"][0]["cable"] = {"part": "P1-780A-FC-1", **cable}
    with pytest.raises(ValueError, match="cable|route_mm|bend_radius_mm|jacket"):
        report(data)


def test_native_cable_blocks_crossing_ray(tmp_path):
    data = pair()
    data["sources"][0]["cable"] = dict(part="P1-780A-FC-1", route_mm=[[-100, 0, 0], [-100, 80, 0]])
    data["sources"].append(dict(name="test", type="collimated", diameter=.1, wavelength_nm=850,
                                rays=8, position=[-110, 50, 0], axis=[1, 0, 0]))
    path = tmp_path / "route.yaml"
    path.write_text(json.dumps(data))
    result = geometric_trace(path)
    row, = result["blocked"]
    assert (row["element"], row["role"], row["part"], row["rays"]) == ("launch", "fiber_cable", "P1-780A-FC-1", 8)


@pytest.mark.parametrize("change,reason", [
    ({"waist_diameter": .2}, "waist_diameter"),
    ({"fiber_end": {}}, "fiber_index"),
    ({"fiber_end": {"fiber_index": .9}}, "fiber_index"),
    ({"part": "SM1FCA2"}, "APC"),
    ({"wavelength_nm": 1550}, "band"),
    ({"fiber_end": {"angle_deg": 8, "fiber_index": 1.45}}, "PC"),
    ({"part": "SM1FCA2", "fiber_end": {"angle_deg": 55, "fiber_index": 1.45}}, "critical angle"),
    ({"fiber": "1060XP", "cable": {"part": "P1-780A-FC-1", "length_mm": 20}}, "cable fibre"),
])
def test_native_invalid_fiber_launch(change, reason):
    data = pair()
    data["sources"][0].update(change)
    with pytest.raises(ValueError, match=reason):
        report(data)
