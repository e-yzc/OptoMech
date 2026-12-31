"""Connector adapters share the carrier thread, with different stop datums and ferrule axes."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import geometric_trace, mechanics, scene_from_dict, summarize, trace
from optomech.parts import catalog, vendor
from optomech.parts.fiber import mounted_fiber_end
from optomech.scene import SceneError

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/fiber_mount.yaml"


def receiver(part):
    data = yaml.safe_load(EXAMPLE.read_bytes())
    data["elements"][0]["part"] = part
    return data


@pytest.mark.parametrize("pn, angle, seat", [("SM1FC", 0., 3.8608), ("SM1FCA2", 8., 2.599987)])
def test_fiber_plate(pn, angle, seat, tmp_path):
    data = receiver(pn)
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene))
    assert report["detectors"]["receive"]["wave"]["coupling"] > .9
    stack = mechanics.build(scene)["assemblies"]["receive"]
    assert stack["reachable"] and stack["mount_offset_mm"] == pytest.approx(seat)
    assert {pn, "780HP", "LMR1/M"} <= {i["part_number"] for i in mechanics.parts_list(scene)["items"]}
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(data))
    native = geometric_trace(path)
    assert native["mechanics"]["assemblies"]["receive"]["mount_offset_mm"] == pytest.approx(seat)
    end = mounted_fiber_end("780HP", pn, 850, [1, 0, 0], angle_deg=angle, fiber_index=1.45)
    assert end.axis[2] == pytest.approx(-math.sin(math.radians(4.05 if angle else 0.)))
    with pytest.raises(ValueError):
        mounted_fiber_end("780HP", pn, 850, [1, 0, 0], angle_deg=0 if angle else 8., fiber_index=1.45)


def test_connector_interface_required():
    data = receiver("SM1FCA2")
    data["elements"][0]["mount"]["optic_mount"] = "13-787"
    with pytest.raises(SceneError, match="verified SM1"):
        scene_from_dict(data)
    del data["elements"][0]["fiber"]
    with pytest.raises(SceneError, match="catalog fiber"):
        scene_from_dict(data)


@pytest.mark.parametrize("pn", ["SM1FC", "SM1FCA2"])
@pytest.mark.parametrize("cached", [False, True])
def test_plate_replaces_loose_ring(pn, cached, monkeypatch, tmp_path):
    pytest.importorskip("build123d")
    from optomech.mechanics import cad

    if not cached:
        monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path))
    elif not all(vendor.has_body(catalog.load_part(n)) for n in (pn, "LMR1/M")):
        pytest.skip("requires cached carrier and plate")
    scene = scene_from_dict(receiver(pn))
    parts = {b.role: b.solid for b in cad.build_bodies(scene, use_vendor=cached, table_holes=False)}
    assert len(parts["mount"].solids()) == 1
    assert cad._overlap(parts["mount"], parts["optic"])[0] < .001
    assert parts["mount"].distance_to(parts["optic"]) < .001
