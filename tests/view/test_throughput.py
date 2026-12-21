"""Workbench plane measurements use the saved trace and explicit references."""

import json
from pathlib import Path

import pytest
import yaml

from optomech.engine.trace import trace
from optomech.scene import SceneError, scene_from_dict
from optomech.view.throughput import throughput


def bench():
    laser = {"type": "collimated", "diameter": 1, "axis": [1, 0, 0], "wavelength_nm": 633, "rays": 10}
    plane = {"type": "monitor", "axis": [1, 0, 0], "diameter": 5}
    scene = scene_from_dict({
        "sources": [{**laser, "name": "A", "position": [0, 0, 0], "power": 3},
                    {**laser, "name": "B", "position": [0, 10, 0], "power": 1}],
        "elements": [{**plane, "name": "input", "position": [20, 5, 0], "diameter": 20},
                     {**plane, "name": "output", "position": [40, 10, 0], "type": "detector"}]})
    return scene, trace(scene)


def test_power_ratio_and_loss():
    scene, result = bench()
    report = throughput(scene, result)
    assert report["launched_power"] == 4
    first, last = report["rows"]
    assert first["throughput"] == pytest.approx(1)
    assert last["throughput"] == pytest.approx(.25)
    assert last["loss_db"] == pytest.approx(6.0206)
    assert throughput(scene, result, "B")["rows"][1]["throughput"] == pytest.approx(1)
    relative = throughput(scene, result, reference="output")
    assert relative["reference_power"] == pytest.approx(1)
    assert relative["rows"][0]["loss_db"] == pytest.approx(-6.0206)


def test_dark_output_and_reference():
    scene, result = bench()
    output = throughput(scene, result, "A")["rows"][1]
    assert output["throughput"] == 0 and output["loss_db"] is None
    report = throughput(scene, result, "A", "output")
    assert report["reference_power"] == 0
    assert all(r["throughput"] is None and r["loss_db"] is None for r in report["rows"])
    json.dumps(report, allow_nan=False)
    for invalid in ({"source": "missing"}, {"reference": "missing"}, {"model": "field", "source": "A"},
                    {"model": "other"}, {"direction": "other"}):
        with pytest.raises(SceneError):
            throughput(scene, result, **invalid)


def test_interferometer_crossings_and_port_power():
    data = yaml.safe_load((Path(__file__).parents[2] / "examples/michelson.yaml").read_text())
    data["elements"].append({"type": "monitor", "name": "arm", "position": [150, 0, 75],
                             "axis": [1, 0, 0], "diameter": 10, "direction": "both"})
    scene = scene_from_dict(data)
    result = trace(scene, wave=True)
    geom = throughput(scene, result)
    field = throughput(scene, result, "HeNe", "arm", model="field")
    camera, arm = field["rows"]
    assert camera["power"] > 1.9 * geom["rows"][0]["power"]
    assert arm["power"] is None and "both directions" in arm["message"]
    assert field["reference_power"] is None and camera["throughput"] is None
    forward, backward = [throughput(scene, result, "HeNe", direction=d, model="field")["rows"]
                         for d in ("forward", "backward")]
    assert backward[0]["direction"] == "forward"
    assert forward[1]["power"] + backward[1]["power"] == pytest.approx(geom["rows"][1]["power"])
