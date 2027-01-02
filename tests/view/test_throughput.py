"""Workbench plane measurements use the saved trace and explicit references."""

import json
from pathlib import Path

import pytest
import yaml

from optomech import wave
from optomech.analysis import report
from optomech.engine.trace import trace
from optomech.scene import SceneError, scene_from_dict
from optomech.view.bench.throughput import throughput
from optomech.view.shared.render import beam_hits, beam_report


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


@pytest.mark.parametrize("dark", [False, True])
def test_field_power_matches_full_report_without_beam_fits_or_visibility(monkeypatch, dark):
    data = yaml.safe_load((Path(__file__).parents[2] / "examples/michelson.yaml").read_text())
    if dark:
        # Moving a mirror a quarter wavelength adds half a wavelength to the round trip.
        mirror = next(e for e in data["elements"] if e["name"] == "M1")
        mirror["position"][0] += data["sources"][0]["wavelength_nm"] * 1e-6 / 4
    scene = scene_from_dict(data)
    result = trace(scene, wave=True)
    expected = beam_report(beam_hits(scene, result, "cam", "HeNe"), result, "cam", "HeNe")
    assert expected["power"] < 1e-8 if dark else expected["power"] > .8
    monkeypatch.setattr(report, "measured_beam", lambda *a: pytest.fail("unexpected beam fit"))
    monkeypatch.setattr(wave, "visibility", lambda *a: pytest.fail("unexpected visibility calculation"))
    for moving in (False, True):
        row, = throughput(scene, result, "HeNe", model="field", moving=moving)["rows"]
        assert row["power"] == expected["wave"]["port_power"]
        assert row["direction"] == expected["direction"]


def test_single_path_skipped_and_missing_field(monkeypatch):
    plane = {"type": "monitor", "axis": [1, 0, 0], "diameter": 5}
    scene = scene_from_dict({
        "sources": [{"name": "S", "type": "gaussian", "waist_diameter": 1, "axis": [1, 0, 0],
                     "position": [0, 0, 0], "wavelength_nm": 633, "rays": 200}],
        "elements": [{**plane, "name": "lit", "position": [20, 0, 0]},
                     {**plane, "name": "missed", "position": [40, 10, 0]}]})
    result = trace(scene, wave=True)
    hits = beam_hits(scene, result, "lit", "S")
    expected = beam_report(hits, result, "lit", "S")
    lit, missed = throughput(scene, result, "S", model="field")["rows"]
    assert lit["power"] == expected["power"] == 1
    assert missed["power"] is None and "no traced field" in missed["message"]
    monkeypatch.setattr(report, "MAX_BEAMLETS", 1)
    expected = beam_report(hits, result, "lit", "S")
    for moving in (False, True):
        limited = throughput(scene, result, "S", "lit", model="field", moving=moving)
        row = limited["rows"][0]
        assert limited["reference_power"] is row["power"] is row["throughput"] is row["loss_db"] is None
        assert row["message"] == expected["wave"]["skipped"]
