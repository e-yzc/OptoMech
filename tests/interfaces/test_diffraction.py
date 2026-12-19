"""CLI and MCP share an optional backend, with a usable error on a base install."""

import importlib.util
import json
from pathlib import Path

import pytest
from physics_bench import call

from optomech.cli import main

EXAMPLE = Path(__file__).parents[2] / "examples/plates/pupil.yaml"
ARGS = ["diffraction", str(EXAMPLE), "pupil", "--source", "green", "--width-mm", "8", "--focal-length-mm", "100"]


def test_missing_hcipy_gives_install_command(capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "hcipy", None)
    assert main(ARGS) == 2
    assert "optomech[wave]" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")
def test_cli_and_mcp_diffraction(tmp_path, capsys):
    path = tmp_path / "focus.png"
    args = [*ARGS, "--slit-mm", "1", "4", "--radius-mm", ".02", "--mfd-um", "34", "--png", str(path)]
    assert main(args) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli.pop("png") == str(path)
    assert path.read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a"))
    assert main(args) == 2
    assert "new writable" in capsys.readouterr().out
    assert cli["backend"] == "HCIPy"
    assert 0 < cli["fiber"]["input_efficiency"] < cli["fiber"]["coupling"] < 1
    assert cli["focal_power"] == pytest.approx(.68265, abs=.001)
    assert len(cli["axis_mm"]) == len(cli["horizontal_per_mm2"]) == 512
    with capsys.disabled():
        out = call("pupil_diffraction", dict(scene_path=str(EXAMPLE), detector="pupil", source="green",
                                             width_mm=8, focal_length_mm=100, slit_mm=[1, 4], radius_mm=.02, mfd_um=34))
    assert out.structured_content == cli


@pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")
def test_fresnel_cli_and_mcp(capsys):
    assert main([*ARGS[:-2], "--distance-mm", "200", "--diameter-mm", "2"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["model"] == "scalar Fresnel" and "focal_power" not in cli
    assert cli["window_power"] + cli["outside_window_power"] == pytest.approx(cli["transmitted_power"])
    assert cli["axis_mm"][64] == cli["horizontal_y_mm"] == 8/256
    with capsys.disabled():
        args = dict(scene_path=str(EXAMPLE), detector="pupil", source="green",
                    width_mm=8, distance_mm=200, diameter_mm=2)
        assert call("pupil_diffraction", args).structured_content == cli
        assert call("pupil_diffraction", dict(args, focal_length_mm=100)).is_error


@pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")
def test_angular_scan_cli_matches_mcp(capsys):
    scene = str(EXAMPLE.with_name("fiber_scan.yaml"))
    assert main(["fiber-scan", scene, "fiber", "--source", "beam_a", "--offsets-mm", "-0.02", "0", ".02"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["best"]["offset_mm"] == -.02
    with capsys.disabled():
        result = call("fiber_scan", dict(scene_path=scene, detector="fiber", source="beam_a", offsets_mm=[-.02, 0, .02]))
    assert result.structured_content == cli
