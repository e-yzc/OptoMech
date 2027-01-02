"""Native recovery versus closed forms and the independent installed bench."""

import json
import math
from pathlib import Path

import pytest

from optomech import ToleranceStudy, prepare_scene, prepare_tolerance
from optomech.cli import main

FILE = Path("examples/tolerancing/recovery.yaml")
SPEC = FILE.read_text()
ERROR = "of: fold, vary: tilt_y_deg, half_width_deg: 0.05"
CONTROL = "of: fold, vary: adjust_yaw_deg, min: -0.03, max: 0.03, resolution: 0.001"


def test_mirror_limits_and_analytic_recovery_population():
    study = prepare_tolerance(FILE)
    report = study.monte_carlo(10000, seed=73, compensate=True)
    # Rotation of the mirror deflects the ray twice as far. Half a grid
    # increment is below the angular acceptance, so there are no gaps.
    acceptance = math.degrees(math.atan(0.01 / 100)) / 2
    assert report["yield"] == pytest.approx(acceptance / 0.05, abs=0.012)
    after = report["aligned"]
    assert after["yield"] == pytest.approx((0.03 + acceptance) / 0.05, abs=0.015)
    assert after["recovered"] == after["passed"] - report["passed"]
    assert after["wilson_95"][0] < after["yield"] < after["wilson_95"][1]
    assert report["requirements"][0]["aligned_failures"] == 10000 - after["passed"]
    trial = study.replay(after["first_failure"], seed=73, compensate=True)
    assert not trial["alignment"]["result"]["passed"]
    sweep = study.sensitivity(compensate=True)
    knob = sweep["aligned"]["compensators"][0]
    assert knob["installed_limits"] == [-4, 4]
    assert knob["at_limit"] == 2 and knob["max_abs_travel"] == 0.03
    for trial in sweep["trials"]:
        correction = trial["alignment"]
        setting = correction["settings"][0]
        assert setting["at_limit"] and min(setting["remaining"]) == 0
        assert setting["actual"] == -math.copysign(0.03, trial["offsets"][0])
        expected = 100 * math.tan(math.radians(2 * 0.02))
        assert correction["result"]["measurements"][0]["value"] == pytest.approx(expected, abs=1e-12)


def test_as_built_samples_preserved_and_passing_units_untouched(monkeypatch):
    study = prepare_tolerance(FILE)
    raw = study.monte_carlo(520, seed=19, details=True)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    paired = study.monte_carlo(520, seed=19, details=True, compensate=True)
    assert 0 < raw["passed"] == paired["passed"]
    assert "aligned" not in raw
    acceptance = math.degrees(math.atan(0.01 / 100)) / 2
    for a, b in zip(raw["trials"], paired["trials"], strict=True):
        assert a == {k: b[k] for k in a}
        recovery = b["alignment"]
        angle = abs(a["offsets"][0])
        assert a["result"]["passed"] == (angle <= acceptance)
        assert recovery["result"]["passed"] == (angle <= acceptance + 0.03)
        assert recovery["evaluations"] <= 24
        if a["result"]["passed"]:
            assert recovery["search_status"] == "already_passed"
            assert recovery["evaluations"] == 0
            assert recovery["settings"][0]["actual"] == 0
            assert recovery["result"] == a["result"]
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")
    assert study.monte_carlo(520, seed=19, details=True, compensate=True) == paired


def test_repeatability_is_applied_only_after_command_selection():
    precise = SPEC.replace(CONTROL, "of: fold, vary: adjust_yaw_deg, resolution: 0.001")
    noisy = precise.replace("resolution: 0.001", "resolution: 0.001, repeatability_sigma: 0.005")
    clean = ToleranceStudy(precise).monte_carlo(100, seed=1, compensate=True, details=True)
    study = ToleranceStudy(noisy)
    report = study.monte_carlo(100, seed=1, compensate=True, details=True)
    assert clean["aligned"]["passed"] == 100
    assert report["aligned"]["lost_after_setting"] == 100 - report["aligned"]["passed"] > 0
    for a, b in zip(clean["trials"], report["trials"], strict=True):
        actuator = b["alignment"]["settings"][0]
        command = actuator["command"]
        assert command == a["alignment"]["settings"][0]["command"]
        assert command / 0.001 == pytest.approx(round(command / 0.001))
        angle = b["offsets"][0] + actuator["actual"]
        expected = 100 * abs(math.tan(math.radians(2 * angle)))
        assert b["alignment"]["result"]["measurements"][0]["value"] == pytest.approx(expected, abs=1e-12)
    assert study.replay(67, seed=1, compensate=True) == report["trials"][67]


@pytest.mark.parametrize("control", ["fold.adjust_pitch_deg", "camera.adjust_height_mm", "fold.adjust_post_deg"])
def test_physical_control_matches_installed_bench(control):
    name, axis = control.split(".")
    horizontal = axis == "adjust_post_deg"
    coordinate = "y" if horizontal else "z"
    text = SPEC.replace(CONTROL, f"of: {name}, vary: {axis}").replace(
        ERROR, f"of: beam, vary: {coordinate}, half_width_mm: 0.1")
    reference = prepare_scene(FILE, installed=True, history=False)
    sweep = ToleranceStudy(text).sensitivity(compensate=True)
    nominal = reference.evaluate().hits("camera").grouped()[0].centroid
    assert sweep["aligned"]["compensators"][0]["installed_limits"] == pytest.approx(reference.adjustment_limits[control])
    assert sweep["aligned"]["recovered"] == 2
    for trial in sweep["trials"]:
        a = trial["alignment"]
        actual = a["settings"][0]["actual"]
        pose = {control: actual, f"beam.{coordinate}": (0 if horizontal else 75) + trial["offsets"][0]}
        spot = reference.evaluate(pose).hits("camera").grouped()[0]
        assert a["result"]["measurements"][0]["value"] == pytest.approx(math.dist(spot.centroid, nominal), abs=1e-10)


def test_two_axis_recovery_on_both_outputs_of_beam_expander():
    path = Path("examples/beam_expander.yaml")
    study = ToleranceStudy(path.read_text() + """
tolerancing:
  errors:
    - {of: L2, vary: y, half_width_mm: 0.025}
    - {of: L2, vary: z, half_width_mm: 0.025}
  requirements:
    - {at: cam_transmitted, measure: centroid_displacement_mm, max: 0.001}
    - {at: cam_reflected, measure: centroid_displacement_mm, max: 0.001}
    - {at: cam_reflected, measure: throughput, min: 0.4}
  compensators:
    - {of: M1, vary: adjust_yaw_deg}
    - {of: M1, vary: adjust_pitch_deg}
""")
    design = prepare_scene(path, installed=True, history=False)
    nominal = design.evaluate()
    data = study.monte_carlo(10, seed=19, compensate=True, details=True)
    assert data["aligned"]["recovered"] == 10
    for t in data["trials"]:
        y, z = t["offsets"]
        a = t["alignment"]
        yaw, pitch = [k["actual"] for k in a["settings"]]
        trial = design.evaluate({"L2.y": y, "L2.z": 75+z, "M1.adjust_yaw_deg": yaw, "M1.adjust_pitch_deg": pitch})
        for i, camera in enumerate(("cam_transmitted", "cam_reflected")):
            ref = nominal.hits(camera).grouped()[0]
            hit = trial.hits(camera).grouped()[0]
            value = a["result"]["measurements"][i]["value"]
            assert value == pytest.approx(math.dist(ref.centroid, hit.centroid), abs=1e-10)
        assert a["result"]["measurements"][2]["value"] == pytest.approx(hit.throughput)


def test_non_centroid_poll_recovers_lost_beam_and_respects_budget():
    text = SPEC.replace(ERROR, "of: beam, vary: z, half_width_mm: 3").replace(
        CONTROL, "of: camera, vary: adjust_height_mm, min: -4, max: 4").replace(
        "centroid_displacement_mm, max: 0.01", "coverage, min: 1")
    result = ToleranceStudy(text).sensitivity(compensate=True)
    assert result["passed"] == 0 and result["aligned"]["passed"] == 2
    limited = ToleranceStudy(text.replace("max_evaluations: 24", "max_evaluations: 2")).sensitivity(compensate=True)
    assert limited["aligned"]["evaluations"] == 4
    assert limited["aligned"]["search_statuses"]["evaluation_limit"] == 1
    assert limited["aligned"]["passed"] == 1


@pytest.mark.parametrize("invalid", [
    "of: beam, vary: adjust_height_mm", "of: camera, vary: adjust_yaw_deg",
    "of: fold, vary: adjust_yaw_deg, max: 4.01", "of: fold, vary: adjust_pitch_deg, min: 0.1",
    "of: fold, vary: adjust_yaw_deg, resolution: -0.1", "of: fold, vary: adjust_height_mm, repeatability_sigma: -1",
    "of: fold, vary: x", "of: fold, vary: adjust_yaw_deg, resolution: 9",
    "of: fold, vary: adjust_pitch_deg}\n    - {of: fold, vary: adjust_pitch_deg",
])
def test_invalid_controls_are_rejected(invalid):
    with pytest.raises(ValueError):
        ToleranceStudy(SPEC.replace(CONTROL, invalid))


def test_cli_requires_opt_in_and_declared_controls(capsys):
    assert main(["tolerance", "examples/tolerancing/fold.yaml", "--compensate"]) == 2
    assert "compensators" in json.loads(capsys.readouterr().out)["error"]
    assert main(["tolerance", str(FILE), "--replay", "7", "--seed", "9", "--compensate"]) == 0
    assert json.loads(capsys.readouterr().out)["trials"] == [prepare_tolerance(FILE).replay(7, seed=9, compensate=True)]


def test_tilted_front_plate_changes_clipping_with_asymmetric_travel():
    path = Path("examples/tilted_mount.yaml")
    text = path.read_text() + """
tolerancing:
  errors: [{of: screen, vary: z, half_width_mm: 2}]
  requirements:
    - {at: screen, measure: centroid_displacement_mm, max: 0.1, min_coverage: 0.2}
    - {at: screen, measure: throughput, min: 0.2}
  compensators: [{of: fold, vary: adjust_pitch_deg}]
"""
    design = prepare_scene(path, installed=True, history=False)
    nominal = design.evaluate().hits("screen").grouped()[0]
    sweep = ToleranceStudy(text).sensitivity(compensate=True)
    assert sweep["aligned"]["compensators"][0]["installed_limits"] == pytest.approx([-7, 1])
    for trial in sweep["trials"]:
        a = trial["alignment"]
        pose = {"screen.z": 90.7+trial["offsets"][0], "fold.adjust_pitch_deg": a["settings"][0]["actual"]}
        spot = design.evaluate(pose).hits("screen").grouped()[0]
        displacement, power = a["result"]["measurements"]
        assert spot.coverage != nominal.coverage
        assert power["coverage"] == spot.coverage
        assert power["value"] == pytest.approx(spot.throughput)
        assert displacement["value"] == pytest.approx(math.dist(spot.centroid, nominal.centroid), abs=1e-10)


@pytest.mark.parametrize("value", ["0", "1", "4.5", "10001"])
def test_invalid_budget(value):
    with pytest.raises(ValueError, match="max_evaluations"):
        ToleranceStudy(SPEC.replace("max_evaluations: 24", f"max_evaluations: {value}"))
