"""Closed forms, installed bench parity and deterministic native studies."""

import json
import math
from pathlib import Path

import pytest

from optomech import ToleranceStudy, prepare_scene, prepare_tolerance
from optomech.cli import main

FOLD = Path("examples/tolerancing/fold.yaml")
SPEC = FOLD.read_text()
AXIS = "of: fold, vary: tilt_y_deg, half_width_deg: 0.05"


def test_mirror_double_angle_and_uniform_yield():
    study = prepare_tolerance(FOLD)
    sweep = study.sensitivity()
    assert sweep["nominal"]["passed"] and sweep["passed"] == 0
    for trial in sweep["trials"]:
        expected = 100 * math.tan(math.radians(2 * abs(trial["offsets"][0])))
        assert trial["result"]["measurements"][0]["value"] == pytest.approx(expected, abs=1e-12)
    mc = study.monte_carlo(10000, seed=73)
    expected_yield = math.degrees(math.atan(0.1 / 100)) / (2 * 0.05)
    assert mc["yield"] == pytest.approx(expected_yield, abs=0.02)
    assert mc["trials"] == []
    assert not study.replay(mc["first_failure"], seed=73)["result"]["passed"]
    assert mc["requirements"][0]["failures"] == mc["samples"] - mc["passed"]
    lo, hi = mc["wilson_95"]
    assert 0 < lo < mc["yield"] < hi < 1


def test_normal_source_decenter_and_thread_independent_replay(monkeypatch):
    study = ToleranceStudy(SPEC.replace(AXIS, "of: beam, vary: local_y, sigma_mm: 0.1"))
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    a = study.monte_carlo(2048, seed=34, details=True)
    assert a["yield"] == pytest.approx(math.erf(1 / math.sqrt(2)), abs=0.04)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")
    assert study.monte_carlo(2048, seed=34, details=True) == a
    assert study.monte_carlo(5, seed=34, first=510, details=True)["trials"] == a["trials"][510:515]
    assert study.replay(513, seed=34) == a["trials"][513]
    assert study.replay(513, seed=35) != a["trials"][513]
    for trial in a["trials"]:
        assert trial["result"]["measurements"][0]["value"] == pytest.approx(abs(trial["offsets"][0]))


def test_missed_detector_never_scores_as_perfect_focus():
    spec = SPEC.replace(AXIS, "of: camera, vary: x, half_width_mm: 8").replace(
        "centroid_displacement_mm", "rms_radius_mm")
    study = ToleranceStudy(spec)
    sweep = study.sensitivity()
    assert sweep["passed"] == 0
    assert sweep["trials"][0]["result"]["measurements"] == [{"value": None, "met": False, "coverage": 0}]


def test_clipping_reduces_coverage_and_throughput():
    spec = SPEC.replace(AXIS, "of: camera, vary: z, half_width_mm: 5").replace(
        "launch: [{direction: [0, 0, 1]}]",
        "launch: [{direction: [0, 0, 1], offset: [0, 1, 0]}, {direction: [0, 0, 1], offset: [0, -1, 0]}]")
    spec += """    - {at: camera, measure: coverage, min: 0.5}
    - {at: camera, measure: throughput, min: 0.6}
    - {at: camera, measure: rms_radius_mm, max: 1}
"""
    result = ToleranceStudy(spec).sensitivity()
    for trial in result["trials"]:
        _, coverage, throughput, rms = trial["result"]["measurements"]
        assert coverage["value"] == 0.5 and coverage["met"]
        assert throughput["value"] == pytest.approx(0.5) and not throughput["met"]
        assert rms["value"] == 0 and not rms["met"]


def test_installed_lens_and_mirror_match_independent_placements():
    file = Path("examples/beam_expander.yaml")
    study = ToleranceStudy(file.read_text() + """
tolerancing:
  errors:
    - {of: L2, vary: local_x, half_width_mm: 0.025}
    - {of: M1, vary: tilt_y_deg, sigma_deg: 0.01}
  requirements:
    - {at: cam_transmitted, measure: centroid_displacement_mm, max: 0.1}
    - {at: cam_reflected, measure: rms_radius_mm, max: 2}
    - {at: cam_reflected, measure: throughput, min: 0.4}
""")
    design = prepare_scene(file, installed=True, history=False)
    reference = design.evaluate().hits("cam_transmitted").grouped()[0].centroid
    for trial in study.monte_carlo(12, seed=123, details=True)["trials"]:
        shift, angle = trial["offsets"]
        actual = design.evaluate({"L2.y": shift, "M1.yaw_deg": 135 + angle})
        a = actual.hits("cam_transmitted").grouped()[0]
        b = actual.hits("cam_reflected").grouped()[0]
        expected = [math.dist(reference, a.centroid), b.rms_radius_mm, b.throughput]
        assert [m["value"] for m in trial["result"]["measurements"]] == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("bad", ["of: unknown, vary: x, sigma_mm: 1", "of: fold, vary: x, sigma_deg: 1",
                                 "of: fold, vary: x, sigma_mm: -1", "of: fold, vary: x, sigma_mm: 1, half_width_mm: 1",
                                 "of: fold, vary: typo, sigma_mm: 1"])
def test_reject_invalid_errors(bad):
    with pytest.raises(ValueError):
        ToleranceStudy(SPEC.replace(AXIS, bad))


def test_cli(capsys):
    assert main(["tolerance", str(FOLD), "--replay", "3", "--seed", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["trials"] == [prepare_tolerance(FOLD).replay(3, seed=4)]
    assert main(["tolerance", str(FOLD), "--monte-carlo", "0"]) == 2
    assert "samples" in json.loads(capsys.readouterr().out)["error"]


def test_fixed_obstacle_blocks_only_positive_source_offset():
    spec = SPEC.replace(AXIS, "of: beam, vary: z, half_width_mm: 1").replace(
        "centroid_displacement_mm, max: 0.1", "throughput, min: 0.8")
    spec += "obstacles: [{name: stop, center: [20, 0, 1], size: [1, 1, 1]}]\n"
    sweep = ToleranceStudy(spec).sensitivity()
    assert sweep["nominal"]["passed"]
    assert [t["result"]["passed"] for t in sweep["trials"]] == [True, False]


def test_axial_defocus_rms_matches_two_ray_fan():
    spec = """
sources:
  - name: source
    type: rays
    position: [0, 0, 0]
    axis: [0, 0, 1]
    wavelength_nm: 633
    launch:
      - {offset: [1, 0, 0], direction: [-0.1, 0, 1]}
      - {offset: [-1, 0, 0], direction: [0.1, 0, 1]}
elements:
  - {name: camera, type: detector, position: [0, 0, 10], axis: [0, 0, 1], diameter: 5}
tolerancing:
  errors: [{of: camera, vary: local_z, half_width_mm: 0.25}]
  requirements: [{at: camera, measure: rms_radius_mm, max: 0.02}]
"""
    sweep = ToleranceStudy(spec).sensitivity()
    assert sweep["nominal"]["passed"] and sweep["passed"] == 0
    for trial in sweep["trials"]:
        assert trial["result"]["measurements"][0]["value"] == pytest.approx(0.025, abs=1e-13)


def test_nominal_tracing_uses_unperturbed_placement():
    camera = prepare_scene(FOLD).evaluate().hits("camera").grouped()[0]
    assert camera.coverage == 1
    assert camera.centroid == pytest.approx((0, 0), abs=1e-12)
