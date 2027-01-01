"""Regression cases from the first independent thermal review."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy
from optomech.tolerancing import thermal, tolerance_report

EXAMPLES = Path("examples")

FACTORY = """
kind: sequential
name: Two plates with interference at assembly
entrance_pupil_mm: 0.1
wavelengths_nm: [633]
lenses:
  - {name: first, r1: .inf, r2: .inf, thickness: 10, diameter: 20, material: 1.5, gap_after: 0.005}
  - {name: back, r1: .inf, r2: .inf, thickness: 2, diameter: 20, material: 1.5, gap_after: 20}
tolerancing:
  errors: [{of: first, vary: gap_after, half_width_mm: 0.01}]
  requirements: [{at: image, measure: throughput, min: 0.8}]
  compensators: [{of: back, vary: adjust_gap_mm, min: -0.3, max: 0.3}]
thermal:
  reference_k: 293.15
  cases: [{name: cold, temperature_k: 77}]
  materials:
    synthetic: {range_k: [77, 300], source: test, cte_ppm_per_k: 8, dn_dt_per_k: 0}
  optics: {first: synthetic, back: fixed}
  gaps: {first: {material: fixed, datum: front_vertex}, back: {material: fixed}}
"""


@pytest.mark.parametrize("policy", ["reference_only", "shared"])
def test_cooling_cannot_rescue_an_impossible_factory_installation(policy):
    study = ToleranceStudy(FACTORY + f"  compensation: {policy}\n")
    report = study.monte_carlo(100, seed=73, details=True, compensate=True)
    valid = [t["offsets"][0] > -.005 for t in report["trials"]]
    assert sum(valid) == 71
    assert report["invalid_geometry"] == report["factory_invalid_geometry"] == 29
    for fmt in ("html", "csv"):
        assert "factory_invalid_geometry" in tolerance_report(report, fmt)
    for population in (report, report["thermal_cases"][0]):
        assert population["passed"] == population["aligned"]["passed"] == sum(valid)
    assert report["aligned"]["search_statuses"]["invalid_geometry"] == 29
    for ok, trial in zip(valid, report["trials"], strict=True):
        assert trial["result"]["passed"] == trial["alignment"]["result"]["passed"] == ok
    i = valid.index(False)
    assert study.replay(i, seed=73, compensate=True) == report["trials"][i]
    assert study.monte_carlo(100, seed=73)["passed"] == sum(valid)


def test_shared_wedge_clearance_uses_final_gap():
    scene = """
kind: sequential
name: Wedged plate
entrance_pupil_mm: 0.1
wavelengths_nm: [633]
lenses:
  - {name: front, r1: .inf, r2: .inf, thickness: 2, diameter: 20, material: 1.5, gap_after: 0.2}
tolerancing:
  errors: [{of: front, vary: wedge_x_deg, half_width_deg: 1}]
  requirements: [{at: image, measure: centroid_displacement_mm, max: 0.001}]
  compensators: [{of: front, vary: adjust_gap_mm, min: -0.1, max: 0.1, resolution: 0.1}]
"""
    shared = scene + """
thermal:
  reference_k: 293.15
  compensation: shared
  cases: [{name: room, temperature_k: 293.15}]
  optics: {front: fixed}
  gaps: {front: {material: fixed}}
"""
    baseline = ToleranceStudy(scene).sensitivity(compensate=True)
    report = ToleranceStudy(shared).sensitivity(compensate=True)
    assert report["aligned"]["passed"] == baseline["aligned"]["passed"] == 0
    for t in report["trials"]:
        assert .2 + t["alignment"]["settings"][0]["actual"] > 10 * math.tan(math.radians(1))


@pytest.mark.parametrize("resolution", [0.01, 0])
def test_shared_refocus_can_clear_a_cold_collision(resolution):
    scene = """
kind: sequential
name: Movable detector
entrance_pupil_mm: 1
wavelengths_nm: [587.6]
lenses:
  - {name: rear, r1: 46, r2: .inf, thickness: 3, diameter: 12, material: 1.5, gap_after: 0.010}
tolerancing:
  errors: [{of: rear, vary: thickness, half_width_mm: 0.0001}]
  requirements: [{at: image, measure: throughput, min: 0.8}]
  compensators: [{of: rear, vary: adjust_gap_mm, min: 0, max: 0.02, resolution: 0.01}]
  max_evaluations: 10
thermal:
  reference_k: 293.15
  compensation: shared
  cases: [{name: room, temperature_k: 293.15}, {name: cold, temperature_k: 77}]
  optics: {rear: fixed}
  gaps: {rear: {material: aluminum_6061_t6, datum: front_vertex}}
"""
    study = ToleranceStudy(scene.replace("resolution: 0.01", f"resolution: {resolution}"))
    report = study.monte_carlo(1, details=True, compensate=True)
    assert report["factory_invalid_geometry"] == 0 and report["invalid_geometry"] == 1
    assert "factory_invalid_geometry" in tolerance_report(report, "csv")
    trial = study.replay(0, compensate=True)
    assert trial["result"]["invalid_geometry"]
    a = trial["alignment"]
    assert a["result"]["passed"] and a["search_status"] == "target_met"
    shift = a["settings"][0]["actual"]
    cold = .01 + (3.01 + trial["offsets"][0]) * (.996109655149 - 1)
    assert cold < 0 < cold + shift and shift <= .02
    assert 1 < a["evaluations"] <= 10


@pytest.mark.parametrize("glass", ["N-SF11", 1.9])
def test_built_in_thermal_glass_must_match_dispersion(glass):
    data = yaml.safe_load((EXAMPLES / "thermal/pair.yaml").read_text())
    data["lenses"][0]["material"] = glass
    data["thermal"]["optics"] = {"front": "N-BK7"}
    with pytest.raises(ValueError, match="front.*N-BK7"):
        ToleranceStudy(yaml.safe_dump(data))
    data["thermal"]["optics"]["front"] = "fixed"
    r = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    model = r["thermal_cases"][0]["models"][0]
    assert model["dispersion"] == ("numeric" if glass == 1.9 else glass)
    assert model["material"] == "fixed"
    for fmt in ("csv", "html"):
        assert model["dispersion"] in tolerance_report(r, fmt)


@pytest.mark.parametrize("policy", ["reference_only", "shared"])
def test_repeatability_loss_is_measured_at_the_alignment_target(policy):
    data = yaml.safe_load((EXAMPLES / "tolerancing/recovery.yaml").read_text())
    data["tolerancing"]["compensators"] = [
        dict(of="fold", vary="adjust_yaw_deg", resolution=.001, repeatability_sigma=.005)]
    baseline = ToleranceStudy(yaml.safe_dump(data)).monte_carlo(100, seed=1, compensate=True)
    data["thermal"] = {"reference_k": 293.15, "compensation": policy,
                       "cases": [{"name": "room", "temperature_k": 293.15}],
                       "supports": [{"of": "camera", "material": "fixed", "vector_mm": [0, 0, 1]}]}
    result = ToleranceStudy(yaml.safe_dump(data)).monte_carlo(100, seed=1, compensate=True)
    assert result["aligned"]["passed"] == baseline["aligned"]["passed"] == 45
    assert result["aligned"]["lost_after_setting"] == baseline["aligned"]["lost_after_setting"] == 55


def test_dark_reference_only_suppresses_undefined_measurements(tmp_path):
    data = yaml.safe_load((EXAMPLES / "thermal/housing.yaml").read_text())
    data.pop("tolerancing")
    data["elements"][1].update(position=[49.8255, 100, 0], diameter=.1)
    path = tmp_path / "dark.yaml"
    path.write_text(yaml.safe_dump(data))
    room, cold = thermal(path)["thermal_cases"]
    for case, power in ((room, 0), (cold, 1)):
        values = {m["measure"]: m for m in case["measurements"]}
        assert values["throughput"]["value"] == values["throughput"]["coverage"] == power
        assert values["centroid_displacement_mm"]["value"] is None
        assert values["rms_radius_mm"]["value"] == (0 if power else None)
    data["tolerancing"] = {"requirements": [{"at": "camera", "measure": "centroid_displacement_mm", "max": .1}]}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="no nominal centroid"):
        thermal(path)


def test_thermal_drift_is_not_repeatability_loss():
    # A perfect room-temperature correction cannot remove differential
    # contraction between a fixed mirror and a camera on an aluminum arm.
    data = yaml.safe_load((EXAMPLES / "tolerancing/recovery.yaml").read_text())
    data["thermal"] = {"reference_k": 293.15, "cases": [{"name": "cold", "temperature_k": 77}],
                       "supports": [{"of": "camera", "material": "aluminum_6061_t6", "vector_mm": [50, 0, 0]}]}
    report = ToleranceStudy(yaml.safe_dump(data)).monte_carlo(100, seed=1, compensate=True)
    assert report["aligned"]["search_statuses"]["target_met"] > 0
    assert report["aligned"]["passed"] == 0
    assert report["aligned"]["lost_after_setting"] == 0


@pytest.mark.parametrize("policy", ["reference_only", "shared"])
def test_repeatability_can_reintroduce_interference(policy):
    # A nominal 0.2 mm image gap clears the 0.175 mm wedge. A small
    # commanded move is safe, while a larger repeatability error is not.
    scene = """
kind: sequential
name: Wedge and repeatability
entrance_pupil_mm: 0.1
wavelengths_nm: [633]
lenses:
  - {name: front, r1: .inf, r2: .inf, thickness: 2, diameter: 20, material: 1.5, gap_after: 0.2}
tolerancing:
  errors: [{of: front, vary: wedge_x_deg, bias: 1, half_width_deg: 0.00001}]
  requirements: [{at: image, measure: centroid_displacement_mm, max: 0.00165}]
  compensators:
    - {of: front, vary: adjust_gap_mm, min: -0.1, max: 0.1, resolution: 0.02, repeatability_sigma: 0.04}
thermal:
  reference_k: 293.15
  cases: [{name: room, temperature_k: 293.15}]
  optics: {front: fixed}
  gaps: {front: {material: fixed}}
"""
    study = ToleranceStudy(scene + f"  compensation: {policy}\n")
    report = study.monte_carlo(32, seed=73, details=True, compensate=True)
    collisions = 0
    for t in report["trials"]:
        rim = 10 * math.tan(math.radians(t["offsets"][0]))
        a = t["alignment"]
        setting = a["settings"][0]
        assert .2 + setting["command"] > rim
        if .2 + setting["actual"] < rim:
            collisions += 1
            assert a["result"]["invalid_geometry"] and not a["result"]["passed"]
    assert 0 < collisions <= report["aligned"]["lost_after_setting"]
