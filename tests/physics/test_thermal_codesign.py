"""Thermal co-design must reproduce independently traced, installed prescriptions."""

import math
from pathlib import Path

import pytest
import yaml

from optomech.scene.sequential import prescription_from_dict
from optomech.sequential.design import prescription_data, run_design
from optomech.tolerancing import prepare_tolerance, thermal

PAIR = Path("examples/thermal/codesign.yaml")


def pair():
    data = yaml.safe_load(PAIR.read_text())
    data["tolerancing"]["rays_per_wavelength"] = 32
    return data


def solve(data):
    spec = prescription_from_dict(data)
    chosen, result = run_design(spec, optimize=True, rays=32)
    return prescription_data(chosen), result["optimization"]


def peaks(data, tmp_path):
    path = tmp_path / "trial.yaml"
    path.write_text(yaml.safe_dump(data))
    cases = thermal(path)["thermal_cases"]
    return [max(m["value"] for m in c["measurements"] if m["measure"] == "rms_radius_mm")
            for c in cases]


def test_material_search_against_exhaustive_thermal_sweeps(tmp_path):
    data = pair()
    plan = data["optimize"]
    plan["variables"] = []
    options = ["aluminum_6061_t6", "stainless_304", "titanium_grade_5"]
    plan["thermal"] = {"variables": [dict(of="barrel", vary="material", choices=options)]}
    saved, result = solve(data)
    assert result["feasible"] and result["converged"]
    assert result["evaluations"] == len(options)
    assert saved["optimize"]["thermal"] == plan["thermal"]
    data.pop("optimize")
    scores = {}
    for material in options:
        data["barrel"]["material"] = material
        scores[material] = max(peaks(data, tmp_path))
    assert saved["barrel"]["material"] == min(scores, key=scores.get)
    for entry in result["combinations"]:
        key = entry["materials"]["barrel.material"]
        assert entry["worst_rms_radius_mm"] == pytest.approx(scores[key], abs=1e-12)


def test_joint_optical_and_mechanical_solve_roundtrip(tmp_path):
    data = pair()
    data["optimize"]["max_iterations"] = 9
    data["lenses"][-1]["gap_after"] = 41.6
    original = max(peaks(data, tmp_path))
    saved, result = solve(data)
    assert result["feasible"] and not result["initial_feasible"]
    assert result["merit"] < original
    assert len(result["combinations"]) == 6
    assert result["min_radial_clearance_mm"] >= .02 - 1e-12
    assert result["min_axial_clearance_mm"] >= .1 - 1e-12
    assert saved["thermal"] == data["thermal"]
    assert saved["tolerancing"] == data["tolerancing"]
    assert saved["barrel"]["bore_mm"] > 12.04
    assert saved["lenses"][0]["r1"] != 46 or saved["lenses"][-1]["gap_after"] != 41.6
    assert saved["barrel"]["material"] == result["materials"]["barrel.material"]
    assert saved["barrel"]["spacers"]["front"]["material"] == result["materials"]["spacer[front].material"]
    values = {v["name"]: v["value"] for v in result["variables"]}
    radius = saved["lenses"][1]["r1"]
    sag = radius - math.sqrt(radius**2 - 5.25**2)
    assert values["spacer[front].length_mm"] == pytest.approx(saved["lenses"][0]["gap_after"] + sag)
    check = peaks(saved, tmp_path)
    assert check == pytest.approx([c["worst_rms_radius_mm"] for c in result["cases"]], abs=1e-12)
    assert max(check) == pytest.approx(result["merit"], abs=1e-12)
    assert result["cases"][check.index(max(check))]["name"] == result["limiting_case"]
    assert prepare_tolerance(tmp_path / "trial.yaml").sensitivity()["samples"] == 12


def test_moving_flange_matches_vertex_gap_and_common_expansion(tmp_path):
    data = pair()
    data["optimize"]["variables"] = []
    data["optimize"]["thermal"] = {"variables": [dict(of="detector", vary="flange_mm", bounds=[49, 52])]}
    data["thermal"]["materials"] = {"equal": dict(source="test", range_k=[240, 310],
                                                   cte_ppm_per_k=100, dn_dt_per_k=0)}
    data["thermal"]["optics"] = {"front": "equal", "rear": "equal"}
    b = data["barrel"]
    for part in [b, b["retainer"], b["spacers"]["front"], b["detector"]]:
        part["material"] = "equal"
    saved, result = solve(data)
    peaks(saved, tmp_path)
    cold, room, _ = thermal(tmp_path / "trial.yaml")["thermal_cases"]
    flange = result["variables"][0]["value"]
    assert room["barrel"]["flange_mm"] == pytest.approx(flange, abs=1e-11)
    assert cold["barrel"]["image_mm"] == pytest.approx((flange + 5)*.996, abs=1e-11)
    assert cold["barrel"]["gaps_mm"] == pytest.approx([l["gap_after"]*.996 for l in saved["lenses"]])


@pytest.mark.parametrize(("row", "error"), [
    (dict(of="spacer", after="rear", vary="length_mm", bounds=[1, 10]), "no spacer"),
    (dict(of="detector", vary="flange_mm", bounds=[49, 52]), "same gap"),
    (dict(of="barrel", vary="material", choices=["aluminum_6061_t6", "missing"]), "no expansion model"),
    (dict(of="retainer", vary="clearance_mm", bounds=[-.01, .3]), "bounds"),
])
def test_bad_design_inputs(row, error):
    data = pair()
    data["optimize"]["thermal"]["variables"] = [row]
    with pytest.raises(ValueError, match=error):
        solve(data)


def test_no_solution_from_vignetting_or_unattainable_clearance():
    data = pair()
    data["optimize"]["variables"] = []
    data["optimize"]["thermal"] = {"variables": [dict(of="barrel", vary="bore_mm", bounds=[12.02, 12.05])]}
    data["barrel"]["shoulder_id_mm"] = 2
    with pytest.raises(ValueError, match="no feasible"):
        solve(data)
    data["barrel"]["shoulder_id_mm"] = 10
    data["optimize"]["thermal"]["min_radial_clearance_mm"] = .1
    with pytest.raises(ValueError, match="no feasible"):
        solve(data)


def test_trace_field_cannot_replace_design_fields():
    data = pair()
    data["optimize"]["variables"] = []
    data["optimize"]["thermal"] = {"variables": [dict(of="barrel", vary="bore_mm", bounds=[12.02, 12.05])]}
    _, r = run_design(prescription_from_dict(data), optimize=True, rays=32, fields_deg=[[0, 0], [2, 0]])
    assert r["optimization"]["fields_deg"] == [[0, 0], [1, 0], [2, 0]]
    assert r["optimization"]["rays_per_wavelength"] == 32
    data["tolerancing"]["fields_deg"][1] = [30, 0]
    with pytest.raises(ValueError, match="no feasible"):
        run_design(prescription_from_dict(data), optimize=True, rays=32, fields_deg=[[0, 0]])


def test_reject_unloadable_study():
    data = pair()
    data["tolerancing"]["requirements"][0]["measure"] = "bogus"
    with pytest.raises(ValueError, match="unknown measure"):
        solve(data)


def test_restore_two_simultaneous_cold_interferences(tmp_path):
    data = pair()
    data["barrel"]["bore_mm"] = 12.001
    data["barrel"]["retainer"]["clearance_mm"] = .001
    data["optimize"]["variables"] = []
    data["optimize"]["thermal"]["variables"] = [
        dict(of="barrel", vary="bore_mm", bounds=[12, 12.2]),
        dict(of="retainer", vary="clearance_mm", bounds=[0, .4]),
    ]
    saved, result = solve(data)
    assert not result["initial_feasible"] and result["feasible"]
    assert result["min_radial_clearance_mm"] >= .02
    assert result["min_axial_clearance_mm"] >= .1
    assert [l["gap_after"] for l in saved["lenses"]] == [8, 41.6]
    assert max(peaks(saved, tmp_path)) == pytest.approx(result["merit"])


def test_no_single_ray_rms():
    with pytest.raises(ValueError, match="RMS search"):
        run_design(prescription_from_dict(pair()), optimize=True, rays=1)
