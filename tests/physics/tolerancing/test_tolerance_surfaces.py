"""Regression, analytic and rebuilt-prescription checks for native tolerance studies."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.scene import prescription_from_dict
from optomech.sequential.design import PreparedPrescription
from optomech.tolerancing import tolerance_report

ROOT = Path("examples/tolerancing")
PAIR = ROOT / "doublet.yaml"


def build(data):
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def test_two_position_refocus_examines_other_setting():
    data = yaml.safe_load((ROOT / "prescription.yaml").read_text())
    spec = data["tolerancing"]
    spec["errors"] = [dict(of="rear", vary="gap_after", half_width_mm=.00001, bias=.3)]
    spec["compensators"][0].update(min=-.3, max=0, resolution=.3)
    spec["max_evaluations"] = 2
    result = build(data).sensitivity(compensate=True)
    assert result["passed"] == 0 and result["aligned"]["recovered"] == 2
    for trial in result["trials"]:
        a = trial["alignment"]
        assert a["search_status"] == "target_met"
        assert a["settings"][0]["actual"] == -.3 and a["evaluations"] == 2


@pytest.mark.parametrize("name", ["prescription", "doublet"])
def test_worst_case_diagnostics_and_verification(name):
    study = prepare_tolerance(ROOT / f"{name}.yaml")
    result = study.worst_case(compensate=True)
    index = result["limiting_requirement"]
    v = result["measurements"][index]
    ref = study.sensitivity()["requirements"][index]
    for key in ("at", "measure", "field_deg", "wavelength_nm", "min_coverage", "min" if "min" in ref else "max"):
        assert v[key] == ref[key]
    adjustment = result["alignment"]
    setting, = adjustment["settings"]
    assert setting["bounds"][0] <= setting["command"] == setting["actual"] <= setting["bounds"][1]
    for fmt in ("html", "csv"):
        text = tolerance_report(result, fmt)
        assert f'{v["wavelength_nm"]} nm' in text and "adjust_gap_mm" in text and "Limiting" in text
    assert not result["global_guarantee"]


@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
def test_surface_errors_match_rebuilt_doublet(aiming):
    data = yaml.safe_load(PAIR.read_text())
    data["aiming"] = aiming
    spec = data["tolerancing"]
    spec["errors"] += [dict(of="S4", vary="conic", half_width_conic=.1),
                       dict(of="S3", vary="tilt_x_deg", half_width_deg=.05),
                       dict(of="S4", vary="decenter_y", half_width_mm=.1)]
    result = build(data).sensitivity()
    assert result["kind"] == "sequential-surfaces"
    assert result["rays_per_trial"] == 73*6
    assert result["invalid_geometry"] == 0
    original = prescription_from_dict(data)
    for trial in result["trials"]:
        k = trial["index"]//2
        row = spec["errors"][k]
        delta = trial["offsets"][k]
        i = int(row["of"][1:])
        axis = row["vary"]
        if axis == "index":
            continue  # dispersion-preserving offset checked separately
        if axis == "tilt_x_deg":
            update = {"tilt_deg": [delta, 0, 0]}
        elif axis == "decenter_y":
            update = {"decenter_mm": [0, delta]}
        else:
            update = {axis: data["surfaces"][i][axis]+delta}
        reference = PreparedPrescription(original.configured({i: update}), rays=73).trace()
        values = trial["result"]["measurements"]
        for f, field in enumerate(reference["fields"]):
            for w, channel in enumerate(field["by_source"].values()):
                j = f*3+w
                assert values[j]["value"] == pytest.approx(channel["rms_radius_mm"], abs=1e-11)
                assert values[j+6]["value"] == pytest.approx(channel["power"]/channel["incident_power"], abs=1e-12)


def test_shared_cemented_index_changes_transmission_on_both_sides():
    data = yaml.safe_load(PAIR.read_text())
    data["fields_deg"] = [[0, 0]]
    del data["field_weights"]
    data["surfaces"] = [dict(thickness=math.inf), dict(stop=True, thickness=3, material=1.5),
                        dict(thickness=2, material=1.7), dict(thickness=30), {}]
    spec = data["tolerancing"]
    spec["errors"] = [dict(of="S1", vary="index", half_width_index=.02)]
    del spec["compensators"], spec["max_evaluations"]
    for trial in build(data).sensitivity()["trials"]:
        n = 1.5+trial["offsets"][0]
        transmission = math.prod(4*a*b/(a+b)**2 for a, b in [(1, n), (n, 1.7), (1.7, 1)])
        for m in trial["result"]["measurements"][3:]:
            assert m["value"] == pytest.approx(transmission, abs=1e-13)


def test_surface_search_replay_and_invalid_geometry(monkeypatch):
    data = yaml.safe_load(PAIR.read_text())
    spec = data["tolerancing"]
    spec["allocation"] = dict(objective="maximize_yield", cost_budget=4, samples=16, validation_samples=10,
                              variables=[dict(error="S3.radius", grades=[dict(scale=.01, cost=4),
                                                                        dict(scale=.05, cost=1)])])
    study = build(data)
    report = study.allocate(seed=73)
    assert report["status"] == "enumerated"
    mc = study.monte_carlo(16, seed=73, details=True)
    assert mc["passed"] == report["baseline"]["training"]["passed"]
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    assert mc["trials"][8] == study.replay(8, seed=73)
    assert study.allocate(seed=73) == report
    spec["errors"][3]["half_width_mm"] = 5
    invalid = build(data).sensitivity(compensate=True)["trials"][6]
    assert invalid["result"]["invalid_geometry"]
    assert invalid["alignment"]["search_status"] == "invalid_geometry"


@pytest.mark.parametrize("row", [
    dict(of="S1", vary="radius", sigma_mm=.1),
    dict(of="S0", vary="tilt_x_deg", sigma_deg=.1),
    dict(of="S5", vary="index", sigma_index=.001),
    dict(of="S6", vary="thickness", sigma_mm=.1),
])
def test_reject_nonphysical_surface_variable(row):
    data = yaml.safe_load(PAIR.read_text())
    data["tolerancing"]["errors"] = [row]
    with pytest.raises(ValueError):
        build(data)


def test_exported_surface_table_and_asphere_coefficient():
    from optomech.sequential.exchange import system_from_dict

    data = yaml.safe_load(PAIR.read_text())
    obj = system_from_dict(data)
    table = obj.data()  # Explicit empty coating strings, null apertures and infinite radii.
    table["tolerancing"] = data["tolerancing"]
    table["tolerancing"]["errors"] = [dict(of="S4", vary="a4", half_width_coefficient=1e-8)]
    result = build(table).sensitivity()
    assert result["errors"][0]["unit"] == "coefficient"
    for trial in result["trials"]:
        terms = list(obj.surfaces[4].asphere)
        terms[0] += trial["offsets"][0]
        current = obj.configured({4: {"asphere": terms}})
        ref = PreparedPrescription(current, rays=73).trace()["fields"][1]["by_source"]["source_2"]
        assert trial["result"]["measurements"][4]["value"] == pytest.approx(ref["rms_radius_mm"], abs=1e-11)


def test_folded_refocus_restores_parabolic_mirror_focus():
    data = dict(kind="sequential-surfaces", name="Reflector", entrance_pupil_mm=4, wavelengths_nm=[550],
                surfaces=[dict(thickness=math.inf),
                          dict(mirror=True, stop=True, semi_diameter=3, thickness=-50, a2=-1/200), {}])
    data["tolerancing"] = dict(
        errors=[dict(of="S1", vary="thickness", half_width_mm=.1)],
        requirements=[dict(at="image", measure="rms_radius_mm", max=1e-8)],
        compensators=[dict(of="S1", vary="adjust_gap_mm", min=-.1, max=.1, resolution=.1)])
    result = build(data).sensitivity(compensate=True)
    assert result["passed"] == 0 and result["aligned"]["passed"] == 2
    for trial in result["trials"]:
        assert trial["alignment"]["settings"][0]["actual"] == -trial["offsets"][0]


def test_internal_stop_reaims_after_index_error():
    data = dict(kind="sequential-surfaces", name="Window", entrance_pupil_mm=4, wavelengths_nm=[550],
                fields_deg=[[25, 0]], aiming="iterative",
                surfaces=[dict(thickness=math.inf), dict(thickness=6, material=1.5),
                          dict(stop=True, semi_diameter=2, thickness=20), {}])
    data["tolerancing"] = dict(
        errors=[dict(of="S1", vary="index", half_width_index=.02)],
        requirements=[dict(at="image", measure="centroid_displacement_mm", max=1e-10)])
    result = build(data).sensitivity()
    # A parallel plate changes the required launch point. Aiming back at the
    # same stop leaves the emergent angle and position at the image unchanged.
    assert result["passed"] == 2
    for trial in result["trials"]:
        assert trial["result"]["measurements"][0]["coverage"] == 1


def test_coordinate_break_moves_all_following_planes():
    data = dict(kind="sequential-surfaces", name="Break", entrance_pupil_mm=2, wavelengths_nm=[550],
                surfaces=[dict(thickness=math.inf), dict(stop=True, semi_diameter=2, thickness=3),
                          dict(coordinate_break=True, thickness=1), dict(thickness=10), {}])
    data["tolerancing"] = dict(
        errors=[dict(of="S2", vary="decenter_x", half_width_mm=.125)],
        requirements=[dict(at="image", measure="centroid_displacement_mm", max=.15)])
    for trial in build(data).sensitivity()["trials"]:
        assert trial["result"]["measurements"][0]["value"] == pytest.approx(.125, abs=1e-13)
