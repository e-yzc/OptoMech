"""Sequential barrel mechanics, from annular contacts to optical yield."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.scene.sequential import prescription_from_dict
from optomech.sequential.design import prescription_data, run_design
from optomech.tolerancing import thermal, tolerance_report

PAIR = Path("examples/thermal/barrel.yaml")


def pair():
    return yaml.safe_load(PAIR.read_text())


def study(data):
    return ToleranceStudy(yaml.safe_dump(data))


def sag(radius, r):
    return radius - math.sqrt(radius**2 - r**2)


def test_seats_spacer_retainer_and_sensor():
    cold, room, _ = thermal(PAIR)["thermal_cases"]
    scales = {m["role"]: m["scale"] for m in cold["models"]}
    a, t, g = scales["housing"], scales["spacer"], 1 - 40 * 7.1e-6
    rear = 14 - sag(46, 5)
    spacer = 8 + sag(50, 5.25)
    flange = rear + 41.405356223581208 - 5
    assert room["barrel"]["gaps_mm"] == pytest.approx([8, 41.405356223581208])
    assert room["barrel"]["lenses"][0]["spacer_length_mm"] == pytest.approx(spacer)
    b = cold["barrel"]
    first = -sag(46*g, 5*a)
    second = first + 3*g + spacer*t - sag(50*g, 5.25*t)
    image = flange*a + 5*scales["detector_flange"]
    assert b["lenses"][0]["vertex_mm"] == pytest.approx(first)
    assert b["lenses"][0]["radial_clearance_mm"] == pytest.approx((12.04*a - 12*g)/2)
    assert b["lenses"][0]["spacer_radial_clearance_mm"] == pytest.approx((12.04*a - 12*t)/2)
    assert b["gaps_mm"] == pytest.approx([second-first-3*g, image-second-3*g], abs=1e-11)
    assert b["axial_clearance_mm"] == pytest.approx((rear+2.15)*a-2*scales["retainer"]-second-3*g)


@pytest.mark.parametrize("axis", ["thickness", "gap_after", "wedge_x_deg"])
def test_as_built_stack_against_explicit_prescription(axis):
    data = pair()
    data.pop("thermal")
    error = dict(of="front", vary=axis)
    if axis == "wedge_x_deg":
        error["half_width_deg"] = .02
    else:
        error["half_width_mm"] = .03
    data["tolerancing"]["errors"] = [error]
    result = study(data).sensitivity()
    data.pop("barrel")
    for trial in result["trials"]:
        x = trial["offsets"][0]
        motion = 6*math.tan(math.radians(abs(x))) if axis == "wedge_x_deg" else x
        gap_change = 0 if axis == "thickness" else motion
        assert trial["barrel"]["gaps_mm"] == pytest.approx([8+gap_change, 41.405356223581208-motion])
        assert trial["barrel"]["axial_clearance_mm"] == pytest.approx(.15-motion)
        data["lenses"][0]["gap_after"] = 8 + (motion if axis == "wedge_x_deg" else 0)
        data["lenses"][1]["gap_after"] = 41.405356223581208-motion
        expected = study(data).sensitivity()["trials"][trial["index"]]
        for v, w in zip(trial["result"]["measurements"], expected["result"]["measurements"], strict=True):
            assert v["value"] == pytest.approx(w["value"], abs=1e-11)


@pytest.mark.parametrize(("target", "axis", "sign", "reason"), [
    ("barrel", "bore_diameter", -1, "radial interference"),
    ("rear", "thickness", 1, "axial interference"),
    ("front", "gap_after", 1, "axial interference"),
])
def test_factory_rejects_interference(target, axis, sign, reason):
    data = pair()
    data["tolerancing"]["errors"] = [dict(of=target, vary=axis, half_width_mm=.2)]
    result = study(data).sensitivity(compensate=True)
    assert result["factory_invalid_geometry"] == 1
    bad = result["trials"][int(sign > 0)]
    assert reason in bad["assembly_error"]
    assert bad["result"]["invalid_geometry"]
    assert not bad["alignment"]["result"]["passed"]


def test_cold_interference_and_report():
    data = pair()
    data["barrel"]["bore_mm"] = 12.005
    data["tolerancing"]["errors"] = [dict(of="rear", vary="index", half_width_index=.0001)]
    r = study(data).sensitivity()
    assert r["factory_invalid_geometry"] == 0
    assert r["invalid_geometry"] == 2
    assert "radial interference" in r["thermal_cases"][0]["assembly_error"]
    assert "assembly_error" not in r["thermal_cases"][1]
    for fmt in ("html", "csv"):
        report = tolerance_report(r, fmt)
        assert "radial interference" in report and "axial clearance" in report


def test_nonadjacent_retainer_collision():
    data = pair()
    data.pop("optimize")
    data["lenses"][0].update(r1=math.inf, r2=6.1, gap_after=1)
    data["lenses"][1].update(r1=math.inf, thickness=.5, diameter=6)
    data["barrel"]["spacers"]["front"].update(id_mm=4, od_mm=6)
    data["barrel"]["retainer"]["id_mm"] = 4
    assert 3 + sag(6.1, 5) > 4.65
    with pytest.raises(ValueError, match="downstream seat"):
        study(data)


def test_aperture_clips_and_surface_conversion_cannot_lose_barrel():
    data = pair()
    data["barrel"]["shoulder_id_mm"] = 2
    spec = prescription_from_dict(data)
    _, result = run_design(spec, rays=200)
    assert result["barrel"]["lenses"][0]["clear_aperture_mm"] == 2
    assert all(source["hits"] == 50 for source in result["by_source"].values())
    assert study(data).sensitivity()["nominal"]["measurements"][0]["coverage"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="barrel"):
        run_design(spec, configurations={"test": {}})


def test_field_grid_preserves_barrel_and_study():
    data = pair()
    data.update(fields_deg=[[0, 0], [0, 1]], field_weights=[1, 0.5])
    solved, _ = run_design(prescription_from_dict(data), optimize=True, rays=64)
    output = prescription_data(solved)
    for key in ("fields_deg", "field_weights", "barrel", "thermal", "tolerancing"):
        assert output[key] == data[key]


def test_optimization_roundtrip_and_replay():
    data = pair()
    data["lenses"][1]["gap_after"] = 42
    solved, report = run_design(prescription_from_dict(data), optimize=True)
    output = prescription_data(solved)
    for key in ("barrel", "thermal", "tolerancing"):
        assert output[key] == data[key]
    assert abs(report["image_gap_mm"]-42) > .1
    assert study(output).sensitivity()["barrel"] == report["barrel"]
    engine = prepare_tolerance(PAIR)
    result = engine.monte_carlo(12, seed=777, compensate=True, details=True)
    assert result["trials"][5] == engine.replay(5, seed=777, compensate=True)
    for trial in result["trials"]:
        alignment = trial["alignment"]
        for before, after in zip(trial["barrel_cases"], alignment["barrel_cases"], strict=True):
            if "barrel" in before and "barrel" in after:
                delta = after["barrel"]["image_mm"] - before["barrel"]["image_mm"]
                assert delta == pytest.approx(alignment["settings"][0]["actual"], abs=1e-11)


def test_conflicting_gap_constraints():
    data = pair()
    data["thermal"]["gaps"] = {"front": {"material": "fixed"}}
    with pytest.raises(ValueError, match="both constrain"):
        study(data)
