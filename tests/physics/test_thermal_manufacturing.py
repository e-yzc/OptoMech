"""Manufacturing merit and independent checks against the public tolerance API."""

from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy
from optomech.scene.sequential import prescription_from_dict
from optomech.sequential.design import prescription_data, run_design

SCENE = Path("examples/thermal/manufacturing.yaml")


def pair():
    data = yaml.safe_load(SCENE.read_text())
    data["tolerancing"]["rays_per_wavelength"] = 16
    data["optimize"]["variables"] = []
    plan = data["optimize"]["thermal"]
    plan["variables"] = [v for v in plan["variables"] if v["vary"] == "material"]
    plan["min_radial_clearance_mm"] = .01
    plan["manufacturing"].update(samples=12, validation_samples=37)
    return data


def solve(data, fields=None):
    result, report = run_design(prescription_from_dict(data), rays=24, optimize=True, fields_deg=fields)
    return prescription_data(result), report["optimization"]


@pytest.mark.parametrize("compensate", [False, True])
def test_merit_and_paired_population_replay(compensate):
    data = pair()
    cfg = data["optimize"]["thermal"]["manufacturing"]
    cfg["compensate"] = compensate
    data["tolerancing"]["correlations"] = [
        dict(errors=["front.gap_after", "rear.gap_after"], matrix=[[1, -.6], [-.6, 1]])
    ]
    data["tolerancing"]["compensators"][0]["repeatability_sigma"] = .003
    saved, report = solve(data, [[.5, 0]])
    assert saved["tolerancing"]["fields_deg"] == [[0, 0], [1, 0], [.5, 0]]
    assert report["manufacturing_rays_per_wavelength"] == 16
    assert len(report["combinations"]) == 8
    assert report["objective"] == "manufacturing"
    assert report["merit"] == min(c["merit"] for c in report["combinations"])
    engine = ToleranceStudy(yaml.safe_dump(saved))
    for name, seed, n in [("search", 73, 12), ("validation", 74, 37)]:
        actual = report[name]
        mc = engine.monte_carlo(n, seed=seed, compensate=compensate, details=True)
        expected = mc["aligned"] if compensate else mc
        assert (actual["samples"], actual["seed"]) == (n, seed)
        assert actual["passed"] == expected["passed"]
        assert actual["wilson_95"] == pytest.approx(expected["wilson_95"])
        assert actual["invalid_geometry"] == sum(
            (t["alignment"] if compensate else t)["result"].get("invalid_geometry", False)
            for t in mc["trials"])
    b = saved["barrel"]
    price = 60 + {"aluminum_6061_t6": 10, "titanium_grade_5": 22}[b["material"]]
    price += {"titanium_grade_5": 6, "aluminum_6061_t6": 3}[b["spacers"]["front"]["material"]]
    price += {.025: 9, .05: 4}[saved["tolerancing"]["errors"][3]["sigma_mm"]]
    assert report["cost"] == price
    loss = report["losses"]
    radial = max(0, 1-report["min_radial_clearance_mm"]/.03)
    axial = max(0, 1-report["min_axial_clearance_mm"]/.15)
    assert loss["margins"] == pytest.approx((radial+axial)/2)
    assert loss["thermal"] == pytest.approx(report["worst_rms_radius_mm"]/.015)
    assert loss["yield"] == pytest.approx(1-report["search"]["passed"]/12)
    merit = (5*loss["yield"]+loss["thermal"]+loss["margins"]+price/100)/8
    assert report["merit"] == pytest.approx(merit)


def test_grade_selection_changes_with_cost_and_yield_weights():
    data = pair()
    plan = data["optimize"]["thermal"]
    plan["variables"] = []
    cfg = plan["manufacturing"]
    cfg["processes"] = [dict(error="barrel.bore_diameter", grades=[
        dict(scale=.015, cost=8), dict(scale=.5, cost=1)])]
    data["tolerancing"]["requirements"] = [dict(at="image", measure="throughput", min=.1)]
    data["tolerancing"]["errors"] = data["tolerancing"]["errors"][:1]
    cfg.update(weights=dict(cost=1, thermal=0, margins=0, **{"yield": 0}), compensate=False, samples=32)
    cheap, a = solve(data)
    cfg["weights"].update(cost=0, **{"yield": 1})
    precise, b = solve(data)
    assert cheap["tolerancing"]["errors"][0]["half_width_mm"] == .5
    assert precise["tolerancing"]["errors"][0]["half_width_mm"] == .015
    assert b["search"]["passed"] == 32 > a["search"]["passed"]
    assert b["cost"] > a["cost"]
    assert a["search"]["invalid_geometry"] > 0
    assert solve(precise)[1]["merit"] == b["merit"]


def test_independent_validation_is_never_a_selection_input():
    data = pair()
    a, first = solve(data)
    data["optimize"]["thermal"]["manufacturing"]["validation_samples"] = 83
    b, second = solve(data)
    assert a["lenses"] == b["lenses"]
    assert a["barrel"] == b["barrel"]
    assert a["tolerancing"] == b["tolerancing"]
    assert first["search"] == second["search"]
    assert first["merit"] == second["merit"]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("samples", 0, "samples"),
    ("validation_samples", 1.5, "validation_samples"),
    ("rms_scale_mm", 0, "positive"),
    ("fixed_cost", -1, "fixed_cost"),
    ("weights", dict(cost=0, thermal=0, margins=0, **{"yield": 0}), "weights"),
    ("processes", [dict(error="bogus", grades=[])], "unknown or repeated"),
])
def test_invalid_manufacturing_plan(field, value, message):
    data = pair()
    data["optimize"]["thermal"]["manufacturing"][field] = value
    with pytest.raises(ValueError, match=message):
        solve(data)


def test_material_prices_must_cover_all_choices():
    data = pair()
    data["optimize"]["thermal"]["variables"][0]["costs"].pop("titanium_grade_5")
    with pytest.raises(ValueError, match="price every choice"):
        solve(data)


def test_fixed_cost_cannot_steer_recovery_from_infeasible_clearance():
    data = yaml.safe_load(SCENE.read_text())
    data["optimize"]["max_iterations"] = 1
    plan = data["optimize"]["thermal"]
    plan["variables"] = plan["variables"][:1]
    cfg = plan["manufacturing"]
    cfg.pop("processes")
    cfg.update(samples=7, validation_samples=15, fixed_cost=0,
               weights=dict(cost=1, thermal=0, margins=0, **{"yield": 0}))
    _, a = solve(data)
    cfg["fixed_cost"] = 60
    _, b = solve(data)
    assert not a["initial_feasible"] and a["feasible"]
    assert a["variables"] == b["variables"]
    assert a["validation"] == b["validation"]
    assert b["merit"] - a["merit"] == pytest.approx(.6)
