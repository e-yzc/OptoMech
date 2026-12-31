"""Priced allocation against analytic yield and independent grid traces."""

import itertools
import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy

ROOT = Path("examples/tolerancing")


def scene(name="cost"):
    return yaml.safe_load((ROOT / f"{name}.yaml").read_text())


def study(data):
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def curve():
    data = scene("fold")
    # A fixed 10 plus 8*(0.05 / width)^2, limited to 22.5 per attempt.
    price = dict(reference_scale=.05, reference_cost=8, exponent=2)
    variable = dict(error="fold.tilt_y_deg", min=.01, max=.08, cost=price)
    data["tolerancing"]["allocation"] = dict(
        variables=[variable], objective="maximize_yield", cost_budget=22.5,
        fixed_cost=10, samples=2048, validation_samples=8192, max_evaluations=48)
    return data


def test_power_curve_against_mirror_yield():
    result = study(curve()).allocate(seed=73)
    selected = result["selected"]
    width = selected["scales"]["fold.tilt_y_deg"]
    optimum = .05 * math.sqrt(8 / (22.5 - 10))
    assert width == pytest.approx(optimum, abs=.0003)
    assert result["baseline"]["training"]["cost"] == 18
    for phase in ("training", "validation"):
        p = selected[phase]
        assert p["budget_met"] and p["cost"] <= 22.5
        assert p["cost"] == pytest.approx(10+8*(.05/width)**2)
        assert p["cost_per_good"] == pytest.approx(p["cost"]/p["yield"])
    acceptance = math.degrees(math.atan(.1/100))/2
    assert selected["validation"]["yield"] == pytest.approx(acceptance/width, abs=.02)


@pytest.mark.parametrize("objective", ["maximize_yield", "minimize_cost", "minimize_cost_per_good"])
def test_all_objectives_against_independent_grid(objective, monkeypatch):
    data = scene()
    plan = data["tolerancing"]
    options = plan.pop("allocation")
    options["objective"] = objective
    if objective != "maximize_yield":
        del options["cost_budget"]
    if objective == "minimize_cost":
        options["target_yield"] = .83
    grid = []
    for a, b in itertools.product(*(v["grades"] for v in options["variables"])):
        plan["errors"][0]["sigma_mm"] = a["scale"]
        plan["errors"][1]["sigma_mm"] = b["scale"]
        result = study(data).monte_carlo(options["samples"], seed=73)
        cost = 30 + a["cost"] + b["cost"]
        grid.append((cost, result["yield"], {"beam.z": a["scale"], "camera.z": b["scale"]}))
    if objective == "maximize_yield":
        expected = min((p for p in grid if p[0] <= 55), key=lambda p: (-p[1], p[0]))
    elif objective == "minimize_cost":
        expected = min((p for p in grid if p[1] >= .83), key=lambda p: p[0])
    else:
        expected = min(grid, key=lambda p: p[0]/p[1])
    plan["allocation"] = options
    model = study(data)
    report = model.allocate(seed=73)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    assert model.allocate(seed=73) == report
    assert report["status"] == "enumerated" and report["evaluations"] == 9
    selected = report["selected"]
    assert selected["scales"] == expected[2]
    assert selected["training"]["yield"] == expected[1]
    assert selected["training"]["cost"] == expected[0] == sum(selected["variable_costs"].values()) + 30
    front = [(p["cost"], p["yield"]) for p in report["training_frontier"]]
    assert front == sorted((c, y) for c, y, _ in grid
                           if not any(cc <= c and yy >= y and (cc, yy) != (c, y) for cc, yy, _ in grid))
    for error in plan["errors"]:
        error["sigma_mm"] = expected[2][error["of"]+".z"]
    validation = study(data).monte_carlo(8192, seed=73, first=2048)
    assert selected["validation"]["passed"] == validation["passed"]


def test_budget_failure_zero_yield_and_truncated_grid():
    data = scene()
    plan = data["tolerancing"]
    options = plan["allocation"]
    options["cost_budget"] = 38
    selected = study(data).allocate()["selected"]["training"]
    assert selected["cost"] == 39 and not selected["budget_met"] and not selected["feasible"]
    options.update(objective="minimize_cost_per_good", cost_budget=70, max_evaluations=4)
    plan["requirements"][0]["max"] = 0
    report = study(data).allocate()
    assert report["status"] == "evaluation_limit" and report["evaluations"] == 4
    assert "training_frontier" not in report
    p = report["selected"]["validation"]
    assert p["yield"] == 0 and p["cost_per_good"] is None and not p["feasible"]


def test_mixed_grades_and_curve_with_sequential_refocus():
    data = scene("prescription")
    plan = data["tolerancing"]
    plan["rays_per_wavelength"] = 16
    plan["allocation"] = dict(
        objective="maximize_yield", cost_budget=17, samples=8, validation_samples=6,
        max_evaluations=12, variables=[
            dict(error="front.r1", grades=[dict(scale=.05, cost=10), dict(scale=.15, cost=5)]),
            dict(error="rear.gap_after", min=.1, max=.4, cost=dict(reference_cost=8, reference_scale=.25))])
    result = study(data).allocate(compensate=True)
    selected = result["selected"]
    assert selected["training"]["feasible"]
    assert selected["scales"]["front.r1"] in (.05, .15)
    assert result["evaluations"] <= 12
    plan["errors"][0]["half_width_mm"] = selected["scales"]["front.r1"]
    plan["errors"][4]["half_width_mm"] = selected["scales"]["rear.gap_after"]
    del plan["allocation"]
    check = study(data).monte_carlo(6, first=8, compensate=True)
    assert selected["validation"]["passed"] == check["aligned"]["passed"]


@pytest.mark.parametrize("change", [
    {"objective": "other"}, {"cost_budget": 0}, {"fixed_cost": -1},
    {"criterion": "wilson_lower"}, {"objective": "minimize_cost"},
])
def test_reject_invalid_constraints(change):
    data = scene()
    data["tolerancing"]["allocation"].update(change)
    with pytest.raises(ValueError):
        study(data)


def test_reject_bad_prices_and_mixed_units():
    data = scene()
    variables = data["tolerancing"]["allocation"]["variables"]
    grades = variables[0]["grades"]
    grades[1]["scale"] = grades[0]["scale"]
    with pytest.raises(ValueError, match="increasing"):
        study(data)
    grades.pop(1)
    grades[1]["scale"] = .1
    with pytest.raises(ValueError, match="initial"):
        study(data)
    variables[0] = dict(error="beam.z", min=.05, max=.1, weight=2)
    with pytest.raises(ValueError, match="all variables"):
        study(data)
    data = curve()
    data["tolerancing"]["allocation"]["variables"][0]["cost"]["exponent"] = -1
    with pytest.raises(ValueError, match="curve"):
        study(data)


def test_cost_per_good_favors_yield_over_lowest_price():
    data = scene("fold")
    grades = [dict(scale=.02, cost=9), dict(scale=.05, cost=4)]
    data["tolerancing"]["allocation"] = dict(
        objective="minimize_cost_per_good", fixed_cost=20, samples=1024,
        variables=[dict(error="fold.tilt_y_deg", grades=grades)])
    result = study(data).allocate()
    # The wide grade passes about 57.3% and costs 24 per attempt.
    # The narrow grade stays inside acceptance with certainty.
    assert result["baseline"]["training"]["cost_per_good"] > 29
    assert result["selected"]["training"]["cost_per_good"] == 29
    assert result["selected"]["validation"]["yield"] == 1


def test_wilson_target_independent_of_cost_budget():
    data = scene()
    options = data["tolerancing"]["allocation"]
    options.update(target_yield=.86, criterion="wilson_lower")
    report = study(data).allocate(seed=73)
    p = report["selected"]["training"]
    assert p["wilson_95"][0] < .86 < p["yield"]
    assert p["budget_met"] and not p["target_met"] and not p["feasible"]
