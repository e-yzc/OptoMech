"""Adaptive manufacturing must preserve fixed-budget decisions and replay."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy
from optomech.scene.sequential import prescription_from_dict
from optomech.sequential.design import prescription_data, run_design


def example():
    data = yaml.safe_load(Path("examples/thermal/adaptive.yaml").read_text())
    data["tolerancing"]["rays_per_wavelength"] = 16
    data["optimize"]["max_iterations"] = 3
    plan = data["optimize"]["thermal"]
    plan["min_radial_clearance_mm"] = .01
    plan["variables"] = plan["variables"][:2]
    plan["manufacturing"].update(samples=13, validation_samples=37,
                                 adaptive=dict(batch=3, validation_half_width=.001))
    return data


def solve(data):
    saved, report = run_design(prescription_from_dict(data), rays=24, optimize=True)
    return prescription_data(saved), report["optimization"]


@pytest.mark.parametrize("compensate", [True, False])
def test_adaptive_preserves_search_and_replays_holdout(compensate):
    data = example()
    cfg = data["optimize"]["thermal"]["manufacturing"]
    cfg["compensate"] = compensate
    data["tolerancing"]["compensators"][0]["repeatability_sigma"] = .003
    saved, report = solve(data)
    assert saved["optimize"]["thermal"]["manufacturing"]["adaptive"] == cfg.pop("adaptive")
    fixed, baseline = solve(data)
    assert fixed["barrel"] == saved["barrel"]
    assert fixed["lenses"] == saved["lenses"]
    assert fixed["tolerancing"] == saved["tolerancing"]
    stats = report.pop("adaptive")
    assert stats["pruned"] > 0
    assert stats["search_draws"] < stats["search_budget"]
    check = report.pop("validation")
    reference = baseline.pop("validation")
    assert report == baseline
    assert not check.pop("precision_reached")
    low, high = check.pop("confidence_sequence_95")
    reference.pop("wilson_95")
    assert check == reference
    n, k = check["samples"], check["passed"]
    assert n == 37
    # Uniform mixture probability of any pass count is 1/(n+1).
    for q in (low, high):
        if 0 < q < 1:
            assert math.comb(n, k)*q**k*(1-q)**(n-k) == pytest.approx(.05/(n+1))
    mc = ToleranceStudy(yaml.safe_dump(saved)).monte_carlo(n, seed=74, compensate=compensate)
    assert k == (mc["aligned"] if compensate else mc)["passed"]


@pytest.mark.parametrize("all_pass", [True, False])
def test_stops_at_first_precise_prefix(all_pass):
    data = example()
    data["optimize"]["variables"] = []
    plan = data["optimize"]["thermal"]
    plan["variables"] = plan["variables"][1:]
    cfg = plan["manufacturing"]
    cfg.pop("processes")
    cfg.update(compensate=False, validation_samples=101,
               adaptive=dict(batch=8, validation_half_width=.1))
    study = data["tolerancing"]
    study["errors"] = study["errors"][:1]
    study["requirements"] = [dict(at="image", measure="throughput", min=.1 if all_pass else 1)]
    _, result = solve(data)
    check = result["validation"]
    assert check["precision_reached"]
    n = check["samples"]
    assert n == 32
    assert check["passed"] == (n if all_pass else 0)
    bound = (.05/(n+1))**(1/n)
    assert check["confidence_sequence_95"] == pytest.approx([bound, 1] if all_pass else [0, 1-bound])


@pytest.mark.parametrize("key,value", [("batch", 0), ("batch", 2.5), ("batch", 14),
                                        ("validation_half_width", 0), ("validation_half_width", .5)])
def test_invalid_adaptive(key, value):
    data = example()
    data["optimize"]["thermal"]["manufacturing"]["adaptive"][key] = value
    with pytest.raises(ValueError, match=key):
        solve(data)


def test_budget_excludes_invalid_compensator_travel():
    data = example()
    data["tolerancing"]["compensators"][0]["min"] = -41
    opt = data["optimize"]
    opt.update(max_iterations=1, variables=opt["variables"][1:])
    plan = opt["thermal"]
    plan["variables"] = []
    cfg = plan["manufacturing"]
    cfg.pop("processes")
    cfg["compensate"] = False
    cfg["weights"]["yield"] = 0
    _, result = solve(data)
    # The 40 mm gap cannot accommodate 41 mm travel, even before sampling.
    assert result["evaluations"] == 3
    assert result["adaptive"]["search_budget"] == 2*cfg["samples"]
    assert result["adaptive"]["pruned"] == 1
