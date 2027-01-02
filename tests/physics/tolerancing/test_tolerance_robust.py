"""Analytic limits, native search objectives and out-of-sample verification."""

import math
import statistics
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance

EXAMPLES = Path("examples/tolerancing")


def scene(name="robust"):
    return yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text())


def prepare(data):
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def test_correlated_gaussian_difference_and_replay(monkeypatch):
    study = prepare(scene())
    result = study.monte_carlo(10000, seed=43, details=True)
    draws = [t["offsets"] for t in result["trials"]]
    a, b = zip(*draws, strict=True)
    assert statistics.correlation(a, b) == pytest.approx(0.6, abs=0.025)
    # Reflection in a vertical plane preserves height.
    sigma = math.sqrt(.09**2 + .08**2 - 2*.6*.09*.08)
    normal = statistics.NormalDist(.06, sigma)
    assert result["yield"] == pytest.approx(normal.cdf(.1)-normal.cdf(-.1), abs=.015)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    assert study.replay(513, seed=43) == result["trials"][513]
    assert study.sensitivity()["trials"][2]["offsets"] == [.06, -.08]


@pytest.mark.parametrize("rho", [-1, 1, .6])
def test_uniform_copula_and_joint_bounds(rho):
    data = scene()
    plan = data["tolerancing"]
    plan["errors"] = [dict(of=name, vary="z", half_width_mm=.1) for name in ("beam", "camera")]
    plan["correlations"][0]["matrix"] = [[1, rho], [rho, 1]]
    study = prepare(data)
    draws = study.monte_carlo(4096, seed=11, details=True)["trials"]
    a, b = zip(*(t["offsets"] for t in draws), strict=True)
    assert max(map(abs, a+b)) <= .1
    assert statistics.stdev(b) == pytest.approx(.1/math.sqrt(3), abs=.002)
    assert statistics.correlation(a, b) == pytest.approx(6/math.pi*math.asin(rho/2), abs=.03)
    expected = 0 if rho == 1 else .2
    assert study.worst_case()["measurements"][0]["value"] == pytest.approx(expected, abs=1e-12)


def test_box_witness_and_recovery():
    result = prepare(scene()).worst_case()
    assert not result["passed"] and not result["global_guarantee"]
    assert result["offsets"] == pytest.approx({"beam.z": .33, "camera.z": -.24})
    assert result["measurements"][0]["value"] == pytest.approx(.57)
    study = prepare_tolerance(EXAMPLES / "recovery.yaml")
    for compensate, angle in ((False, .05), (True, .02)):
        result = study.worst_case(compensate=compensate)
        assert result["measurements"][0]["value"] == pytest.approx(100*math.tan(math.radians(2*angle)))


@pytest.mark.parametrize("allocate", [True, False])
def test_population_matches_fresh_traces(allocate, monkeypatch):
    data = scene()
    plan = data["tolerancing"]
    study = prepare(data)
    method = study.allocate if allocate else study.robust_design
    result = method(seed=73)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    assert result == method(seed=73)
    assert result["evaluations"] <= result["max_evaluations"]
    chosen = result["selected"]
    if allocate:
        widths = chosen["scales"]
        assert chosen["training"]["cost"] == pytest.approx(.18/widths["beam.z"]+.08/widths["camera.z"])
        assert chosen["training"]["target_met"]
        for row in plan["errors"]:
            row["sigma_mm"] = widths[row["of"]+".z"]
    else:
        # Centering the detector on the source bias maximizes Gaussian yield.
        bias = chosen["biases"]["camera.z"]
        assert bias == pytest.approx(.06, abs=.01)
        plan["errors"][1]["bias"] = bias
    assert chosen["validation"]["yield"] > result["baseline"]["validation"]["yield"]
    assert chosen["validation"]["first"] == chosen["training"]["samples"]
    for phase in ("training", "validation"):
        p = chosen[phase]
        replay = prepare(data).monte_carlo(p["samples"], first=p["first"], seed=73)
        assert p["passed"] == replay["passed"]
        assert p["wilson_95"] == replay["wilson_95"]
        if allocate:
            assert p["target_met"] == (p["wilson_95"][0] >= .9)


def test_widest_feasible_uniform_scale_and_infeasible_target():
    data = scene("fold")
    plan = data["tolerancing"]
    variable = dict(error="fold.tilt_y_deg", min=.01, max=.08)
    plan["allocation"] = dict(variables=[variable], samples=2048, target_yield=.8, max_evaluations=48)
    result = prepare(data).allocate(seed=10)["selected"]
    expected = math.degrees(math.atan(.1/100))/2/.8
    assert result["scales"]["fold.tilt_y_deg"] == pytest.approx(expected, abs=.002)
    assert result["training"]["target_met"]
    variable["min"] = .049
    assert not prepare(data).allocate(seed=10)["selected"]["training"]["target_met"]


def test_sequential_refocus_and_invalid_prescription():
    data = scene("prescription")
    plan = data["tolerancing"]
    plan["rays_per_wavelength"] = 16
    plan["robust_design"] = dict(variables=[dict(error="rear.gap_after", min=-.2, max=.2)],
                                 samples=8, validation_samples=5, max_evaluations=5)
    study = prepare(data)
    report = study.robust_design(compensate=True)
    assert report["baseline"]["training"]["passed"] == study.monte_carlo(8, compensate=True)["aligned"]["passed"]
    plan["errors"][1]["half_width_mm"] = 5
    assert prepare(data).worst_case()["invalid_geometry"]


@pytest.mark.parametrize("matrix", [[[1, .1], [.2, 1]], [[1, 2], [2, 1]], [[1]], [[1, 0], [0, 0]]])
def test_invalid_matrix(matrix):
    data = scene()
    data["tolerancing"]["correlations"][0]["matrix"] = matrix
    with pytest.raises(ValueError, match="correlation"):
        prepare(data)


def test_indefinite_matrix_and_invalid_variables():
    data = scene()
    plan = data["tolerancing"]
    plan["errors"].append(dict(of="beam", vary="x", sigma_mm=.01))
    group = plan["correlations"][0]
    group["errors"].append("beam.x")
    group["matrix"] = [[1, .9, .9], [.9, 1, -.9], [.9, -.9, 1]]
    with pytest.raises(ValueError, match="semidefinite"):
        prepare(data)
    del plan["correlations"]
    plan["allocation"]["variables"][0]["min"] = .1
    with pytest.raises(ValueError, match="bounds"):
        prepare(data)
