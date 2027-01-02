from copy import deepcopy

import pytest

from optomech.view.lens.lens_environment import at_temperature, resized_environment, validate_environment
from optomech.view.lens.lens_model import trace


@pytest.fixture
def env():
    return dict(reference=20, aggregation="mean", glassCTE=10, spacerCTE=20, detectorCTE=30, dnDT=5, cases=[
        dict(name="Cold", temperature=-80, weight=1, optimize=True, verify=True),
        dict(name="Hot", temperature=120, weight=1, optimize=True, verify=True),
    ])


@pytest.fixture
def lens():
    return dict(name="Thermal", N=2, pupil=4, stop=1, rays=21,
                R1=50, T1=3, M1="N-BK7", D1=6, K1=0,
                R2=None, T2=95, M2="Air", D2=6, K2=0)


def test_plano_convex_dispersion_and_power(lens, env):
    validate_environment(env)
    original = deepcopy(lens)
    nominal = trace(lens)
    assert at_temperature(lens, env, dict(temperature=20)) == original
    hot = trace(at_temperature(lens, env, env["cases"][1]))
    assert lens == original
    for i, wave in enumerate(hot["first"]):
        n = nominal["n"][i][0] + 0.0005
        assert hot["n"][i] == pytest.approx([n, 1])
        assert wave["efl"] == pytest.approx(50 * 1.001 / (n - 1))
    assert hot["p"]["T1"] == pytest.approx(3 * 1.001)
    assert hot["p"]["T2"] == pytest.approx(95 * 1.003)


def test_cemented_and_asphere(lens, env):
    p = dict(lens, N=4, M2=1.65, R2=-40, A2=[1e-4, 1e-8],
             R3=-60, M3="Air", T3=2, D3=6, K3=-1,
             R4=None, M4="Air", T4=90, D4=6, K4=0)
    q = at_temperature(p, env, env["cases"][0])
    assert q["A2"] == pytest.approx([1e-4 / .999, 1e-8 / .999**3])
    assert q["R2"] == pytest.approx(-40 * .999)
    assert q["R3"] == pytest.approx(-60 * .999)
    assert q["T3"] == pytest.approx(2 * .998)
    assert q["D4"] == pytest.approx(6 * .998)


def test_shared_diameter(lens, env):
    p = dict(lens, adaptive=dict(surfaces=[1, 2], margin_mm=.05, link_groups=True))
    q = resized_environment(p, env)
    assert q["D1"] == q["D2"]
    assert q["D1"] >= 4.1 / .999 - 1e-10
    for case in env["cases"]:
        assert all(row["hits"] == lens["rays"] for row in trace(at_temperature(q, env, case))["rows"])


@pytest.mark.parametrize("key, value", [("name", " hot "), ("temperature", -274), ("weight", 0), ("verify", 0)])
def test_environment_validation(env, key, value):
    env["cases"][0][key] = value
    with pytest.raises(ValueError):
        validate_environment(env)


def test_joint_thermal_yield(lens, env, monkeypatch):
    from optomech.tolerancing import ToleranceStudy
    from optomech.view.lens import tolerance

    # Collect the draws and actual focus settings without enabling large trial payloads in the UI.
    run = ToleranceStudy.monte_carlo

    def detailed(self, *args, **kwargs):
        return run(self, *args, details=True, **kwargs)

    monkeypatch.setattr(ToleranceStudy, "monte_carlo", detailed)

    lens.update(T2=94.74, spec=dict(fields=[[0, 0]], waves=[587.6], primary=1, ww=[1], fw=[1]))
    settings = dict(environment=env, minimum=1, maximum=5.5, refocus=True, travel=.2, resolution=.01,
                    budget=24, errors={"T2": .3}, mode="Monte Carlo", samples=128, seed=73)
    result = tolerance(lens, settings)
    cold, hot = result["thermal_cases"]
    # Rebuild every assembly from its sampled gap. Trace independently of the
    # native yield counters and intersect trial IDs, including after shared focus.
    for aligned in (False, True):
        passing = []
        for case, report in zip(env["cases"], (cold, hot), strict=True):
            ids = set()
            for trial in result["trials"]:
                p = dict(lens, T2=lens["T2"] + trial["offsets"][0])
                current = at_temperature(p, env, case)
                if aligned:
                    current["T2"] += trial["alignment"]["settings"][0]["actual"]
                row = trace(current, detail=False)["rows"][0]
                if row["r"] <= settings["maximum"] and 100 * row["trans"] >= settings["minimum"]:
                    ids.add(trial["index"])
            assert (report["aligned"] if aligned else report)["passed"] == len(ids)
            passing.append(ids)
        joint = set.intersection(*passing)
        overall = result["aligned"] if aligned else result
        assert overall["passed"] == len(joint)
        assert overall["yield"] == len(joint) / settings["samples"]
    assert result["passed"] == 41
    assert result["aligned"]["passed"] > result["passed"]
    assert result["aligned"]["passed"] <= min(c["aligned"]["passed"] for c in (cold, hot))
    for j, case in enumerate(env["cases"]):
        rms = trace(at_temperature(lens, env, case))["rows"][0]["r"]
        assert 1000 * result["nominal"]["measurements"][2 * j]["value"] == pytest.approx(rms)
    env["cases"][1]["verify"] = False
    assert tolerance(lens, settings)["passed"] == cold["passed"]


@pytest.mark.parametrize("strategy", ["active-set", "projected"])
def test_thermal_least_squares_shared_focus(lens, env, strategy, monkeypatch):
    """Fixed exit rays intersect a moving image plane along straight lines.

    Their squared spot radius is quadratic in the shared detector gap. Recover
    its exact minimum from three ordinary traces, independent of the solver.
    """
    from optomech.view.lens import lens_conditions
    from optomech.view.lens.lens_search import solve

    lens.update(T2=90, spec=dict(fields=[[0, 0]], waves=[587.6], primary=1, ww=[1], fw=[1]),
                adaptive=dict(surfaces=[1, 2], link_groups=True, margin_mm=.02))
    env["cases"][0]["weight"] = 3
    env["detectorCTE"] = 200
    plan = dict(environment=env, strategy=strategy, optimization=lens["rays"], verification=61,
                custom=False, bounds={"T2": [85, 105]}, goals=[dict(measure="rms_radius_mm", target=0)])
    prepared = []
    prepare = lens_conditions.PreparedPrescription

    def record(*args, **kwargs):
        prepared.append(args[0])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(lens_conditions, "PreparedPrescription", record)
    trial = solve(lens, plan)
    assert len(prepared) == len(env["cases"])
    run = trial["run"]
    assert run["jacobians"]["analytical"] > 0
    assert run["jacobians"]["numerical"] == 0
    assert run["cached_bundles"] > 0
    assert run["evaluations"] < 8

    def squared(gap):
        score = 0
        for case in env["cases"]:
            physical = at_temperature(dict(lens, T2=gap), env, case)
            radius = trace(physical, False)["rows"][0]["r"] / 1000
            score += radius**2 * case["weight"] / 4
        return score

    left, middle, right = map(squared, (90, 95, 100))
    expected = 95 + 2.5 * (left - right) / (left - 2 * middle + right)
    assert trial["design"]["p"]["T2"] == pytest.approx(expected, abs=1e-7)
    assert run["merit"] == pytest.approx(squared(expected), rel=1e-9)


def test_thermal_multi_variable_bounds_and_aperture_replay(lens, env):
    from optomech.view.lens.lens_search import solve

    lens["adaptive"] = dict(surfaces=[1, 2], link_groups=True, margin_mm=.05)
    plan = dict(environment=env, optimization=lens["rays"], verification=61, custom=False,
                bounds={"R1": [40, 55], "T1": [2, 4], "T2": [88, 105]},
                goals=[dict(measure="rms_radius_mm", target=0),
                       dict(measure="effective_focal_length_mm", target=85, weight=.001)])
    result = solve(lens, plan)
    q = result["design"]["p"]
    assert q["T2"] == 88 and q["T1"] == 2
    assert 40 < q["R1"] < 55 and q["R1"] != lens["R1"]
    assert q["D1"] == q["D2"] == resized_environment(q, env)["D2"]
    assert q["D1"] != resized_environment(lens, env)["D1"]
    run = result["run"]
    assert run["merit"] < run["initial_merit"]
    assert run["jacobians"]["numerical"] == 0
    assert all(row["ok"] and row["lost"] == 0 for row in run["verificationConditions"])
    # Rebuilding each condition from the selected physical geometry must
    # reproduce the streamed objective, even if case order changes.
    env["cases"].reverse()
    again = solve(q, plan)["run"]
    assert again["initial_merit"] == pytest.approx(run["merit"], rel=1e-11)
    assert again["evaluations"] == 1
    assert again["conditions"][0]["before"] == pytest.approx(run["conditions"][1]["after"])
