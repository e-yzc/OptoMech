"""Joint optimization uses one reference geometry across thermal conditions."""

import pytest

from optomech.view.lens.lens_search import solve


@pytest.fixture
def setup():
    design = dict(
        name="Thermal design", N=2, pupil=4, stop=1, rays=32,
        R1=50, T1=3, M1="N-BK7", D1=8, K1=0,
        R2=None, T2=91, M2="Air", D2=8, K2=0,
        spec=dict(fields=[[0, 0]], waves=[587.6], primary=1, ww=[1], fw=[1]),
    )
    env = dict(
        reference=20, aggregation="mean", glassCTE=7, spacerCTE=23, detectorCTE=100, dnDT=3,
        cases=[
            dict(name="Cold", temperature=-40, weight=3, optimize=True, verify=True),
            dict(name="Room", temperature=20, weight=0, optimize=False, verify=True),
            dict(name="Hot", temperature=80, weight=1, optimize=True, verify=True),
        ],
    )
    plan = dict(
        optimization=32, verification=53, bounds={"T2": [88, 101]}, environment=env,
        goals=[dict(measure="rms_radius_mm", target=0, weight=1)], custom=False,
    )
    return design, plan


@pytest.mark.parametrize("strategy", ["active-set", "projected", "poll"])
@pytest.mark.parametrize("custom", [False, True])
def test_joint_merit(setup, strategy, custom):
    p, plan = setup
    trial = solve(p, dict(plan, strategy=strategy, custom=custom, formula="worst"))
    run = trial["run"]
    cold, hot = run["conditions"]
    assert cold["before"] != hot["before"]
    assert run["initial_merit"] == pytest.approx((3 * cold["before"] + hot["before"]) / 4)
    assert run["merit"] == pytest.approx((3 * cold["after"] + hot["after"]) / 4)
    assert run["merit"] < run["initial_merit"]
    assert [row["name"] for row in run["verificationConditions"]] == ["Cold", "Room", "Hot"]
    assert all(row["ok"] for row in run["verificationConditions"])
    assert trial["design"]["p"]["R1"] == p["R1"]
    assert "_thermal_dn" not in trial["design"]["p"]


def test_worst_case_fixed_detector(setup):
    p, plan = setup
    plan["environment"]["aggregation"] = "worst"
    trial = solve(p, dict(plan, strategy="poll", custom=True, formula="abs(T2-96)"))
    # Opposite image gap expansions of 0.6% make 96 mm the exact minimax solution.
    assert trial["design"]["p"]["T2"] == pytest.approx(96, abs=0.0002)
    assert trial["run"]["merit"] == pytest.approx(0.576, abs=0.0002)


@pytest.mark.parametrize("custom", [False, True])
def test_adaptive_thermal_review_with_disabled_wavelength(setup, custom):
    p, plan = setup
    p["spec"].update(waves=[587.6, 656.3], ww=[1, 0])
    p["adaptive"] = dict(surfaces=[1, 2], margin_mm=.5)
    result = solve(p, dict(plan, custom=custom, formula="worst"))
    assert result["run"]["feasible"]
    assert result["design"]["p"]["spec"]["ww"] == [1, 0]
    checks = result["run"]["verificationConditions"]
    assert all(c["ok"] and c["lost"] == 0 and c["draftRMS"] is not None for c in checks)
    rows = result["design"]["rows"]
    assert (rows[1]["r"] is not None) == custom
    expected = max(row["r"] for row in rows if row["r"] is not None)
    assert checks[1]["worstRMS"] == pytest.approx(expected)


@pytest.fixture
def reference_lens(setup):
    p, plan = setup
    env = dict(plan["environment"], glassCTE=2000, dnDT=50)
    design = dict(p, T1=5, T2=95, D1=4.116, D2=4.116, rays=200)
    del design["spec"]  # Default two fields and three wavelengths from the reviewer’s prescription.
    return design, env


def test_verify_fixed_cold_clipping(reference_lens):
    from optomech.view.lens import calculate

    p, env = reference_lens
    check = calculate("trace", dict(p=p, verify=True, environment=env))
    assert check["referencePupil"]["ok"]
    assert not check["pupil"]["ok"]
    assert "Cold" in check["pupil"]["reason"]
    cold, room, hot = check["verificationConditions"]
    assert cold["lost"] == 222 and not cold["ok"]
    assert room["ok"] and hot["ok"]
    diagnosis = calculate("pupil", dict(p=p, optimization=200, custom=False, environment=env))
    assert sum(z["clip"] for z in diagnosis["rows"] if z["condition"] == "Cold") == cold["lost"]
    assert {z["condition"] for z in diagnosis["rows"]} == {"Reference", "Cold", "Hot"}


@pytest.mark.parametrize("once", [True, False])
def test_linked_apertures_use_all_temperatures(reference_lens, once):
    from optomech.view.lens import calculate

    p, env = reference_lens
    settings = dict(surfaces=[1, 2], margin_mm=.01, link_groups=True)
    request = dict(p=p, environment=env, once=once, rays=201, settings=settings)
    fitted = calculate("apertures", request)["p"]
    assert fitted["D1"] == fitted["D2"] > 4.6
    assert fitted["adaptive"] == (None if once else settings)
    assert fitted["rays"] == 200
    result = calculate("trace", dict(p=fitted, verify=True, environment=env))
    assert result["pupil"]["ok"]
    assert all(row["lost"] == 0 for row in result["verificationConditions"])


def test_verification_only_cold_case_blocks_trial(reference_lens, setup):
    p, env = reference_lens
    env["cases"][0]["optimize"] = False
    cfg = dict(setup[1], environment=env, verification=200)
    result = solve(p, cfg)
    assert result["run"]["referencePupil"]["ok"]
    assert not result["run"]["feasible"]
    assert not result["run"]["pupil"]["ok"]
    assert result["run"]["verificationConditions"][0]["lost"] == 222


def test_review_regressions_match_frozen_temperature_traces(reference_lens, setup):
    from optomech.view.lens.lens_environment import at_temperature
    from optomech.view.lens.lens_model import trace

    p, env = reference_lens
    p.update(D1=8, D2=8)
    plan = dict(setup[1], environment=env, verification=71, custom=True, formula="abs(T2-89)")
    result = solve(p, plan)
    reports = result["run"]["verificationConditions"]
    for case, report in zip(env["cases"], reports, strict=True):
        def radii(design):
            physical = at_temperature(dict(design, rays=71), env, case)
            return [row["r"] for row in trace(physical)["rows"]]

        before, after = radii(p), radii(result["design"]["p"])
        assert report["draftRMS"] == pytest.approx(max(before))
        assert report["worstRMS"] == pytest.approx(max(after))
        assert report["worstAt"] == after.index(max(after))
        delta = [y - x for x, y in zip(before, after, strict=True)]
        assert report["worse"] == sum(x > 0 for x in delta)
        if report["worse"]:
            assert report["increaseAt"] == delta.index(max(delta))
            assert report["increase"] == pytest.approx(max(delta))
    assert any(row["worse"] for row in reports)


def test_joint_probes_only_for_accepted_nonterminal_points(setup, monkeypatch):
    from optomech.sequential.surface_derivatives import SurfaceDerivatives
    from optomech.view.lens import calculate

    monkeypatch.setattr(SurfaceDerivatives, "directions", lambda *_: None)
    p, plan = setup
    request = dict(plan, p=p)
    goal = plan["goals"][0]
    ready = calculate("candidate", dict(request, goals=[dict(goal, tolerance_mm=1)]))["run"]
    assert ready["stop"] == "target_met"
    assert ready["condition_evaluations"] == 2
    assert ready["numerical_probes"] == 0
    solved = calculate("candidate", request)["run"]
    assert solved["numerical_probes"] > 0
    assert solved["merit"] < solved["initial_merit"]
