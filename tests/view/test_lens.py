import json

import pytest
import yaml

from optomech.view import lens as editor


@pytest.fixture
def singlet():
    return dict(
        name="Rim test",
        N=2,
        pupil=4,
        stop=1,
        rays=200,
        R1=50,
        T1=3,
        M1="N-BK7",
        D1=5,
        K1=0,
        R2=None,
        T2=95,
        M2="Air",
        D2=4.612489285647403,
        K2=0,
        spec=dict(fields=[[10, 0]], waves=[587.6], primary=1, ww=[1], fw=[1]),
    )


def test_asphere_editor_round_trip(singlet):
    p = dict(singlet, A1=[0, 1e-6, -2e-9], D2=6)
    opened = editor.load(editor.export(p)["text"], 200)
    assert opened["p"]["A1"] == p["A1"]
    assert editor.system(opened["p"]).surfaces[1].asphere == p["A1"][1:]
    assert opened["rows"][0]["r"] != editor.trace(dict(singlet, D2=6))["rows"][0]["r"]


@pytest.fixture
def plan():
    return dict(
        optimization=2000,
        verification=20000,
        bounds={"T2": [90, 100]},
        goals=[dict(measure="rms_radius_mm", target=0, weight=1)],
        custom=False,
    )


@pytest.mark.parametrize("strategy", ["active-set", "projected", "poll"])
@pytest.mark.parametrize("custom", [False, True])
def test_rim_rejection_on_every_solver(singlet, plan, strategy, custom):
    result = editor.solve(singlet, dict(plan, strategy=strategy, custom=custom, formula="worst"))
    json.dumps(result, allow_nan=False)
    run = result["run"]
    assert not run["feasible"]
    assert run["lost"] == 0
    pupil = run["pupil"]
    assert not pupil["ok"]
    assert pupil["hit"] == 1 and pupil["independent_hit"] == 1
    assert pupil["rim_lost"] == 1
    assert "S2" in pupil["reason"] and "587.6 nm" in pupil["reason"]


def test_standalone_verification_and_clipping_policy(singlet):
    p = dict(singlet, rays=20000)
    strict = editor.trace_request(p, dict(verify=True, freeze=True))
    assert strict["pupil"]["rim_lost"] == 1
    clip = dict(verify=True, allowClip=True, minHits=40, minPower=35, penalty=0.02)
    allowed = editor.trace_request(p, clip)
    assert allowed["pupil"]["ok"]
    one = editor.trace_request(dict(p, rays=2, D1=3.9), clip)
    assert one["rows"][0]["r"] is None
    assert not one["pupil"]["ok"] and one["pupil"]["min_hits"] == 1
    assert "Fewer than two" in one["pupil"]["reason"]


def test_independent_power_below_threshold_in_partial_final_batch(singlet):
    p = dict(singlet, rays=65537, D2=4.426)
    policy = dict(verify=True, allowClip=True, minHits=40, minPower=90.28, penalty=0.02)
    check = editor.trace_request(p, policy)["pupil"]
    assert check["power"] > 0.9028 > check["independent_power"]
    assert not check["ok"] and "independent pupil" in check["reason"]


def test_insufficient_sampling(singlet, plan):
    p = dict(singlet, rays=1)
    assert editor.trace(p)["rows"][0]["r"] is None
    with pytest.raises(ValueError, match="at least two"):
        editor.trace_request(p, dict(verify=True))
    with pytest.raises(ValueError, match="at least two"):
        editor.solve(singlet, dict(plan, verification=1))
    with pytest.raises(ValueError, match="at least two"):
        editor.focus_scan(p, dict(metric="RMS", width=0.2, steps=5))
    with pytest.raises(ValueError, match="at least two"):
        editor.tolerance(p, dict(mode="Sensitivity"))


def test_custom_zero_weight_review_matches_objective(singlet, plan):
    spec = dict(singlet["spec"], waves=[587.6, 486.1], ww=[1, 0])
    p = dict(singlet, D2=8, spec=spec)
    cfg = dict(plan, custom=True, formula="S2", optimization=200, verification=200)
    preview = editor.calculate("candidate", dict(cfg, p=p))
    assert preview["design"]["rows"][1]["r"] == pytest.approx(preview["run"]["merit"])
    assert preview["design"]["p"]["spec"]["ww"] == [1, 0]
    result = editor.solve(p, cfg)
    assert result["run"]["pupil"]["ok"]
    assert result["baseline"]["rows"][1]["r"] == pytest.approx(result["run"]["initial_merit"])
    assert result["design"]["rows"][1]["r"] == pytest.approx(result["run"]["merit"])
    assert result["design"]["p"]["spec"]["ww"] == [1, 0]


def test_pending_surfaces_roundtrip_and_stop(singlet):
    p = dict(singlet, M1="Air", unassigned=[1, 2])
    saved = editor.export(p)["text"]
    assert editor.load(saved, 200)["p"]["unassigned"] == [1, 2]
    mixed = dict(p, adaptive=dict(surfaces=[1], link_groups=True), unassigned=[2])
    opened = editor.load(editor.export(mixed)["text"], 200)["p"]
    assert opened["unassigned"] == [2] and opened["adaptive"] == mixed["adaptive"]
    with pytest.raises(ValueError, match="Pending surfaces"):
        editor.load(saved.replace("[1, 2]", "[1, 3]"), 200)
    raw = yaml.safe_load(saved)
    raw["surfaces"][1].pop("stop")
    with pytest.raises(ValueError, match="explicit aperture stop"):
        editor.load(yaml.safe_dump(raw), 200)


def test_workspace_lens_lifecycle_and_stale_write(tmp_path, singlet):
    from optomech.scene import SceneError
    from optomech.view.workspace import Workspace

    workspace = Workspace(tmp_path)
    blank = workspace.create({"template": "lens", "name": "New"})
    assert blank["editor"] == "lens"
    opened = workspace.lens_document(dict(blank, preview=20), save=False)
    assert opened["design"]["p"]["N"] == 0
    request = dict(blank, version=opened["version"], p=singlet)
    saved = workspace.lens_document(request, save=True)
    result = workspace.lens_document(dict(blank, preview=36), save=False)
    assert result["version"] == saved["version"]
    assert result["design"]["p"]["R1"] == 50
    assert result["design"]["rows"][0]["hits"] == 36
    with pytest.raises(SceneError, match="changed"):
        workspace.lens_document(request, save=True)
    workspace.create({"name": "Copy", "yaml": (tmp_path / blank["file"]).read_text()})
    bench = workspace.create({"name": "Bench"})
    entries = {item["file"]: item["editor"] for item in workspace.listing()["designs"]}
    assert entries == {"New.yaml": "lens", "Copy.yaml": "lens", "Bench.yaml": "bench"}
    with pytest.raises(SceneError, match="lens prescription"):
        workspace.lens_document(dict(bench, preview=36), save=False)
    with pytest.raises(SceneError, match="workspace"):
        workspace.lens_document(dict(request, file="../other.yaml"), save=True)


def test_blank_settings_survive_reopen(singlet):
    blank = dict(N=0, pupil=6, spec=singlet["spec"], name="First draft")
    data = editor.load(editor.export(blank)["text"], 20)["p"]
    assert data == dict(blank, rays=20, stop=1)


@pytest.mark.parametrize("custom", [False, True])
def test_optimizer_round_trip(singlet, custom):
    from optomech.sequential.exchange import system_from_dict

    settings = dict(
        bounds={"R1": [39, 71], "T2": [90, 100]},
        formula="worst + 0.01 * track",
        goals=[dict(measure="rms_radius_mm", target=0, weight=27, field_index=0, wavelength_nm=587.6)],
        custom=custom,
        strategy="projected",
        pupilPlan=dict(allowClip=False, minHits=90, minPower=80, penalty=.02),
        counts=[31, 501, 2003],
    )
    text = editor.calculate("export", dict(p=singlet, optimizer=settings))["text"]
    system_from_dict(yaml.safe_load(text))
    assert editor.load(text, 2)["p"]["rays"] == 2
    opened = editor.load(text, 2, restore_sampling=True)
    assert opened["optimizer"] == settings
    for mode in ("quick", "progressive", "full"):
        plan = dict(settings, solveMode=mode)
        assert editor.load(editor.export(singlet, plan)["text"], 2)["optimizer"] == plan
    with pytest.raises(ValueError, match="optimization mode"):
        editor.export(singlet, dict(settings, solveMode="unknown"))
    assert opened["p"]["rays"] == 31
    with pytest.raises(ValueError, match="limits"):
        editor.export(singlet, dict(settings, bounds={"R2": [1, 2]}))
    with pytest.raises(ValueError, match="solver"):
        editor.load(text.replace("projected", "unknown"), 2)
    blank = dict(N=0, pupil=6, spec=singlet["spec"], name="First draft")
    settings["bounds"] = {}
    assert editor.load(editor.export(blank, settings)["text"], 2)["optimizer"] == settings


def test_tolerance_settings_are_document_state(tmp_path, singlet):
    from optomech.view.workspace import Workspace

    study = dict(
        mode="Monte Carlo", samples=6, seed=41, maximum=37, minimum=75, refocus=True,
        travel=.3, resolution=.015, budget=17, stage=2, errors={"T2": .08, "R1": .07, "X2": .01},
    )
    settings = dict(
        bounds={}, formula="mean", goals=[dict(measure="rms_radius_mm", target=0, weight=1)],
        custom=False, strategy="active-set", counts=[31, 101, 201],
        pupilPlan=dict(allowClip=False, minHits=90, minPower=80, penalty=.02), tol=study,
    )
    workspace = Workspace(tmp_path)
    file = dict(workspace.create({"template": "lens", "name": "Tolerance"}), preview=31)
    opened = workspace.lens_document(file, save=False)
    workspace.lens_document(dict(file, version=opened["version"], p=singlet, optimizer=settings), save=True)
    loaded = workspace.lens_document(file, save=False)["design"]["optimizer"]["tol"]
    assert loaded == study
    assert list(loaded["errors"]) == list(study["errors"])
    settings["tol"] = dict(study, mode="Sensitivity", refocus=False, stage=0, errors={})
    text = editor.export(singlet, settings)["text"]
    assert editor.load(text, 31)["optimizer"] == settings
    for invalid in [
        {"mode": "unknown"}, {"stage": True}, {"errors": {"T3": .2}}, {"errors": {"T1": -.2}},
        {"maximum": "NaN"}, {"minimum": 101}, {"seed": -1}, {"samples": .5}, {"refocus": "false"},
    ]:
        with pytest.raises(ValueError):
            editor.export(singlet, dict(settings, tol=dict(study, **invalid)))


@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("strategy", ["active-set", "projected", "poll"])
def test_adaptive_coefficient_solver(singlet, plan, custom, strategy):
    p = dict(singlet, A1=[0, 0], adaptive=dict(surfaces=[1, 2], margin_mm=.05, link_groups=True))
    p = editor.draft(p)["p"]
    settings = dict(plan, strategy=strategy, custom=custom, optimization=31, verification=97,
                    bounds={"A4_1": [-.0001, .0001]})
    settings["formula"] = "(A4_1 * 1e5 - 1) * (A4_1 * 1e5 - 1)"
    result = editor.solve(p, settings)
    solved = result["design"]["p"]
    assert p["A1"] == [0, 0]
    assert solved["A1"][1] != 0
    assert solved["D1"] == solved["D2"]
    assert solved["D1"] != p["D1"]
    assert result["run"]["lost"] == 0
    if custom:
        assert solved["A1"][1] == pytest.approx(1e-5, abs=2e-8)


def test_invalid_geometry_names_both_surfaces(singlet):
    p = dict(singlet, T1=.001, A1=[0, .001])
    assert "surfaces 1 and 2" in editor.draft(p)["issue"]
    assert "surfaces 1 and 2" in editor.draft(dict(p, adaptive=dict(surfaces=[1, 2])))["issue"]


def test_environment_round_trip_and_verification(singlet):
    env = dict(reference=20, aggregation="mean", glassCTE=7, spacerCTE=23, detectorCTE=20, dnDT=2,
               cases=[dict(name="Hot", temperature=80, weight=2, optimize=True, verify=True),
                      dict(name="Cold", temperature=-20, weight=1, optimize=True, verify=False)])
    settings = dict(bounds={}, formula="worst", goals=[dict(measure="rms_radius_mm", target=0, weight=1)],
                    custom=True, strategy="poll",
                    pupilPlan=dict(allowClip=False, minHits=90, minPower=80, penalty=.02),
                    counts=[31, 501, 2003], environment=env)
    opened = editor.load(editor.export(singlet, settings)["text"], 31)
    assert opened["optimizer"]["environment"] == env
    result = editor.calculate("thermal", dict(p=opened["p"], environment=env))
    hot, = result["conditions"]
    assert hot["gap"] == pytest.approx(95 * (1 + 60 * 20e-6))
    assert hot["rows"][0]["hits"] > 0
    assert hot["first"][0]["efl"] != opened["first"][0]["efl"]
    selected = editor.calculate("condition", dict(p=opened["p"], environment=env, index=0))
    assert selected["first"] == hot["first"]
    assert selected["rows"][0]["r"] == hot["rows"][0]["r"]
    assert opened["p"]["T2"] == 95
    with pytest.raises(ValueError, match="operating condition"):
        editor.calculate("condition", dict(p=opened["p"], environment=env, index=-1))


def test_refocus_matches_weighted_focus_scan_without_changing_reference(singlet):
    spec = dict(fields=[[0, 0], [7, 0]], waves=[486.1, 587.6, 656.3], primary=2, fw=[1, 4], ww=[3, 1, 2])
    p = dict(singlet, spec=spec, D2=6, T2=110)
    expected = editor.focus_scan(p, dict(width=40, steps=5, metric="RMS"))
    out = editor.calculate("refocus", dict(p=p))
    assert out["shift"] == pytest.approx(expected["shift"])
    assert out["rms"] == pytest.approx(expected["score"])
    assert p["T2"] == 110
    focused = out["design"]["p"]
    assert focused == dict(p, T2=110 + out["shift"])
    assert editor.calculate("refocus", dict(p=focused))["shift"] == pytest.approx(0, abs=1e-10)
    zero = editor.calculate("refocus", dict(p=dict(p, T2=0)))
    assert zero["shift"] == pytest.approx(focused["T2"])


def test_refocus_shared_apertures_and_preview(singlet):
    p = dict(singlet, adaptive=dict(surfaces=[1, 2], margin_mm=.05, link_groups=True), rays=83)
    env = dict(reference=20, aggregation="mean", glassCTE=100, spacerCTE=20, detectorCTE=30, dnDT=5,
               cases=[dict(name="Cold", temperature=-80, weight=1, optimize=True, verify=True)])
    out = editor.calculate("refocus", dict(p=p, environment=env))
    design = out["design"]
    assert design["rays"] == 83
    assert design["p"]["D1"] == design["p"]["D2"]
    assert design["p"]["D1"] > editor.calculate("refocus", dict(p=p))["design"]["p"]["D1"]
    assert design["rows"][0]["r"] == pytest.approx(out["rms"])


@pytest.mark.parametrize(("changes", "reason"), [
    (dict(R1=None), "no measurable focus"),
    (dict(R1=-50), "No real best focus"),
    (dict(D2=1), "requires all weighted rays"),
    (dict(rays=1), "two preview rays"),
    (dict(T1=.001), "intersect"),
])
def test_refocus_rejects_invalid_systems(singlet, changes, reason):
    p = dict(singlet, spec={}, D2=6)
    with pytest.raises(ValueError, match=reason):
        editor.calculate("refocus", dict(p={**p, **changes}))


def test_preview_then_verification_preserves_rim_failure(singlet, plan, monkeypatch):
    from optomech.view.lens import lens_search

    request = dict(plan, p=singlet)
    expected = editor.calculate("solve", request)
    with monkeypatch.context() as patch:
        patch.setattr(lens_search, "review_trace", lambda *_: pytest.fail("verification ran too early"))
        preview = json.loads(json.dumps(editor.calculate("candidate", request), allow_nan=False))
    assert preview["design"]["rays"] == singlet["rays"]
    assert "pupil" not in preview["run"]
    assert "baseline" not in preview
    verified = editor.calculate("verify_solution", dict(request, candidate=preview["design"]["p"], run=preview["run"]))
    assert verified["run"].pop("elapsed_ms") >= 0
    assert verified == expected
    assert not verified["run"]["pupil"]["ok"]


def test_aperture_fit_cache_is_local_and_geometry_aware(singlet, monkeypatch):
    from optomech.view.lens import lens_environment as env

    p = dict(singlet, adaptive=dict(surfaces=[1, 2], margin_mm=.05, link_groups=True))
    calls = []
    resize = env.resized

    def fit_recording(candidate):
        calls.append(candidate["T1"])
        return resize(candidate)

    monkeypatch.setattr(env, "resized", fit_recording)
    fit = env.aperture_fitter(p, None, ["T1", "T2"])
    first = fit(p)
    moved = fit(dict(p, T2=98))
    assert moved == dict(first, T2=98)
    thicker = fit(dict(p, T1=5))
    assert thicker["D1"] == thicker["D2"] > first["D2"]
    assert fit(p) == first
    assert calls == [3, 5]
    env.aperture_fitter(p, None, ["T2"])(p)
    assert calls == [3, 5, 3]


def test_native_focus_reuses_fit(singlet, plan, monkeypatch):
    from optomech.sequential import surface_problem

    p = dict(singlet, adaptive=dict(surfaces=[1, 2], margin_mm=.05, link_groups=True))
    calls = []
    fit = surface_problem.fit_apertures

    def record(spec, *args):
        calls.append(spec.surfaces[2].thickness)
        return fit(spec, *args)

    monkeypatch.setattr(surface_problem, "fit_apertures", record)
    preview = editor.calculate("candidate", dict(plan, p=p))
    assert preview["run"]["evaluations"] > 1
    assert len(calls) == 1
