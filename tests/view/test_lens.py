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
