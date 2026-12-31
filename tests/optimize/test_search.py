"""Regression cases for bounded steps, local models and trace budgets."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech import SceneError, optimize_design, prepare_scene
from optomech.optimize.solver import _probes, least_rays, optimize, optimize_dict

EXAMPLES = Path("examples")
XY = {"camera.x": (-1., 1.), "camera.y": (-1., 1.)}


def design():
    return prepare_scene(EXAMPLES / "worst_field.yaml", history=False, wave=False)


@pytest.mark.parametrize("gap", [0., 0.001])
@pytest.mark.parametrize("ratio", [1., -0.5])
def test_tangent_at_absolute_constraint(gap, ratio):
    def margin(e):
        return gap - abs(ratio * e.params["camera.x"] - e.params["camera.y"])

    result = optimize_design(design(), XY, lambda e: -e.params["camera.x"], constraints=[margin])
    assert result["feasible"] and result["objective"] == pytest.approx(-1, abs=5e-5)


def test_linear_half_space_projection():
    # The two opposite limits define a tilted straight line.
    line = lambda e: e.params["camera.x"] - 2 * e.params["camera.y"]
    r = optimize_design(design(), XY, lambda e: -e.params["camera.x"],
                        constraints=[lambda e: 1e-7 - line(e), lambda e: 1e-7 + line(e)])
    assert r["feasible"] and r["objective"] == pytest.approx(-1, abs=5e-5)


def test_rounding_cache_and_separate_verification():
    data = yaml.safe_load((EXAMPLES / "worst_field.yaml").read_text())
    data["optimize"]["variables"][0].update(min=9.999997, max=10.000003)
    result, solved = optimize_dict(data, summarize=False)
    assert solved["elements"][0]["position"][2] == 10.000003
    assert result["evaluations"] <= 7 + 1
    native, _ = optimize(yaml.safe_dump(data), collision_mode="skipped")
    assert native["evaluations"] == result["evaluations"]
    assert native["objective"] == result["objective"]


def test_narrow_probes_respect_both_stops():
    x = [0., 2e-6, 0.]
    steps, points = _probes(x, [-3e-6, 0., -1.], [3e-6, 2e-6, 1.])
    assert steps == [3e-6, -2e-6, 1e-5]
    np.testing.assert_allclose(np.asarray(points) - x, np.diag(steps))


def test_batch_and_serial_agree(monkeypatch):
    d = design()
    batches = []
    original = d.evaluate_many

    def record(candidates):
        batches.append(len(candidates))
        return original(candidates)

    monkeypatch.setattr(d, "evaluate_many", record)
    merit = lambda e: float(np.sum(e.hits("camera").local[:, :2]**2))
    a = optimize_design(d, XY, merit, batch_size=3)
    assert max(batches) == 3
    batches.clear()
    b = optimize_design(d, XY, merit, batch_size=1)
    assert max(batches) == 1 and a == b


def test_multistart_shares_limits_and_verifies_best():
    d = design()

    def merit(e):
        x = e.params["camera.x"]
        return min(x*x + 0.1, 16*(x - 0.87)**2)

    bounds = {"camera.x": (-1., 1.)}
    local = optimize_design(d, bounds, merit, strategy="poll")
    assert local["objective"] == 0.1
    best = optimize_design(d, bounds, merit, starts=4, max_evaluations=150)
    assert best["objective"] < 1e-7 and best["evaluations"] <= 150 and best["starts_run"] > 1
    for cap in (2, 5, 23):
        limited = optimize_design(d, bounds, merit, starts=4, max_rays=cap * d.ray_cost, max_evaluations=cap)
        assert limited["evaluations"] == cap and limited["rays_traced"] <= cap * d.ray_cost
        assert limited["objective"] <= 0.1
        assert limited["status"] in ("ray_limit", "evaluation_limit")


def test_stages_keep_full_scene_and_reserve_final_rays():
    data = yaml.safe_load((EXAMPLES / "fiber_confocal_draft.yaml").read_text())
    full, _ = optimize_dict(data, summarize=False)
    staged, solved = optimize_dict(data, summarize=False, ray_stages=(250, 750))
    assert staged["all_targets_met"] and staged["merit"]["end"] < 0.001
    assert staged["rays_traced"] < full["rays_traced"]
    assert solved["sources"] == data["sources"]
    cap = least_rays(data)
    limited, _ = optimize_dict(data, summarize=False, ray_stages=(250,), max_rays=cap)
    assert limited["rays_traced"] <= cap
    with pytest.raises(SceneError, match="ray_stages"):
        optimize_dict(data, summarize=False, ray_stages=(500, 200))


def test_bound_releases_coupled_coordinate():
    # At x=0 the gradient points out of bounds. Moving y first makes
    # x positive at the constrained minimum, so it must be released.
    from optomech._native import native

    h = np.array([[2., -1.], [-1., 2.]])
    g = np.array([0.1, -1.])
    step, prediction = native.bench_step(h.ravel().tolist(), g.tolist(), [0., -1.], [1., 1.], 0.)
    expected = np.linalg.solve(h, -g)
    np.testing.assert_allclose(step, expected)
    assert prediction == pytest.approx(-0.5 * g @ expected)


def test_failed_verification_never_claims_convergence(monkeypatch):
    d = design()

    def fail(params):
        raise SceneError("verification rejected")

    monkeypatch.setattr(d, "verify", fail, raising=False)
    result = optimize_design(d, {"camera.x": (-1., 1.)}, lambda e: e.params["camera.x"]**2)
    assert result["status"] == "verification_failed" and not result["converged"]
    assert not result["valid"] and not result["feasible"]


def test_two_variable_bound_redistributes_focus():
    # One ray hits (z,z). The camera centre is (x,10).
    # Minimize (z-x)^2+(z-10)^2 for x<=9. Thus x=9 and z=9.5.
    bench = {
        "sources": [{"type": "rays", "name": "fan", "position": [0, 0, 0], "axis": [0, 0, 1],
                     "wavelength_nm": 530, "launch": [{"direction": [1, 1, 1]}]}],
        "elements": [{"type": "detector", "name": "camera", "position": [8, 10, 11],
                      "axis": [0, 0, 1], "diameter": 30}],
        "optimize": {"variables": [{"of": "camera", "vary": "x", "min": 7, "max": 9},
                                   {"of": "camera", "vary": "z", "min": 5, "max": 15}],
                     "targets": [{"at": "camera", "measure": "centroid_mm", "target": [0, 0], "tolerance": 1}]}}
    result, solved = optimize_dict(bench, summarize=False, gain_stop=1e-9)
    assert result["all_targets_met"]
    assert solved["elements"][0]["position"] == pytest.approx([9., 10., 9.5], abs=2e-5)
    assert result["merit"]["end"] == pytest.approx(2**-0.5, abs=1e-6)
