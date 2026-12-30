"""Native propagation with a grouped scalar loss and separate limits."""

import json

import numpy as np
import pytest

from optomech import RayBundle, SceneError, optimize_design, prepare_scene, score_design


def _design(*, weights=1.0, diameter=20.0):
    # The two fans focus along the same transverse axis at z = 5 and z = 8.
    # Their different slopes give RMS radii 0.1 * abs(z - 5) and 0.2 * abs(z - 8).
    fan = RayBundle([[0.5, -1, 0], [-0.5, -1, 0], [-1.6, 1, 0], [1.6, 1, 0]],
                    [[-0.1, 0, 1], [0.1, 0, 1], [0.2, 0, 1], [-0.2, 0, 1]],
                    530, weights, field_ids=["near", "near", "far", "far"])
    return prepare_scene({"sources": [{"name": "fan", "bundle": fan}],
                          "elements": [{"name": "camera", "type": "detector", "position": [0, 0, 6],
                                        "axis": [0, 0, 1], "diameter": diameter}]}, history=False, wave=False)


WORST = {"at": "camera", "measure": "rms_radius_mm", "aggregation": "max", "weighting": "uniform"}


def test_native_poll_iteration_limit_checked_before_scoring():
    with pytest.raises(SceneError, match="max_iterations"):
        optimize_design(_design(), {"camera.z": (5., 9.)}, lambda _: pytest.fail("unexpected trace"),
                        max_iterations=int(np.iinfo(np.intc).max) + 1)


def test_worst_field_and_pooled_spot_choose_different_foci():
    design = _design()
    bounds = {"camera.z": (5.0, 9.0)}
    limits = [{"at": "camera", "measure": "rms_radius_mm", "max": 0.15, "weighting": "uniform"}]
    worst = optimize_design(design, bounds, WORST, constraints=limits)
    assert worst["params"]["camera.z"] == pytest.approx(7.0, abs=5e-5)
    assert worst["objective"] == pytest.approx(0.2, abs=1e-5)
    assert worst["converged"] and worst["valid"] and not worst["feasible"]
    assert worst["constraints"][0]["margin"] == pytest.approx(-0.05, abs=1e-5)
    assert worst["objective_limiting_field"]["source"] == "fan"
    json.dumps(worst, allow_nan=False)

    def pooled(evaluation):
        hits = evaluation.hits("camera")
        if not hits.valid.all():
            return None
        xy = hits.local[:, :2]
        return np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1)))

    assert optimize_design(design, bounds, pooled)["params"]["camera.z"] == pytest.approx(7.4, abs=5e-5)


def test_geometry_weighting_and_missing_chief_are_explicit():
    design = _design(weights=[1, 3, 1, 1], diameter=2.5)
    center = design.evaluate()
    weighted = center.hits("camera").grouped("power")[0]
    uniform = center.hits("camera").grouped("uniform")[0]
    assert uniform.rms_radius_mm == pytest.approx(0.1)
    assert weighted.rms_radius_mm == pytest.approx(0.1 * np.sqrt(3) / 2)
    assert uniform.chief == pytest.approx((-0.1, -1.0))

    clipped = design.evaluate({"camera.x": 0.6})
    coverage = {"at": "camera", "measure": "coverage", "min": 1.0}
    score = score_design(clipped, WORST, [coverage])
    assert not score["valid"] and not score["feasible"] and score["objective"] is None
    assert score["objective_limiting_field"] == {"source": "fan", "field": "far"}
    assert score["constraints"][0]["value"] == 0.5
    assert not score_design(clipped, WORST)["feasible"]

    relaxed = {**WORST, "min_coverage": 0.5}
    assert score_design(clipped, relaxed)["valid"]
    assert "chief" in score_design(clipped, {**relaxed, "require_chief": True})["reason"]


def test_signed_callback_keeps_bounds_and_reserves_verification(monkeypatch):
    design = _design()
    bounds = {"camera.z": (5.0, 8.0)}
    verify_calls = []

    def verify(params):
        verify_calls.append(params)
        return design.evaluate(params)

    monkeypatch.setattr(design, "verify", verify, raising=False)

    def signed(evaluation):
        z = evaluation.params["camera.z"]
        assert 5 <= z <= 8
        return -z if z <= 7 else np.nan

    result = optimize_design(design, bounds, signed)
    assert result["params"]["camera.z"] == pytest.approx(7, abs=5e-5)
    assert result["objective"] == pytest.approx(-7, abs=5e-5)
    assert verify_calls == [result["params"]]

    limited = optimize_design(design, bounds, signed, initial={"camera.z": 7.8},
                              constraints=[lambda e: 6.75 - e.params["camera.z"]])
    assert limited["initial_objective"] is None
    assert limited["converged"] and limited["valid"] and limited["feasible"]
    assert limited["objective"] == pytest.approx(-6.75, abs=5e-5)

    verify_calls.clear()
    capped = optimize_design(design, bounds, signed, max_rays=2 * design.ray_cost)
    assert capped["status"] == "ray_limit" and capped["evaluations"] == 2
    assert capped["rays_traced"] <= 2 * design.ray_cost and verify_calls == [capped["params"]]

    def invalid(_):
        raise ValueError("callback failed")

    with pytest.raises(ValueError, match="callback failed"):
        optimize_design(design, bounds, invalid)
