"""Named configuration groups share bounds, preserve failures, and count launches."""

import json
from math import radians, tan

import pytest

from optomech import design as design_module
from optomech.design import DesignCase, PreparedDesignGroup, prepare_scene
from optomech.optimize.design import GroupMeasure, optimize_design, score_design
from optomech.scene import SceneError

BOUNDS = {"sensor_distance": (9.0, 11.0)}
RMS = {"at": "camera", "measure": "rms_radius_mm"}
COVERAGE = {"at": "camera", "measure": "coverage", "min": 1.0}


def _folded(*, probe=False, obstacle=False):
    source = dict(name="fan", type="rays", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=530,
                  launch=[{"offset": [0, z, 0], "direction": [0, 0, 1]} for z in (-0.1, 0.1)])
    elements = [
        dict(name="fold", type="mirror", position=[10, 0, 0], yaw_deg=135, pitch_deg=0, diameter=5),
        dict(name="camera", type="detector", position=[10, 10, 0], axis=[0, 1, 0], diameter=0.5),
    ]
    if probe:
        elements.append(dict(name="probe", type="monitor", position=[10, 8, 0], axis=[0, 1, 0], diameter=0.5))
    obstacles = [dict(name="post", center=[40, 10, 0], size=[2, 2, 2])] if obstacle else []
    return prepare_scene({"sources": [source], "elements": elements, "obstacles": obstacles},
                         wave=False, history=False)


def _sensor(params):
    return {"camera.y": params["sensor_distance"]}


def test_right_tilt_fails_optical_bounds_under_a_tight_group_budget(monkeypatch):
    design = _folded()
    group = PreparedDesignGroup({
        "nominal": DesignCase(design, _sensor),
        "right tilt": DesignCase(design, lambda p: {**_sensor(p), "fold.yaw_deg": 137.0}),
    })
    # The mirror's +2 degree yaw moves its image by 10*tan(4 deg), beyond the 0.25 mm aperture radius.
    assert 10 * tan(radians(4)) > 0.25
    launched = []
    trace_many = design_module.trace_many

    def counted(*args, **kwargs):
        traces = trace_many(*args, **kwargs)
        launched.extend(t.rays_traced for t in traces)
        return traces

    monkeypatch.setattr(design_module, "trace_many", counted)
    with pytest.raises(SceneError, match="allow at least 8 rays"):
        optimize_design(group, BOUNDS, RMS, max_rays=7)
    assert launched == []
    result = optimize_design(group, BOUNDS, RMS, constraints=[COVERAGE], max_rays=8)
    assert result["geometry_valid"] and not result["valid"] and not result["feasible"]
    assert result["cases"]["nominal"]["objective"] == pytest.approx(0.1)
    assert result["objective_limiting_case"] == result["constraints"][0]["limiting_case"] == "right tilt"
    assert result["constraints"][0]["margin"] == -1.0
    assert result["status"] == "ray_limit" and result["evaluations"] == 2
    assert result["rays_traced"] == sum(launched) == 8
    assert launched == [2, 2, 2, 2]
    json.dumps(result, allow_nan=False)

    trial = group.evaluate({"sensor_distance": 10})
    loss = GroupMeasure(lambda g: (
        -sum(e.hits("camera").valid.sum() for e in (g["nominal"], g["right tilt"])), "nominal"
    ))
    pair_margin = GroupMeasure(lambda g: (g.rays_traced - 5, "right tilt"), name="pair margin")
    scored = score_design(trial, loss, [COVERAGE, pair_margin])
    assert scored["objective"] == -2 and scored["objective_limiting_case"] == "nominal"
    assert scored["constraints"][1]["name"] == "pair margin"
    assert scored["constraints"][1]["margin"] == -1 and scored["constraints"][1]["limiting_case"] == "right tilt"
    assert scored["valid"] and not scored["feasible"]

    def count_missed(evaluation):
        return (~evaluation.hits("camera").valid).sum()

    assert score_design(trial, count_missed)["objective"] == 2
    assert score_design(trial, count_missed, aggregation="mean")["objective"] == 1


def test_failed_trace_and_early_exit_charge_actual_launches_and_verify_all_cases():
    design = _folded(probe=True)
    group = PreparedDesignGroup({
        "nominal": DesignCase(design, _sensor),
        "overlap": DesignCase(design, lambda p: {"camera.y": 8.0}),
        "reserved": DesignCase(design, _sensor),
    }, early_exit=True)
    trial = group.evaluate({"sensor_distance": 10})
    assert trial["nominal"].result.rays_traced == 2
    assert "coincident hits" in trial.cases["overlap"].reason
    assert trial.cases["overlap"].rays_traced == 2
    assert trial.cases["reserved"].skipped and trial.cases["reserved"].rays_traced == 0
    assert trial.rays_traced == 4
    scored = optimize_design(group, BOUNDS, RMS, max_rays=2 * group.ray_cost)
    assert not scored["geometry_valid"]
    assert scored["limiting_case"] == "overlap"
    assert scored["rays_traced"] == 4 + 6  # the final verification also traces the third case
    assert scored["cases"]["reserved"]["rays_traced"] == 2


def test_collision_rejection_checks_each_configuration():
    design = _folded(obstacle=True)
    group = PreparedDesignGroup({
        "clear": DesignCase(design, _sensor),
        "collision": DesignCase(design, lambda p: {**_sensor(p), "post.x": 10.0}),
        "clear again": DesignCase(design, _sensor),
    }, avoid_collisions=True)
    result = optimize_design(group, BOUNDS, RMS, max_evaluations=2)
    assert result["cases"]["clear"]["geometry_valid"]
    assert result["cases"]["collision"]["collision"]
    assert result["cases"]["clear again"]["geometry_valid"]
    assert result["collision_rejections"] == 2
