"""Optical checks across prepared scenes, named hits, the scene solver and Python callbacks."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech import RayBundle, SceneError, optimize_design, prepare_scene, scene_from_dict, trace
from optomech.optimize.solver import optimize, optimize_dict

EXAMPLE = Path("examples/worst_field.yaml")


def test_two_fan_minimax_focus():
    # Equal spot radii occur at 0.1*(z-8) = 0.2*(12-z). Each fan includes its chief.
    text = EXAMPLE.read_text()
    data = yaml.safe_load(text)
    report, solved = optimize_dict(data)
    z = solved["elements"][0]["position"][2]
    assert z == pytest.approx(32 / 3, abs=2e-4)
    assert report["feasible"] and report["converged"]
    assert report["objective"] == pytest.approx(np.sqrt(2/3)*4/15, abs=2e-5)
    assert data["elements"][0]["position"][2] == 10
    other, written = optimize(text)
    assert other["objective"] == report["objective"]
    assert yaml.safe_load(written) == solved and written.startswith("# Two converging fans")
    json.dumps(other, allow_nan=False)
    data["optimize"]["constraints"][0]["max"] = 0.2
    result, _ = optimize_dict(data, summarize=False)
    assert not result["feasible"]


def test_prepared_trials_are_independent():
    data = yaml.safe_load(EXAMPLE.read_text())
    del data["optimize"]
    design = prepare_scene(data)
    data["elements"][0]["position"][2] = 999
    a, b, again = design.evaluate_many([{}, {"camera.z": 12}, {}])
    assert design.evaluate_many([]) == []
    assert np.allclose(a.hits("camera").world[:, 2], 10)
    assert np.allclose(b.hits("camera").world[:, 2], 12)
    assert np.array_equal(a.result.seg_end, again.result.seg_end)
    with pytest.raises(SceneError):
        design.evaluate({"camera.z": float("nan")})
    with pytest.raises(SceneError):
        design.evaluate({"unknown.z": 10})
    assert np.array_equal(a.result.seg_end, design.evaluate().result.seg_end)
    data["elements"][0]["position"][2] = 12
    assert np.array_equal(b.result.seg_end, trace(scene_from_dict(data)).seg_end)


def test_bundle_callback_and_moving_obstacle():
    bundle = RayBundle([[0, 0, 0], [1, 0, 0]], [[0, 0, 1], [-0.1, 0, 1]], 530)
    data = dict(sources=[dict(name="beam", bundle=bundle)],
                elements=[dict(type="detector", name="camera", position=[0, 0, 10], axis=[0, 0, 1], diameter=8)],
                obstacles=[dict(name="flag", center=[4, 0, 5], size=[0.2, 1, 1])])
    design = prepare_scene(data)
    blocked, clear = design.evaluate_many([{"flag.x": 0}, {}])
    assert blocked.hits("camera").valid.tolist() == [False, True]
    assert clear.check_path(["camera"]).coverage == 1
    compact = prepare_scene(data, history=False)
    assert not compact.evaluate().result.seg_ray.size

    def loss(trial):
        hits = trial.hits("camera")
        assert hits.valid.all()
        return abs(hits.local[1, 0]) - 1

    result = optimize_design(compact, {"camera.z": (7, 12)}, loss)
    assert result["params"]["camera.z"] == pytest.approx(10, abs=2e-4)
    assert result["objective"] == pytest.approx(-1, abs=2e-5)


def test_aimed_multiwavelength_batch_with_incomplete_pupil():
    from optomech import PupilAim

    rays = RayBundle([[0, 0, 0]] * 3, [[1, 0, 0]] * 3, [530, 600, 530],
                     ray_ids=["chief", "rim", "inner"])
    aim = PupilAim("stop", [[0, 0], [1.2, 0], [-0.5, 0]], ("fold",))
    data = dict(sources=[dict(name="fan", bundle=rays, aim=aim)], elements=[
        dict(name="fold", type="mirror", position=[10, 0, 0], yaw_deg=135, pitch_deg=0,
             footprint=[12, 12], aperture={"rectangle": [10, 10]}, thickness=1),
        dict(name="stop", type="monitor", position=[10, 10, 0], axis=[0, 1, 0], diameter=2),
        dict(name="camera", type="detector", position=[10, 12, 0], axis=[0, 1, 0], diameter=10),
    ])
    trials = prepare_scene(data).evaluate_many([{"fold.yaw_deg": a} for a in (135, 134, 136, 135)])
    for trial in trials:
        audit = trial.audit_aim("fan")
        assert audit.valid.tolist() == [True, False, True]
        assert trial.hits("camera").ray_ids.tolist() == ["chief", "rim", "inner"]
        assert trial.hits("camera").valid.all()
        assert trial.check_path(["fold", "stop", "camera"]).coverage == pytest.approx(2/3)


def test_scene_design_reserves_verification_and_rejects_executable_input():
    from optomech.optimize.solver import least_rays

    data = yaml.safe_load(EXAMPLE.read_text())
    assert least_rays(data) == 12
    result, solved = optimize_dict(data, max_rays=12, summarize=False)
    assert result["status"] == "ray_limit" and result["rays_traced"] == 12
    assert solved == data
    data["optimize"]["objective"] = "lambda trace: 0"
    with pytest.raises(SceneError, match="mapping"):
        scene_from_dict(data)


def test_grid_labels_and_chiefs_survive_partition_by_wavelength():
    bundle = RayBundle.from_grid([[[0, 0, 0]], [[1, 0, 0]]], np.tile([0, 0, 1], (2, 2, 1)),
                                 [530, 550], field_ids=["left", "right"], pupil_ids=["rim", "center"],
                                 chief=[False, True])
    data = dict(sources=[dict(name="beam", bundle=bundle)],
                elements=[dict(type="detector", name="camera", position=[0, 0, 10], axis=[0, 0, 1], diameter=8)])
    h = prepare_scene(data).evaluate().hits("camera")
    assert h.field_ids.tolist() == ["left", "left", "right", "right"]
    assert h.pupil_ids.tolist() == ["rim", "center"] * 2
    assert [s.chief for s in h.grouped()] == [(0, 0), (1, 0)]
    with pytest.raises(SceneError, match="broadcast"):
        RayBundle.from_grid([[[0, 0, 0]]], np.tile([0, 0, 1], (1, 2, 1)), [530, 550, 570])
