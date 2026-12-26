"""Prepared least-squares trials agree with rebuilding at every probe."""

from pathlib import Path

from optomech.optimize.solver import _Problem, optimize_dict
from optomech.scene import Nominal, scene_from_dict
from optomech.scene.yaml_input import load_yaml

EXAMPLES = Path(__file__).parents[2] / "examples"


def test_pose_solver_preserves_solution_and_verifies_rounded_scene(monkeypatch):
    data = load_yaml((EXAMPLES / "fiber_confocal_draft.yaml").read_text())
    problem = _Problem(data)
    trial = problem._scene([0.1, 0.03, -0.1])
    assert trial.nominal is not None and trial.optimize is None
    before = trial.elements[0].position
    another = problem._scene([0.2, 0.02, 0.1])
    assert trial.nominal is another.nominal and trial.elements[0].position == before
    assert another.elements[0].position != before
    actual, written = optimize_dict(data, summarize=False)
    monkeypatch.setattr(Nominal, "copy", lambda self, raw: scene_from_dict(raw))
    reference, rebuilt = optimize_dict(data, summarize=False)
    assert written == rebuilt
    assert actual["rays_traced"] == reference["rays_traced"]
    assert actual["status"] == reference["status"]
    assert actual["merit"] == reference["merit"]
    assert actual["targets"] == reference["targets"]


def test_chief_probe_does_not_change_later_trial_ray_count():
    problem = _Problem((EXAMPLES / "michelson.yaml").read_text())
    chief, = problem.run_many([[0]], chief_only=True)
    assert chief[0].sources[0].rays == 1
    trial = problem._scene([0])
    assert trial.sources[0].wave and trial.sources[0].rays == 200
