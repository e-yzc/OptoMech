"""The in-memory optimizer (optimize.optimize_dict) and its pre-alignment stage."""

import copy
import json
import math
from pathlib import Path

import pytest
import yaml

from optomech import SceneError
from optomech.optimize.solver import optimize, optimize_dict

EXAMPLES = Path(__file__).parents[2] / "examples"


def fold(yaw_deg: float, detector_diameter: float = 2.0) -> dict:
    """A beam along +x turned by a mirror at x = 100 onto a small detector 100 mm away along +y."""
    return {
        "name": "fold",
        "sources": [{"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 0.5,
                     "wavelength_nm": 633, "rays": 1}],  # the chief ray: its centroid is exact
        "elements": [
            {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": yaw_deg, "diameter": 25.4},
            {"name": "det", "type": "detector", "position": [100, 100, 0], "axis": [0, 1, 0],
             "diameter": detector_diameter},
        ],
        "optimize": {"variables": [{"of": "M", "vary": "yaw_deg", "range": 10}],
                     "targets": [{"at": "det", "measure": "centroid_mm", "target": [0, 0], "tolerance": 1e-4}]},
    }


def test_the_dict_and_text_optimizers_agree():
    text = (EXAMPLES / "fiber_confocal_draft.yaml").read_text()
    data = yaml.safe_load(text)
    before = copy.deepcopy(data)
    a, solved_text = optimize(text, max_iterations=10)
    b, solved = optimize_dict(data, max_iterations=10)
    assert data == before  # the caller's data is not changed
    assert [v["change"] for v in a["variables"]] == [v["change"] for v in b["variables"]]
    assert yaml.safe_load(solved_text) == solved
    assert a["merit"] == b["merit"] and a["targets"] == b["targets"]
    json.dumps(b, allow_nan=False)


def test_prealign_finds_a_beam_that_misses_the_detector():
    # The mirror turned 2 deg from 135: the reflected beam is turned 4 deg and passes 100 tan(4 deg) = 7 mm from the
    # 2 mm detector. Without pre-alignment there is no light to measure.
    with pytest.raises(SceneError, match="no light"):
        optimize_dict(fold(137.0))
    result, solved = optimize_dict(fold(137.0), prealign=True)
    assert result["prealign"]["ran"] and result["prealign"]["captured"]
    assert result["prealign"]["chief_gap_mm"][0] == pytest.approx(100 * math.tan(math.radians(4)) * math.cos(math.radians(4)), rel=1e-3)
    assert result["all_targets_met"]
    # the law of reflection puts the beam on the detector centre at exactly 135 deg
    assert solved["elements"][0]["yaw_deg"] == pytest.approx(135.0, abs=1e-5)
    json.dumps(result, allow_nan=False)


def test_without_report_and_sensitivity_the_search_is_the_same():
    """summarize=False and sensitivity=False skip the report of the solved scene and the slopes
    traced at it: the same solution, merit and targets, one trace (a variable's slopes) fewer where the search ended
    on a step (here at its limit of one iteration); where it ended on slopes it has traced, it reports them."""
    data = fold(135.3, detector_diameter=10.0)
    full, solved = optimize_dict(data, max_iterations=1)
    bare, solved_bare = optimize_dict(data, max_iterations=1, summarize=False, sensitivity=False)
    assert solved_bare == solved and bare["merit"] == full["merit"] and bare["targets"] == full["targets"]
    assert bare["status"] == full["status"] and bare["iterations"] == full["iterations"]
    assert bare["sensitivity"] is None and bare["scene_diagnostics"] is None and bare["collisions"] is None
    assert full["sensitivity"]["variables"] and full["collisions"] is not None
    assert bare["traces"] == full["traces"] - 1 and bare["rays_traced"] == full["rays_traced"] - 1
    json.dumps(bare, allow_nan=False)
    ended, _ = optimize_dict(data, summarize=False, sensitivity=False)
    assert ended["status"] == "converged" and ended["sensitivity"]["variables"]


def test_prealign_does_nothing_when_the_light_arrives():
    result, _ = optimize_dict(fold(135.3, detector_diameter=10.0), prealign=True)
    assert result["prealign"] == {"ran": False} and result["all_targets_met"]


def gaussian_fold(yaw_deg: float) -> dict:
    data = fold(yaw_deg)
    data["sources"] = [{"name": "src", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0],
                        "waist_diameter": 0.5, "wavelength_nm": 633, "rays": 250}]
    # The sampled beam's centroid sits 2e-4 mm off its axis, so the chief-ray tolerance of fold() is too tight.
    data["optimize"]["targets"][0]["tolerance"] = 1e-3
    return data


@pytest.mark.parametrize("wave_target", [False, True])
def test_rays_traced_is_every_ray_launched(monkeypatch, wave_target):
    """rays_traced counts each trace's rays as launched: a wave source 5x when its field is traced, 1 ray per source
    in the pre-alignment's chief-ray traces, and the final check."""
    from optomech.optimize import problem, solver
    from optomech.wave import paraxial

    launched, pre = [], []
    real_many, real_trace = problem.trace_many, solver.trace

    def spy_many(scenes, wave=None, **kw):
        for sc in scenes:
            on = any(s.wave for s in sc.sources) if wave is None else wave
            launched.append(sum(s.rays * (5 if on and s.wave else 1) for s in sc.sources) + paraxial.rays(sc))
            if kw.get("block") is False:
                pre.append([(s.rays, s.wave) for s in sc.sources])
        return real_many(scenes, wave=wave, **kw)

    def spy_trace(sc, wave=None, **kw):
        on = any(s.wave for s in sc.sources) if wave is None else wave
        launched.append(sum(s.rays * (5 if on and s.wave else 1) for s in sc.sources) + paraxial.rays(sc))
        return real_trace(sc, wave=wave, **kw)

    monkeypatch.setattr(problem, "trace_many", spy_many)
    monkeypatch.setattr(solver, "trace", spy_trace)
    data = gaussian_fold(137.0)
    if wave_target:
        data["elements"][1]["mode_field_diameter"] = 0.5
        data["optimize"]["targets"].append({"at": "det", "measure": "coupling", "target": 1, "tolerance": 1})
    result, _ = optimize_dict(data, prealign=True, max_iterations=5)
    assert result["prealign"]["ran"]
    assert pre and all(p == [(1, False)] for p in pre)  # one plain chief ray per source, never the 250 or the field
    assert result["rays_traced"] == sum(launched)
    per_trace = 250 + (5 if wave_target else 0)  # a coupling is paraxial: the chief ray and its four neighbours
    assert result["rays_traced"] == len(pre) + (result["traces"] - len(pre) + 1) * per_trace


def test_prealign_on_a_wave_source_still_captures():
    result, _ = optimize_dict(gaussian_fold(137.0), prealign=True)
    assert result["prealign"]["ran"] and result["prealign"]["captured"] and result["all_targets_met"]


class _LeastSquares:
    """A one-variable least-squares problem in the shape optimize._solve reads, without a scene: run(x) is x."""

    rejected = 0  # No geometry, so no trial can collide.

    def __init__(self, residuals, slopes):
        self.residuals, self.slopes, self.evaluations = residuals, slopes, 0
        self.variables = [type("Variable", (), {"lo": -3.0, "hi": 3.0})()]
        self.lo, self.hi, self.targets, self.coupling_sources = [-3.0], [3.0], [], {}

    def run(self, x):
        return float(x[0])

    trial = run

    def affords(self, rays, owed=0):
        return True


def _solve_least_squares(monkeypatch, residuals, slopes, x0, gain_stop=None):
    """optimize._solve on r(x) with slopes dr/dx: the result, the merit at each step, the status and how many
    times the residuals were evaluated (each a trace in a scene)."""
    import numpy as np

    from optomech.optimize import solver as opt

    problem = _LeastSquares(residuals, slopes)

    def blocks(p, x):
        p.evaluations += 1
        return [np.asarray(p.residuals(x), dtype=np.float64)]

    monkeypatch.setattr(opt, "_residuals", blocks)
    monkeypatch.setattr(opt, "_jacobian", lambda p, x, run, b: np.asarray(p.slopes(x[0]), dtype=np.float64)[:, None])
    x, _, history, status, *_ = opt._solve(problem, 40, np.array([x0]), gain_stop=gain_stop)
    return float(x[0]), history, status, problem.evaluations


def test_the_search_stops_at_a_minimum_where_the_residuals_do_not_vanish(monkeypatch):
    """r = (x + 1, lam x^2 + x - 1) (Nocedal and Wright's example of Gauss-Newton at a non-zero minimum): the
    residuals stay at the minimum x = 0, merit sqrt(2), where Gauss-Newton converges only linearly, by a factor lam
    a step. The search stops on the merit gain its linear model predicts: at gain_stop 1e-7 (the stop as it was) in
    21 steps, where the stop on a gain below 1e-9 of the merit took 33, at the minimum to what the merit can tell (1e-6
    of it); at the default GAIN_STOP (1e-4) in 8, within 3e-4 of it; where the residuals vanish it still goes on to
    zero."""
    from optomech.optimize import solver as opt

    lam = 0.8
    r, dr = (lambda x: [x + 1, lam * x * x + x - 1]), (lambda x: [1.0, 2 * lam * x + 1])
    x, history, status, evaluations = _solve_least_squares(monkeypatch, r, dr, 2.0, gain_stop=1e-7)
    assert status == "converged" and history[-1] == pytest.approx(math.sqrt(2), rel=1e-6) and abs(x) < 3e-3
    _, slow, _, slow_evaluations = _solve_least_squares(monkeypatch, r, dr, 2.0, gain_stop=0.0)  # gain below 1e-9 alone
    assert len(history) <= len(slow) - 10 and evaluations <= slow_evaluations - 10, (len(history), len(slow))
    assert opt.GAIN_STOP == 1e-4
    _, early, status, early_evaluations = _solve_least_squares(monkeypatch, r, dr, 2.0)
    assert status == "converged" and early[-1] == pytest.approx(math.sqrt(2), rel=3e-4)
    assert len(early) <= len(history) - 10 and early_evaluations <= evaluations - 10, (len(early), len(history))

    # where the residuals vanish at the minimum the relative stop does not come early
    x, history, status, _ = _solve_least_squares(
        monkeypatch, lambda x: [x - 1, lam * (x - 1) ** 2], lambda x: [1.0, 2 * lam * (x - 1)], 2.0)
    assert status == "converged" and history[-1] < 1e-9 and abs(x - 1) < 1e-9


def test_the_relative_gain_stop_does_not_stop_short_of_meeting_a_target(monkeypatch):
    """A target far from met (residual 100, which nothing moves) makes the gain of meeting another (residual 1.2 + x)
    less than GAIN_STOP of the merit: the search goes on all the same, since its model's step meets that target."""
    import numpy as np

    from optomech.optimize import solver as opt

    def solve():
        problem = _LeastSquares(None, None)
        problem.targets = [type("Target", (), {"measure": "power", "target": [1.0]})() for _ in range(2)]
        problem.hits = lambda run, t: run
        monkeypatch.setattr(opt, "_residuals", lambda p, x: [np.array([100.0]), np.array([1.2 + x])])
        monkeypatch.setattr(opt, "_jacobian", lambda p, x, run, b: np.array([[0.0], [1.0]]))
        x, _, history, status, *_ = opt._solve(problem, 40, np.array([0.0]))
        return float(x[0]), history

    x, history = solve()
    assert abs(x + 1.2) < 2e-3 and len(history) > 1  # met (1.2 + x within 1), then stopped: what is left is < 1e-4
    monkeypatch.setattr(opt, "_meets_more", lambda *a: False)
    x, history = solve()
    assert x == 0.0 and len(history) == 1  # without it, it stops where it starts: 0.72 < 1e-4 * 100^2


def test_a_cold_coupling_is_first_steered_onto_the_modes_axis():
    """A beam off a mode by some 7 mode radii and 90 divergences couples nothing a search can climb from: the
    pre-alignment steers its chief ray onto the mode's centre and axis from the rays alone, and the search on the
    coupling then starts within reach of 1."""
    w0 = 0.5
    data = {
        "sources": [{"name": "src", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "waist_diameter": 2 * w0, "wavelength_nm": 633, "rays": 200}],
        "elements": [
            {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 136, "diameter": 25.4},
            {"name": "mode", "type": "detector", "position": [100, 100, 0], "axis": [0, 1, 0], "diameter": 25,
             "mode_field_diameter": 2 * w0},
        ],
        "optimize": {"variables": [{"of": "M", "vary": "yaw_deg", "range": 3},
                                   {"of": "mode", "vary": "x", "range": 10}],
                     "targets": [{"at": "mode", "measure": "coupling", "target": 1, "tolerance": 0.01}]},
    }
    result, solved = optimize_dict(data, max_iterations=10, prealign=True)
    assert result["prealign"]["ran"] and result["prealign"]["cold_couplings"] == ["mode"]
    assert result["targets"][0]["met"] and result["iterations"] <= 3, result
    assert abs(solved["elements"][0]["yaw_deg"] - 135) < 1e-3 and abs(solved["elements"][1]["position"][0] - 100) < 1e-2


@pytest.mark.parametrize("text, key", [
    ("elements:\n  - {name: a, position: &p [10, 0, 75]}\n  - {name: b, position: *p}\n", "x"),  # b is not varied
    ("elements:\n  - {name: a, position: [10, 0, &h 75]}\n  - {name: b, position: [20, 0, *h]}\n", "z"),
    ("elements:\n  - &e {name: a, position: [10, 0, 75]}\n  - *e\n", "x"),
])
def test_a_varied_number_shared_through_an_alias_is_refused_before_solving(text, key):
    """Writing the solved value would move the other entry too, whether or not that entry is varied."""
    from optomech.optimize.report import _replace_numbers

    with pytest.raises(SceneError, match="alias"):
        _replace_numbers("sources:\n  - {name: s, position: [0, 0, 75]}\n" + text, {("a", key): 12.5})


@pytest.fixture
def launch_sizes(monkeypatch):
    """Observe the actual arrays, independently of the optimizer's budget calculation."""
    from optomech.engine import ray_launch as engine

    launch, polarize = engine._launch, engine._polarize_launch
    counts = []

    def spy(*args, **kwargs):
        packet = launch(*args, **kwargs)
        counts.append(len(packet[0]))
        return packet

    def spy_copies(*args, **kwargs):
        packet = polarize(*args, **kwargs)
        counts[-1] = len(packet[0])
        return packet

    monkeypatch.setattr(engine, "_launch", spy)
    monkeypatch.setattr(engine, "_polarize_launch", spy_copies)
    return counts


@pytest.mark.parametrize(("measure", "per_trace"), [("power", 600), ("port_power", 3000), ("coupling", 615)])
def test_budget_reserves_and_charges_automatic_polarization(launch_sizes, measure, per_trace):
    from physics_bench import _michelson_data

    from optomech.optimize.solver import least_rays

    data = _michelson_data(back=False)
    if measure == "coupling":
        data["elements"][-1]["mode_field_diameter"] = 1
    data["optimize"] = dict(variables=[dict(of="M1", vary="x", range=1)],
                            targets=[dict(at="out", measure=measure, target=.5)])
    budget = least_rays(data)
    assert budget == 3 * per_trace
    with pytest.raises(SceneError, match="nothing was traced"):
        optimize_dict(data, max_rays=budget - 1)
    assert launch_sizes == []
    result, _ = optimize_dict(data, max_rays=budget)
    assert sum(launch_sizes) == result["rays_traced"] == budget


def test_budget_charges_actual_selective_retraces(launch_sizes):
    from physics_bench import CHIEF_ONLY, _michelson_data, gaussian

    from optomech.optimize.solver import least_rays

    data = _michelson_data(back=False)
    data["sources"] += [gaussian(.5, rays=200, name="single", position=[0, 200, 0]),
                        dict(CHIEF_ONLY, name="geometric", position=[0, 300, 0])]
    data["optimize"] = dict(variables=[dict(of="M1", vary="x", range=1)],
                            targets=[dict(at="out", measure="power", target=.5)])
    budget = least_rays(data)
    result, _ = optimize_dict(data, max_rays=budget)
    assert sum(launch_sizes) == result["rays_traced"] == 3 * (401 + 601) < budget


def test_budget_does_not_pay_for_an_extra_wavelength_trace(launch_sizes):
    from optomech.optimize.solver import least_rays

    data = fold(135.)
    data["elements"][0] = dict(name="M", part="BB1-E02", position=[100, 0, 0], yaw_deg=135.)
    data["sources"][0]["wavelength_nm"] = 1064
    budget = least_rays(data)
    result, _ = optimize_dict(data, max_rays=budget)
    assert sum(launch_sizes) == result["rays_traced"] == budget
    assert any("1064" in d for d in result["scene_diagnostics"])


@pytest.mark.parametrize("budget", [None, 4])
def test_coincident_monitor_probe_preserves_other_slopes_and_counts_launches(launch_sizes, budget):
    from physics_bench import monitor

    from optomech.optimize.solver import _STEP

    data = fold(135.1)
    data["elements"].append(monitor(100 - _STEP))
    data["optimize"]["variables"].append(dict(of="back", vary="x", range=1))
    result, _ = optimize_dict(data, max_rays=budget)
    assert sum(launch_sizes) == result["rays_traced"]
    assert any("coincident monitor" in d for d in result["diagnostics"])
    if budget is None:
        assert result["all_targets_met"] and result["sensitivity"] is not None
    else:
        assert result["rays_traced"] == budget and result["sensitivity"] is None


def test_budget_protects_chief_ray_prealignment(launch_sizes):
    from optomech.optimize.solver import least_rays

    data = fold(137.)
    data["sources"][0]["polarization"] = "unpolarized"
    budget = least_rays(data, prealign=True)
    with pytest.raises(SceneError, match="max_rays"):
        optimize_dict(data, prealign=True, max_rays=budget)
    assert sum(launch_sizes) <= budget
    launch_sizes.clear()
    result, _ = optimize_dict(data, prealign=True, max_rays=60)
    assert result["prealign"]["captured"]
    assert sum(launch_sizes) == result["rays_traced"] <= 60


def test_jacobian_chunks_traces_without_changing_the_solve(monkeypatch):
    from optomech.optimize import problem
    from optomech.scene import build

    scene = fold(-45.1)
    scene["elements"][0]["pitch_deg"] = 0
    scene["optimize"]["variables"].append({"of": "M", "vary": "pitch_deg", "range": 1})
    original = problem.trace_many
    sizes = []

    def count(scenes, **kwargs):
        sizes.append(len(scenes))
        return original(scenes, **kwargs)

    monkeypatch.setattr(problem, "trace_many", count)
    monkeypatch.setattr(problem.path_derivatives, "eligible", lambda problem: False)
    expected = optimize_dict(scene, max_iterations=2, summarize=False)
    assert max(sizes) == 2
    sizes.clear()
    monkeypatch.setattr(build, "TRACE_BYTES_MAX", 2 * build.RAY_BYTES)
    actual = optimize_dict(scene, max_iterations=2, summarize=False)
    assert max(sizes) == 1
    assert actual == expected


@pytest.mark.parametrize(("start", "lower", "upper", "expected"), [
    (10, 7, 10.6500008, 10.65),
    (11, 10.6799992, 13, 10.68),
    (10.650001, 7, 10.6500008, 10.65),  # old solution rounded past its limit
    (10.6500001, 10.6499998, 10.6500002, 10.65),  # only one writable position
])
def test_scalar_placement_rounds_inside_bounds_and_can_be_reused(start, lower, upper, expected):
    data = yaml.safe_load((EXAMPLES / "worst_field.yaml").read_text())
    data["elements"][0]["position"][2] = start
    data["optimize"]["variables"][0].update(min=lower, max=upper)
    for _ in range(2):
        previous = data["elements"][0]["position"][2]
        result, data = optimize_dict(data, summarize=False)
        assert result["valid"] and result["feasible"] and result["converged"]
        assert data["elements"][0]["position"][2] == expected
        assert result["variables"][0]["shift"] == pytest.approx(expected - previous)


def test_no_writable_position_inside_bounds():
    data = yaml.safe_load((EXAMPLES / "worst_field.yaml").read_text())
    data["elements"][0]["position"][2] = 10.6500005
    data["optimize"]["variables"][0].update(min=10.6500002, max=10.6500008)
    with pytest.raises(SceneError, match="six decimal places"):
        optimize_dict(data, summarize=False)
