"""Search diagnostics describe actual evaluations, including final retraces."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech import SceneError, optimize_design, prepare_scene
from optomech.optimize.progress import Progress, local_model
from optomech.optimize.solver import optimize, optimize_dict

WORST = Path("examples/worst_field.yaml")


def test_scalar_search_and_verification_are_distinct():
    text = WORST.read_text()
    result, written = optimize(text, collision_mode="skipped", search_report=True)
    compact, other = optimize(text, collision_mode="skipped")
    assert yaml.safe_load(written) == yaml.safe_load(other)
    assert result["rays_traced"] == compact["rays_traced"] == 198
    search = result["search"]
    samples = search["history"]
    assert search["accepted"] + search["rejected"] + 2 == result["evaluations"]
    assert samples[0]["value"] == result["initial_objective"]
    assert samples[-1]["kind"] == "verification" and samples[-1]["value"] == result["objective"]
    assert [p["rays"] for p in samples] == list(range(6, 199, 6))
    assert search["verification"] == "passed" and search["model"] is None
    data = yaml.safe_load(text)
    data["optimize"]["variables"][0]["max"] = 10.25
    limited, _ = optimize_dict(data, summarize=False)
    assert limited["variables"][0]["active_bound"] == "upper"
    assert limited["search"]["verification"] == "limits_missed"
    assert limited["search"]["search_converged"] and not limited["feasible"]


def test_signed_loss_and_invalid_final_trace(monkeypatch):
    d = prepare_scene(WORST, history=False)

    def fail(params):
        raise SceneError("missed the detector")

    monkeypatch.setattr(d, "verify", fail, raising=False)
    result = optimize_design(d, {"camera.x": (-1., 1.)}, lambda e: -e.params["camera.x"])
    report = result["search"]
    assert report["active_bounds"] == {"camera.x": "upper"}
    assert report["search_converged"] and not result["converged"]
    assert report["verification"] == "invalid" and report["history"][-1]["value"] is None
    assert min(p["value"] for p in report["history"][:-1]) == -1
    json.dumps(result, allow_nan=False)


def test_stationarity_includes_only_feasible_descent_directions():
    # At the lower x bound, increasing x can only raise the loss.
    # The y gradient points inward from the upper bound and remains.
    jac = np.diag([4., 2.])
    model = local_model(jac, [np.array([10., 3.])], np.array([0., 1.]), [0., 0.], [1., 1.])
    assert model == {"rank": 2, "columns": 2, "condition": 2., "projected_gradient_inf": 6.}
    singular = local_model(jac[:1], [np.array([10.])], np.zeros(2), [0., 0.], [1., 1.])
    assert singular["rank"] == 1 and singular["condition"] is None
    assert singular["projected_gradient_inf"] == 0.


@pytest.mark.parametrize("stages", [(), (250, 750)])
def test_alignment_history_includes_verification_at_full_cost(stages):
    data = yaml.safe_load(Path("examples/fiber_confocal_draft.yaml").read_text())
    result, _ = optimize_dict(data, summarize=False, ray_stages=stages)
    search = result["search"]
    points = search["history"]
    assert [s["rays_per_source"] for s in search["stages"]] == list(stages)
    assert [p["rays"] for p in points] == sorted(p["rays"] for p in points)
    assert points[-1]["rays"] == result["rays_traced"]
    assert search["model"]["columns"] == 3 and search["verification"] == "passed"
    assert [round(p["value"], 6) for p in points if p["kind"] in ("start", "accepted")] == result["merit"]["history"]
    assert round(points[-1]["value"], 6) == result["merit"]["end"]
    assert search["accepted"] == result["iterations"]
    json.dumps(result, allow_nan=False)


def test_long_search_preserves_counts_and_endpoints():
    log = Progress()
    log.record(1., 1, "start")
    for i in range(1, 5000):
        log.record(float("inf") if i % 2 else 1. / i, i + 1, "rejected" if i % 2 else "accepted")
    report = log.report("hybrid", 1. / 4998, 5001, True, valid=True, converged=True)
    assert report["sampled"] and len(report["history"]) <= 512
    assert report["accepted"] == 2499 and report["rejected"] == 2500
    assert report["history"][0]["kind"] == "start" and report["history"][-1]["rays"] == 5001
    json.dumps(report, allow_nan=False)


def test_unhelpful_warm_start_still_counts_as_a_trial():
    data = yaml.safe_load("""
sources:
  - {name: src, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 4, wavelength_nm: 633, rays: 100}
elements:
  - {name: det, type: detector, diameter: 5, position: [100, 0, 0], axis: [1, 0, 0]}
optimize:
  variables: [{of: det, vary: x, range: 10}]
  targets: [{at: det, measure: rms_radius_mm}]
""")
    result, _ = optimize_dict(data, summarize=False, ray_stages=(10,))
    search = result["search"]
    first, second = search["history"][:2]
    assert first["kind"] == "start" and second["kind"] == "rejected"
    assert first["rays"] == search["stages"][0]["rays"] + 100
    assert second["rays"] == first["rays"] + 100
    assert search["accepted"] == 0 and search["rejected"] == 1
