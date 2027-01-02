"""A draft proposes starting values. The full pupil decides whether to use them."""

import json

import pytest

from optomech.cli import main
from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.model import Lens, Optimization, Prescription
from optomech.sequential.warm_start import warm_start

DOUBLET = "examples/sequential/optimize_doublet.yaml"


def test_triplet_near_minimum_uses_reducible_gain():
    # The irreducible blur masks the difference between the two damping choices.
    lenses = (
        Lens("front", 22.01359, -435.76044, 3.25896, 13., "N-SK16", 6.00755),
        Lens("middle", -22.21328, 20.29192, .99997, 13., "F2", 4.75041),
        Lens("rear", 79.6836, -18.39533, 2.95208, 13., "N-SK16", 41.),
    )
    plan = Optimization((("front", "r1", 21., 23.), ("middle", "r1", -23., -21.),
                         ("rear", "gap_after", 37., 48.)), 80)
    spec = Prescription("Triplet", lenses, (486.1, 587.6, 656.3), 10., plan)
    p = PreparedPrescription(spec, rays=32768)
    _, cold = p.optimize()
    events = []
    _, result = p.optimize(draft_rays=512, callback=events.append, history=True)
    draft = result["draft"]
    assert draft["used"] and draft["candidate_merit"] < draft["original_merit"]
    assert result["initial_merit"] == pytest.approx(draft["candidate_merit"], rel=1e-10)
    assert result["converged"] and result["iterations"] < cold["iterations"]
    assert result["merit"] == pytest.approx(cold["merit"], rel=1e-9, abs=0)
    assert events == result["history"] and sum(e["event"] == "initial" for e in events) == 1
    assert events[1]["damping"] == pytest.approx(1e-10)
    assert p.spec == spec


def test_draft_clips_at_full_resolution():
    spec = load_prescription(DOUBLET)
    spec.surfaces[2].semi_diameter = 2.15
    p = PreparedPrescription(spec, rays=32768)
    start, info = warm_start(p, 512, 65536, None, "active-set")
    assert start is p and not info["used"]
    assert info["converged"] and info["reason"] == "invalid_draft"


def test_draft_keeps_final_verification_and_annulus():
    spec = load_prescription(DOUBLET)
    spec.optimize.update(verification_rays=4096, pupil={"obscuration_ratio": .3})
    p = PreparedPrescription(spec, rays=512)
    solved, result = p.optimize(draft_rays=64)
    assert result["draft"]["used"]
    assert result["verification"]["requested"]["rays"] == 4096
    assert solved.optimize == spec.optimize and spec.optimize["verification_rays"] == 4096
    assert spec.surfaces[2].radius == 50.


def test_budget_limited_seed_does_not_claim_convergence():
    spec = load_prescription(DOUBLET)
    spec.optimize["max_iterations"] = 1
    p = PreparedPrescription(spec, rays=512)
    _, cold = p.optimize()
    _, result = p.optimize(draft_rays=64)
    assert result["draft"]["used"] and not result["draft"]["converged"]
    assert result["draft"]["stop"] == "iteration_limit"
    assert result["initial_merit"] == pytest.approx(cold["merit"], rel=.05)
    assert result["merit"] < cold["merit"]
    assert result["iterations"] == 1 and not result["converged"]


def test_no_improvement_keeps_original():
    spec = load_prescription(DOUBLET)
    spec.optimize["objectives"] = [{"measure": "polychromatic_rms_mm", "tolerance_mm": 10.}]
    p = PreparedPrescription(spec, rays=512)
    _, cold = p.optimize()
    _, result = p.optimize(draft_rays=64)
    assert result["draft"]["reason"] == "no_improvement"
    assert result["merit"] == cold["merit"]
    assert result["variables"] == cold["variables"]


@pytest.mark.parametrize("count", [True, 1, 2.5, 64, 65])
def test_invalid_draft_count(count):
    with pytest.raises(SceneError, match="draft_rays"):
        PreparedPrescription(load_prescription(DOUBLET), rays=64).optimize(draft_rays=count)


def test_fixed_samples_cannot_be_redrawn():
    spec = load_prescription(DOUBLET)
    spec.optimize["pupil"] = {"samples": [[0., 0.], [.1, .2], [.4, .2]]}
    with pytest.raises(SceneError, match="generated pupil"):
        PreparedPrescription(spec, rays=3).optimize(draft_rays=2)


def test_cli_draft(tmp_path, capsys):
    output = tmp_path / "solved.yaml"
    assert main(["sequential", DOUBLET, "--rays", "512", "--draft-rays", "64", "--optimize", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["optimization"]["draft"]["used"]
    assert output.exists()
