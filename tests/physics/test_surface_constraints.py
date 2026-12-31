"""Regression probes for physical gaps, stable pupil slots and solver events."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import yaml

from optomech.scene import SceneError, load_prescription, prescription_from_dict
from optomech.sequential.design import PreparedPrescription, prescription_data
from optomech.sequential.exchange import Face, System
from optomech.sequential.surface_pupil import pupil_samples


def variable(i, key, lo, hi):
    return dict(surface=i, vary=key, bounds=[lo, hi])


def pair(gap=1.0, **settings):
    return System("Air gap", 2.0, [550.0], [
        Face(thickness=math.inf),
        Face(stop=True, semi_diameter=5, material=1.5, thickness=3, radius=15),
        Face(semi_diameter=5, radius=20, thickness=gap),
        Face(semi_diameter=5, material=1.5, thickness=3),
        Face(semi_diameter=5, radius=-25, thickness=32),
        Face(),
    ], optimize=dict(variables=[variable(2, "thickness", 0.01, 2.0)], **settings))


SAG = 20 - math.sqrt(20**2 - 5**2)


def test_air_gap_overlap_outside_pupil():
    p = PreparedPrescription(pair(SAG - 0.585), rays=512)
    assert p.trace()["by_source"]["source_1"]["hits"] == 512
    with pytest.raises(SceneError, match="surfaces 2 and 3: air"):
        p.optimize()


@pytest.mark.parametrize("strategy", ["active-set", "projected", "trust-region"])
@pytest.mark.parametrize("margin", [0.0, 0.1])
def test_search_cannot_close_air_gap(strategy, margin):
    # The unconstrained focal target puts the back rim 0.585 mm into lens two.
    spec = pair(min_clearance_mm=margin,
                objectives=[dict(measure="effective_focal_length_mm", target=35.389899352697064)])
    solution, report = PreparedPrescription(spec, rays=31).optimize(strategy=strategy, history=True)
    edge = solution.surfaces[2].thickness - SAG
    assert edge > margin
    assert report["rejected"] > 0
    assert report["clearance"]["limiting"]["surfaces"] == [2, 3]
    assert report["clearance"]["limiting"]["lower_bound_mm"] == pytest.approx(edge)
    for event in report["history"]:
        assert event["values"][0] - SAG > margin
    restored = prescription_from_dict(prescription_data(solution))
    assert restored.surfaces[2].thickness - SAG > margin


def test_interval_check_catches_interior_crossing_with_quadratic_term():
    # Gap as a function of u = r² is (u - 10.1)² - 0.001. Both ends and
    # all 65 former samples are clear. Only an interior annulus intersects.
    spec = pair()
    spec.surfaces[2].radius = math.inf
    spec.surfaces[2].thickness = 10.1**2 - 0.001
    spec.surfaces[3].a2 = -20.2
    spec.surfaces[3].asphere = [1.0]
    spec.optimize["variables"] = [variable(4, "thickness", 20, 60)]
    with pytest.raises(SceneError, match="air interfaces intersect"):
        PreparedPrescription(spec).optimize()


@pytest.mark.parametrize("sign", [1, -1])
def test_reciprocal_at_curvature_bound(sign):
    c = sign * 0.030004
    initial = 1 / (1 / c)
    assert initial == math.nextafter(c, sign * math.inf)
    spec = pair()
    spec.surfaces[1].radius = 1 / c
    spec.optimize["variables"] = [variable(1, "curvature", *sorted([c, sign * 0.01]))]
    solved, report = PreparedPrescription(spec).optimize()
    assert report["variables"][0]["initial"] == c
    prescription_from_dict(prescription_data(solved))
    spec.surfaces[1].radius = 1 / (c + sign * 1e-12)
    with pytest.raises(SceneError, match="within bounds"):
        replace(spec)


def test_annular_sampling_and_independent_verification():
    spec = pair(pupil={"obscuration_ratio": 0.5}, verification_rays=191)
    xy = pupil_samples(spec.optimize, 63)
    np.testing.assert_allclose(np.sum(xy**2, axis=1), 0.25 + 0.75 * (np.arange(63) + 0.5) / 63)
    solution, report = PreparedPrescription(spec, rays=63).optimize()
    trace = PreparedPrescription(solution, rays=63).trace(detailed=True)["by_source"]["source_1"]
    assert trace["rms_radius_mm"] == pytest.approx(report["rms_mm"])
    assert report["verification"]["throughput"][0]["hits"] == 191
    assert report["verification"]["rms_mm"] > 0
    assert prescription_from_dict(prescription_data(solution)).optimize == spec.optimize
    with pytest.raises(SceneError, match="must exceed"):
        PreparedPrescription(spec, rays=200).optimize()


def test_custom_samples_and_strict_default():
    xy = [[0.5, 0], [-0.5, 0], [0, 0.75], [0, -0.75]]
    spec = pair(pupil={"samples": xy})
    prepared = PreparedPrescription(spec, rays=4)
    np.testing.assert_array_equal(prepared.trace(detailed=True)["by_source"]["source_1"]["rays"],
                                  prepared.surface_trace.sample(0, [0, 0], xy))
    _, report = prepared.optimize()
    assert report["pupil"]["samples"] == xy
    with pytest.raises(SceneError, match="one pair"):
        PreparedPrescription(spec, rays=3).optimize()
    with pytest.raises(SceneError, match="unit disk"):
        pair(pupil={"samples": [[0, 0], [2, 0]]})
    with pytest.raises(SceneError, match="obscuration_ratio"):
        pair(pupil={"obscuration_ratio": 1})


def test_vignetting_limits_and_survivor_merit():
    spec = pair()
    spec.surfaces[4].semi_diameter = 0.65
    spec.optimize["variables"] = [variable(4, "thickness", 20, 50)]
    with pytest.raises(SceneError, match="unvignetted"):
        PreparedPrescription(spec, rays=257).optimize()
    spec.optimize.update(min_ray_fraction=0.25, min_power_fraction=0.2, vignetting_penalty_mm=0.02)
    solution, report = PreparedPrescription(spec, rays=257).optimize()
    channel = report["throughput"][0]
    assert 0.25 <= channel["ray_fraction"] < 1
    assert channel["power_fraction"] >= 0.2
    trace = PreparedPrescription(solution, rays=257).trace()["by_source"]["source_1"]
    assert report["rms_mm"] == pytest.approx(trace["rms_radius_mm"])
    assert report["merit"] == pytest.approx(report["rms_mm"]**2 + 0.02**2 * channel["clipped"] / 257)
    for key in ("min_ray_fraction", "min_power_fraction"):
        with pytest.raises(SceneError, match=key):
            invalid = replace(spec, optimize={**spec.optimize, key: 0.99})
            PreparedPrescription(invalid, rays=257).optimize()


@pytest.mark.parametrize("name", ["pair", "optimize_doublet"])
@pytest.mark.parametrize("strategy", ["active-set", "projected", "trust-region"])
def test_progress_is_opt_in_and_does_not_change_solution(name, strategy):
    p = PreparedPrescription(load_prescription(f"examples/sequential/{name}.yaml"), rays=47)
    _, baseline = p.optimize(strategy=strategy)
    assert "history" not in baseline
    events = []
    _, report = p.optimize(strategy=strategy, callback=events.append, history=True)
    assert events == report.pop("history")
    assert report == baseline
    assert events[0]["event"] == "initial" and events[-1]["event"] == "stop"
    assert any(e["event"] == "accepted" for e in events)
    assert events[-1]["merit"] == report["merit"]
    assert events[-1]["values"] == pytest.approx([v["value"] for v in report["variables"]])
    json.dumps(events, allow_nan=False)


def test_cli_preserves_annular_pupil_and_verifies_solution(tmp_path, capsys):
    from optomech import cli

    source = tmp_path / "annular.yaml"
    target = tmp_path / "solved.yaml"
    spec = pair(pupil={"obscuration_ratio": 0.35}, verification_rays=101)
    source.write_text(yaml.safe_dump(prescription_data(spec)))
    assert cli.main(["sequential", str(source), "--rays", "51", "--optimize", str(target)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pupil"] == spec.optimize["pupil"]
    assert report["optimization"]["verification"]["rays"] == 101
    assert load_prescription(target).optimize == spec.optimize


def test_custom_opd_is_independent_of_launch_order():
    samples = [[0.4, 0.1], [0.2, -0.7], [-0.3, 0.1], [-0.1, -0.5]]
    merits = []
    for points in [samples, samples[::-1]]:
        spec = pair(pupil={"samples": points}, objectives=[dict(measure="opd_rms_mm", tolerance_mm=1)])
        merits.append(PreparedPrescription(spec, rays=4).optimize()[1]["merit"])
    assert merits[0] == pytest.approx(merits[1], rel=1e-9, abs=1e-18)


def test_gap_check_spans_an_air_stop_and_flags_unknown_clearance():
    spec = pair(SAG - 0.01)
    spec.surfaces[2].thickness -= 0.1
    spec.surfaces.insert(3, Face(thickness=0.1))
    with pytest.raises(SceneError, match="surfaces 2 and 4"):
        PreparedPrescription(spec).optimize()
    spec = pair(min_clearance_mm=0.1)
    spec.surfaces[2].semi_diameter = None
    with pytest.raises(SceneError, match="cannot be verified"):
        PreparedPrescription(spec).optimize()


def test_power_floor_is_per_field_and_wavelength():
    spec = pair(min_ray_fraction=0.1, min_power_fraction=0.8)
    spec.surfaces[4].semi_diameter = 1.0
    spec = replace(spec, fields_deg=[[0, 0], [0, 10]], field_weights=[1, 0.01],
                   wavelengths_nm=[500, 600], wavelength_weights=[1, 1])
    with pytest.raises(SceneError, match="min_power_fraction"):
        PreparedPrescription(spec, rays=257).optimize()
    # The low-weight field must not be silently combined with the on-axis field.
    spec.optimize["min_power_fraction"] = 0.05
    _, report = PreparedPrescription(spec, rays=257).optimize()
    assert len(report["throughput"]) == 4
    assert min(c["power_fraction"] for c in report["throughput"]) == report["min_power_fraction"]


@pytest.mark.parametrize("name", ["pair", "optimize_doublet"])
def test_callback_snapshots_and_exception_propagation(name):
    p = PreparedPrescription(load_prescription(f"examples/sequential/{name}.yaml"), rays=47)

    def change(event):
        event["values"].clear()

    _, report = p.optimize(callback=change, history=True)
    assert report["history"][-1]["values"]

    def interrupt(event):
        raise RuntimeError("cancelled by observer")

    with pytest.raises(RuntimeError, match="cancelled by observer"):
        p.optimize(callback=interrupt)
