"""Manufactured singlets, ordered spectra and image-gap compensation."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_scene, prepare_tolerance
from optomech.scene import prescription_from_dict
from optomech.sequential.design import PreparedPrescription

PAIR = Path("examples/tolerancing/prescription.yaml")
SINGLET = Path("examples/tolerancing/singlet.yaml")
PLATE = """
kind: sequential
name: Plate
entrance_pupil_mm: 1
wavelengths_nm: [550]
lenses:
  - {name: glass, r1: .inf, r2: .inf, thickness: 3, diameter: 10, material: 1.5, gap_after: 20}
tolerancing:
  rays_per_wavelength: 1
  errors:
    - {of: glass, vary: index, half_width_index: 0.01}
  requirements:
    - {at: image, measure: throughput, min: 0.8}
    - {at: image, measure: centroid_displacement_mm, max: 0.01}
"""
BENCH = """
name: Plate
sources:
  - {name: src, type: collimated, position: [-10, 0, 0], axis: [1, 0, 0], diameter: 1, wavelength_nm: 550, rays: 1}
elements:
  - {name: glass, type: lens, r1: .inf, r2: .inf, thickness: 3, diameter: 10, material: 1.5, position: [1.5, 0, 0], axis: [1, 0, 0]}
  - {name: image, type: detector, position: [23, 0, 0], diameter: 40, axis: [1, 0, 0]}
tolerancing:
""" + PLATE.split("rays_per_wavelength: 1\n")[1]
INDEX = "index, half_width_index: 0.01"


@pytest.mark.parametrize("text", [PLATE, BENCH])
def test_glass_index_changes_both_fresnel_interfaces(text):
    for trial in ToleranceStudy(text).sensitivity()["trials"]:
        n = 1.5 + trial["offsets"][0]
        expected = (1 - ((n-1)/(n+1))**2)**2
        assert trial["result"]["measurements"][0]["value"] == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("text", [PLATE, BENCH])
@pytest.mark.parametrize("axis", ["wedge_x_deg", "wedge_y_deg"])
def test_wedge_exact_snell_deflection(text, axis):
    study = ToleranceStudy(text.replace(INDEX, axis + ", half_width_deg: 0.1"))
    angle = math.radians(0.1)
    expected = 20*math.tan(math.asin(1.5*math.sin(angle))-angle)
    for trial in study.sensitivity()["trials"]:
        assert trial["result"]["measurements"][1]["value"] == pytest.approx(expected, abs=1e-12)
        assert not trial["result"]["passed"]


def test_sequential_spectra_and_gap_stack_match_rebuilt_prescriptions():
    data = yaml.safe_load(PAIR.read_text())
    plan = data.pop("tolerancing")
    study = prepare_tolerance(PAIR)
    sweep = study.sensitivity()
    assert sweep["rays_per_trial"] == 1200
    assert len(sweep["requirements"]) == 12
    assert sweep["invalid_geometry"] == 0
    for trial in sweep["trials"]:
        if trial["offsets"][3]:
            continue  # The glass index perturbation is tested independently.
        rebuilt = yaml.safe_load(PAIR.read_text())
        rebuilt.pop("tolerancing")
        for row, dx in zip(plan["errors"], trial["offsets"], strict=True):
            if dx:
                lens = next(l for l in rebuilt["lenses"] if l["name"] == row["of"])
                lens[row["vary"]] += dx
        d = PreparedPrescription(prescription_from_dict(rebuilt), rays=200)
        traced = d.trace_fields(plan["fields_deg"])["fields"]
        rows = [s for field in traced for s in field["by_source"].values()]
        expected = [s["rms_radius_mm"] for s in rows] + [3*s["power"] for s in rows]
        assert [m["value"] for m in trial["result"]["measurements"]] == pytest.approx(expected, abs=1e-11)


def test_mixed_bench_errors_match_fixed_midpoint_rebuild():
    data = yaml.safe_load(BENCH)
    lens = data["elements"][0]
    lens.update(r1=30, r2=-40)
    data["sources"][0]["rays"] = 97
    plan = data["tolerancing"]
    keys = ("r1", "r2", "thickness", "index", "y")
    plan["errors"] = [{"of": "glass", "vary": key, "sigma_index" if key == "index" else "sigma_mm": 0.01}
                      for key in keys]
    plan["requirements"].append({"at": "image", "measure": "rms_radius_mm", "max": 1})
    study = ToleranceStudy(yaml.safe_dump(data))
    data.pop("tolerancing")
    nominal = prepare_scene(data).evaluate().hits("image").grouped()[0].centroid
    for trial in study.monte_carlo(8, seed=94, details=True)["trials"]:
        a, b, thickness, dn, dy = trial["offsets"]
        lens.update(r1=30+a, r2=-40+b, thickness=3+thickness, material=1.5+dn, position=[1.5, dy, 0])
        spot = prepare_scene(data).evaluate().hits("image").grouped()[0]
        values = [m["value"] for m in trial["result"]["measurements"]]
        assert values == pytest.approx([spot.throughput, math.dist(spot.centroid, nominal), spot.rms_radius_mm], abs=1e-11)


@pytest.mark.parametrize("text", [PLATE, BENCH])
def test_invalid_dimensions_are_counted_and_replayed(text):
    study = ToleranceStudy(text.replace(INDEX, "thickness, half_width_mm: 5"))
    sweep = study.sensitivity()
    assert sweep["invalid_geometry"] == 1
    bad = sweep["trials"][0]["result"]
    assert bad["invalid_geometry"] and not bad["passed"]
    assert all(m["value"] is None and not m["met"] for m in bad["measurements"])
    report = study.monte_carlo(128, seed=3, details=True)
    assert report["invalid_geometry"] == sum(t["offsets"][0] <= -3 for t in report["trials"])
    assert report["passed"] + report["invalid_geometry"] == 128
    assert study.replay(report["first_failure"], seed=3)["result"]["invalid_geometry"]


def test_shared_image_refocus_checks_every_field_and_colour():
    sweep = prepare_tolerance(PAIR).sensitivity(compensate=True)
    for trial in sweep["trials"][-2:]:
        data = yaml.safe_load(PAIR.read_text())
        plan = data.pop("tolerancing")
        aligned = trial["alignment"]
        assert not trial["result"]["passed"] and aligned["result"]["passed"]
        motion = aligned["settings"][0]["actual"]
        assert motion * trial["offsets"][-1] < 0 and abs(motion) <= 0.3
        assert motion / 0.005 == pytest.approx(round(motion / 0.005))
        data["lenses"][-1]["gap_after"] += trial["offsets"][-1] + motion
        prepared = PreparedPrescription(prescription_from_dict(data), rays=200)
        fields = prepared.trace_fields(plan["fields_deg"])["fields"]
        expected = [s["rms_radius_mm"] for field in fields for s in field["by_source"].values()]
        assert [m["value"] for m in aligned["result"]["measurements"][:6]] == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("path", [PAIR, SINGLET])
def test_manufactured_trials_are_thread_and_replay_independent(monkeypatch, path):
    study = prepare_tolerance(path)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    a = study.monte_carlo(32, seed=73, compensate=True, details=True)
    assert 0 < a["passed"] < a["aligned"]["passed"]
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")
    assert study.monte_carlo(32, seed=73, compensate=True, details=True) == a
    assert study.replay(a["first_failure"], seed=73, compensate=True) == a["trials"][a["first_failure"]]


def test_dispersion_offset_is_shared_but_throughput_is_per_wavelength():
    data = yaml.safe_load(PLATE)
    data["wavelengths_nm"] = [486.1, 656.3]
    data["lenses"][0]["material"] = "N-BK7"
    data["tolerancing"]["requirements"][1]["wavelength_nm"] = 656.3
    report = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    assert [r["wavelength_nm"] for r in report["requirements"]] == [486.1, 656.3, 656.3]
    for i in range(2):
        # Invert normal-incidence two-interface transmission to recover n.
        power = report["nominal"]["measurements"][i]["value"]
        rho = math.sqrt(1-math.sqrt(power))
        n = (1+rho)/(1-rho)
        for trial in report["trials"]:
            shifted = n + trial["offsets"][0]
            assert trial["result"]["measurements"][i]["value"] == pytest.approx(
                (1-((shifted-1)/(shifted+1))**2)**2, abs=1e-12)


def test_invalid_gap_skips_recovery():
    text = PAIR.read_text().replace("half_width_mm: 0.25", "half_width_mm: 42")
    report = ToleranceStudy(text).sensitivity(compensate=True)
    trial = report["trials"][-2]
    assert trial["result"]["invalid_geometry"]
    assert trial["alignment"]["search_status"] == "invalid_geometry"
    assert trial["alignment"]["evaluations"] == 0


@pytest.mark.parametrize("text", [
    PLATE.replace(INDEX, "r1, half_width_mm: 1"),
    BENCH.replace(INDEX, "gap_after, sigma_mm: 0.1"),
    PLATE.replace("glass, vary", "absent, vary"),
    PLATE.replace("rays_per_wavelength: 1", "rays_per_wavelength: 1.5"),
    PLATE.replace("rays_per_wavelength: 1", "fields_deg: [[0, 90]]"),
    PLATE.replace("rays_per_wavelength: 1", "fields_deg: []"),
    PLATE.replace("min: 0.8", "min: 0.8, wavelength_nm: 700"),
    PLATE.replace(INDEX, "wedge_x_deg, sigma_deg: 0.01").replace("r2: .inf", "r2: -20"),
    PAIR.read_text().replace("of: rear, vary: adjust_gap_mm", "of: front, vary: adjust_gap_mm"),
    PAIR.read_text().replace("min: -0.3", "min: -50"),
])
def test_reject_unsupported_or_ambiguous_tolerances(text):
    with pytest.raises(ValueError):
        ToleranceStudy(text)


def test_two_component_wedge_matches_independent_bench_transport():
    reports = []
    for text in (PLATE, BENCH):
        data = yaml.safe_load(text)
        plan = data["tolerancing"]
        if "lenses" in data:
            plan["rays_per_wavelength"] = 67
            data["lenses"][0]["r1"] = 30
        else:
            data["sources"][0]["rays"] = 67
            data["elements"][0]["r1"] = 30
        plan["errors"].extend([
            dict(of="glass", vary="r1", half_width_mm=0.5),
            dict(of="glass", vary="wedge_x_deg", half_width_deg=0.3),
            dict(of="glass", vary="wedge_y_deg", sigma_deg=0.2),
        ])
        plan["requirements"].append(dict(at="image", measure="rms_radius_mm", max=1))
        reports.append(ToleranceStudy(yaml.safe_dump(data)).monte_carlo(16, seed=42, details=True))
    for a, b in zip(reports[0]["trials"], reports[1]["trials"], strict=True):
        assert a["offsets"] == b["offsets"]
        for ma, mb in zip(a["result"]["measurements"], b["result"]["measurements"], strict=True):
            assert ma["coverage"] == mb["coverage"] == 1
            assert ma["value"] == pytest.approx(mb["value"], abs=1e-12)


def test_random_glass_melt_and_refocus_match_independently_rebuilt_colours():
    from optomech.parts.materials import refractive_index

    study = prepare_tolerance(PAIR)
    for trial in study.monte_carlo(4, seed=73, details=True, compensate=True)["trials"]:
        dr, dt, dg, dn, dz = trial["offsets"]
        motion = trial["alignment"]["settings"][0]["actual"]
        actual = trial["alignment"]["result"]["measurements"]
        for i, nm in enumerate((486.1, 587.6, 656.3)):
            data = yaml.safe_load(PAIR.read_text())
            plan = data.pop("tolerancing")
            front, rear = data["lenses"]
            front["r1"] += dr
            front["gap_after"] += dg
            rear["thickness"] += dt
            rear["gap_after"] += dz + motion
            rear["material"] = float(refractive_index("N-BK7", nm/1000)) + dn
            data["wavelengths_nm"] = [nm]
            prepared = PreparedPrescription(prescription_from_dict(data), rays=200)
            for j, field in enumerate(plan["fields_deg"]):
                row = prepared.trace(field_deg=field)["by_source"]["source_1"]
                assert actual[3*j+i]["value"] == pytest.approx(row["rms_radius_mm"], abs=1e-11)
                assert actual[6+3*j+i]["value"] == pytest.approx(row["power"], abs=1e-11)


def test_study_grid_precedence():
    data = yaml.safe_load(PAIR.read_text())
    data["tolerancing"].pop("fields_deg")

    def evaluate():
        return ToleranceStudy(yaml.safe_dump(data)).sensitivity()

    axial = evaluate()
    data.update(fields_deg=[[0, 0], [4, 2]], field_weights=[1, 0])
    inherited = evaluate()
    data["tolerancing"]["fields_deg"] = [[0, 0], [4, 2]]
    explicit = evaluate()
    assert inherited["rays_per_trial"] == explicit["rays_per_trial"] == 1200
    assert not inherited["nominal"]["passed"] and inherited["passed"] == explicit["passed"] == 0
    assert inherited["requirements"] == explicit["requirements"]
    data["tolerancing"]["fields_deg"] = [[0, 0]]
    override = evaluate()
    assert override["rays_per_trial"] == axial["rays_per_trial"] == 600
    assert override["nominal"]["passed"] and override["passed"] == axial["passed"] == 8
