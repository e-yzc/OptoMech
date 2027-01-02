"""Uniform temperature, mechanical datums and paired manufacturing populations."""

import json
import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.cli import main
from optomech.tolerancing import thermal, tolerance_report

PAIR = Path("examples/thermal/pair.yaml")
FOLD = Path("examples/thermal/housing.yaml")


def test_fold_at_77_k(capsys):
    assert main(["thermal", str(FOLD)]) == 0
    room, cold = json.loads(capsys.readouterr().out)["thermal_cases"]
    assert room["measurements"][0]["value"] == 0
    # Independent NIST polynomial evaluations at 77 and 293.15 K, including
    # the Invar plateau below 80 K. A 45 degree fold maps dx to dx.
    al, inv, steel = [m["scale"] for m in cold["models"]]
    assert [al, inv, steel] == pytest.approx([0.996109655149, 0.999599822978, 0.997198050067], abs=1e-12)
    assert cold["measurements"][0]["value"] == pytest.approx(50 * (inv - al), abs=1e-10)
    assert not cold["measurements"][0]["met"]


def test_joint_population_and_replay(monkeypatch):
    study = prepare_tolerance(FOLD)
    report = study.monte_carlo(600, seed=71, details=True)
    passes = [[v["met"] for v in t["result"]["measurements"]] for t in report["trials"]]
    # Reflection doubles the tilt. At 77 K the lever arm contracts with
    # the steel spacer and the two arms translate by different amounts.
    for t in report["trials"]:
        slope = math.tan(2 * math.radians(t["offsets"][0]))
        expected = [abs(100 * slope), abs(-.174508391437 - 99.7198050067 * slope)]
        assert [v["value"] for v in t["result"]["measurements"]] == pytest.approx(expected, abs=1e-10)
        assert t["result"]["passed"] == (max(expected) <= .1)
    assert report["passed"] == sum(map(all, passes))
    for k, case in enumerate(report["thermal_cases"]):
        assert case["passed"] == sum(row[k] for row in passes)
        assert case["passed"] > report["passed"]
    assert study.replay(514, seed=71) == report["trials"][514]
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    assert study.monte_carlo(600, seed=71, details=True) == report
    assert "NIST integrated strain" in tolerance_report(report, "csv")
    assert "nitrogen" in tolerance_report(study.sensitivity())


def test_reference_alignment_and_shared():
    ref = prepare_tolerance("examples/tolerancing/prescription.yaml").monte_carlo(
        32, seed=73, details=True, compensate=True)
    report = prepare_tolerance(PAIR).monte_carlo(32, seed=73, details=True, compensate=True)
    for r, t in zip(ref["trials"], report["trials"], strict=True):
        assert t["offsets"] == r["offsets"]
        assert t["alignment"]["settings"] == r["alignment"]["settings"]
        assert t["alignment"]["result"]["measurements"][12:24] == r["alignment"]["result"]["measurements"]
    shared = ToleranceStudy(PAIR.read_text().replace("reference_only", "shared"))
    result = shared.monte_carlo(32, seed=73, details=True, compensate=True)
    assert result["aligned"]["passed"] == sum(t["alignment"]["result"]["passed"] for t in result["trials"])
    assert shared.replay(13, seed=73, compensate=True) == result["trials"][13]


def test_schott_relative_index(tmp_path):
    data = yaml.safe_load(PAIR.read_text())
    data.pop("tolerancing")
    data["wavelengths_nm"] = [546.1, 1060]
    cfg = data["thermal"]
    cfg["cases"] = [{"name": "room", "temperature_k": 293.15}, {"name": "hot", "temperature_k": 313.15}]
    cfg["gaps"] = {name: {"material": "fixed"} for name in ("front", "rear")}
    path = tmp_path / "pair.yaml"
    path.write_text(yaml.safe_dump(data))
    room, hot = thermal(path)["thermal_cases"]
    a, b = [c["models"][0] for c in (room, hot)]
    assert b["scale"] == pytest.approx(1 + 20 * 7.1e-6)
    for j, slope in enumerate((3.0, 2.4)):  # SCHOTT N-BK7 data sheet, +20 to +40 C
        assert (b["indices"][j]["n"] - a["indices"][j]["n"]) * 1e6 / 20 == pytest.approx(slope, abs=.08)
    assert "max" not in room["measurements"][1]


@pytest.mark.parametrize("datum", ["front_vertex", "rear_vertex"])
def test_as_built_pitch_against_resolved_prescription(datum):
    data = yaml.safe_load(PAIR.read_text())
    data["thermal"] = {
        "reference_k": 290, "cases": [{"name": "hot", "temperature_k": 300}],
        "optics": {"front": "sample", "rear": "fixed"},
        "materials": {"sample": {"source": "test", "range_k": [270, 310],
                                 "cte_ppm_per_k": 100, "dn_dt_per_k": .00001}},
        "gaps": {"front": {"material": "fixed", "datum": datum}, "rear": {"material": "fixed"}},
    }
    lens = data["lenses"][0]
    lens.update(material=1.5, asphere1=[1e-6])
    data["tolerancing"]["errors"] = [{"of": "front", "vary": "thickness", "half_width_mm": .1}]
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    data.pop("thermal")
    for i, t in enumerate((2.9, 3.1)):
        lens.update(material=1.5001, r1=46 * 1.001, diameter=12 * 1.001, thickness=t * 1.001,
                    gap_after=8 - (.001 * t if datum == "front_vertex" else 0), asphere1=[1e-6 / 1.001**3])
        expected = ToleranceStudy(yaml.safe_dump(data)).sensitivity()["nominal"]
        for v, w in zip(result["trials"][i]["result"]["measurements"], expected["measurements"], strict=True):
            assert v["value"] == pytest.approx(w["value"], abs=1e-11)


@pytest.mark.parametrize(("old", "new", "message"), [
    ("253.15", "77", "N-BK7 outside"),
    ("temperature_k: 300", "temperature_k: 301", "aluminum_6061_t6 outside"),
    ("invar_36", "unknown", "no expansion model"),
    ("name: cold", "name: warm", "duplicate case"),
])
def test_invalid_model(old, new, message):
    with pytest.raises(ValueError, match=message):
        ToleranceStudy(PAIR.read_text().replace(old, new))


@pytest.mark.parametrize("name", ["singlet", "doublet"])
def test_bench_and_surface_reference(name):
    base = Path(f"examples/tolerancing/{name}.yaml").read_text()
    spec = base + """
thermal:
  reference_k: 293.15
  cases: [{name: room, temperature_k: 293.15}, {name: cold, temperature_k: 260}]
"""
    if name == "doublet":
        spec += "  optics: {S3: fixed}\n"
    else:
        spec += "  supports: [{of: camera, material: invar_36, vector_mm: [100, 0, 0]}]\n"
    original = ToleranceStudy(base).sensitivity()["nominal"]["measurements"]
    changed = ToleranceStudy(spec).sensitivity()["nominal"]["measurements"]
    assert changed[:len(original)] == original
    assert changed[len(original):] != original



@pytest.mark.parametrize(("name", "scale77", "scale4"), [
    ("titanium_grade_5", .9983755502689332, .9982626874376546),
    ("inconel_718", .9977625271150445, .9976105686974982),
    ("beryllium_copper", .9970374814718814, .9968311395907381),
    ("stainless_316", .9971980500672760, .9969965553653999),
    ("aluminum_5083", .9961096551489849, .9958424732576449),
])
def test_nist_support_curves(name, scale77, scale4):
    spec = FOLD.read_text().replace("aluminum_6061_t6", name)
    for temperature, scale in [(77, scale77), (4, scale4)]:
        result = ToleranceStudy(spec.replace("temperature_k: 77", f"temperature_k: {temperature}")).sensitivity()
        room, cold = result["thermal_cases"]
        assert room["models"][0]["scale"] == 1
        m = cold["models"][0]
        assert m["scale"] == pytest.approx(scale, abs=1e-13)
        assert m["translation_mm"][0] == pytest.approx(50 * (scale - 1), abs=1e-10)
        assert m["expansion"] == "NIST integrated strain"
        assert "cte_ppm_per_k" not in m


def test_grade_2_table_interpolation_and_provenance():
    spec = FOLD.read_text().replace("aluminum_6061_t6", "titanium_grade_2")
    report = ToleranceStudy(spec).monte_carlo(10)
    model = report["thermal_cases"][1]["models"][0]
    # Linear interpolation from 70 to 80 K and 293 to 300 K in NBS Table 2.1.
    expected = (1 - 1e-5 * (145 - .7 * 3)) / (1 + 1e-5 * 5.9 * .15 / 7)
    assert model["scale"] == pytest.approx(expected, abs=1e-13)
    assert model["proxy"] and "NBS Monograph 29" in model["source"]
    assert "cte_ppm_per_k" not in model
    for fmt in ("html", "csv"):
        assert "Pure titanium proxy" in tolerance_report(report, fmt)
    override = spec + """
  materials:
    titanium_grade_2: {source: synthetic, range_k: [77, 300], cte_ppm_per_k: 8}
"""
    custom = ToleranceStudy(override).sensitivity()["thermal_cases"][1]["models"][0]
    assert "proxy" not in custom and custom["source"] == "synthetic"
    assert custom["scale"] == pytest.approx(1 + 8e-6 * (77 - 293.15))


@pytest.mark.parametrize("grade", [2, 5])
def test_titanium_spacer_limits_and_reference_reversal(grade):
    scene = yaml.safe_load(PAIR.read_text())
    cfg = scene["thermal"]
    cfg["gaps"]["front"]["material"] = f"titanium_grade_{grade}"
    cfg["optics"] = {"front": "fixed", "rear": "fixed"}
    cfg["cases"] = [{"name": "target", "temperature_k": 77}]

    def scale(start, end):
        cfg["reference_k"] = start
        cfg["cases"][0]["temperature_k"] = end
        case = ToleranceStudy(yaml.safe_dump(scene)).sensitivity()["thermal_cases"][0]
        return case["models"][1]["scale"]

    assert scale(293.15, 77) * scale(77, 293.15) == pytest.approx(1, abs=1e-14)
    assert scale(4, 4) == scale(300, 300) == 1
    for start, end in [(3, 77), (77, 301)]:
        with pytest.raises(ValueError, match=f"titanium_grade_{grade} outside"):
            scale(start, end)
