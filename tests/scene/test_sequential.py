"""Sequential input validation, fixed tracing and bench export."""

import json
from pathlib import Path

import pytest
import yaml

from optomech import SceneError, load_scene, main
from optomech.scene.sequential import load_prescription, prescription_from_dict

EXAMPLE = Path(__file__).parents[2] / "examples/sequential/singlet.yaml"


def test_export_is_independent_and_preserves_existing_files(tmp_path, capsys):
    out = tmp_path / "bench.yaml"
    args = ["sequential", str(EXAMPLE), "--bench", str(out), "--export-only"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["bench"] == str(out) and "by_source" not in report
    scene = load_scene(out)
    assert [s.wavelength_nm for s in scene.sources] == [486.1, 587.6, 656.3]
    assert scene.elements[-1].position[0] == pytest.approx(52.54)
    out.write_text("keep")
    assert main(args) == 2
    assert "choose a new" in json.loads(capsys.readouterr().out)["error"]
    assert out.read_text() == "keep"


@pytest.mark.parametrize(("key", "value"), [
    ("material", "unknown_glass"), ("r1", 0), ("r2", True), ("thickness", 0),
    ("diameter", 2), ("gap_after", float("inf")), ("flip", 1), ("asphere1", [0.01]), ("name", ""),
])
def test_invalid_lens(key, value):
    data = yaml.safe_load(EXAMPLE.read_text())
    data["lenses"][0][key] = value
    with pytest.raises(SceneError):
        prescription_from_dict(data)


@pytest.mark.parametrize(("key", "value"), [
    ("kind", "bench"), ("wavelengths_nm", [500, 500]), ("wavelengths_nm", [float("nan")]),
    ("wavelengths_nm", [5]), ("entrance_pupil_mm", False), ("lenses", []), ("fields", [1]),
])
def test_invalid_prescription(key, value):
    with pytest.raises(SceneError):
        prescription_from_dict({**yaml.safe_load(EXAMPLE.read_text()), key: value})


def test_adjacent_faces_require_clearance():
    data = yaml.safe_load(EXAMPLE.read_text())
    first = data["lenses"][0]
    first.update(r2=50, gap_after=1.5)
    data["lenses"].append(dict(first, name="next", r1=-50, gap_after=10))
    with pytest.raises(SceneError, match="increase gap_after"):
        prescription_from_dict(data)
    first.update(gap_after=3)
    assert len(prescription_from_dict(data).lenses) == 2


def test_aspheric_gap_can_close_inside_a_clear_rim():
    data = yaml.safe_load(EXAMPLE.read_text())
    # The exit face is 0.1 mm high at the rim but reaches 1.51 mm inside.
    data["lenses"][0].update(r1=".inf", r2=".inf", diameter=20, asphere2=[.001, -9.9e-6], gap_after=1.)
    with pytest.raises(SceneError, match="increase gap_after"):
        prescription_from_dict(data)


def test_yaml_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("lenses: [")
    with pytest.raises(SceneError, match="bad.yaml"):
        load_prescription(path)


def test_flip_reverses_faces_and_signed_radii():
    data = yaml.safe_load(EXAMPLE.read_text())
    data["lenses"][0].update(r1=60, r2=-40, flip=True)
    lens, = prescription_from_dict(data).lenses
    assert (lens.r1, lens.r2) == (40, -60)


PAIR = EXAMPLE.with_name("pair.yaml")


@pytest.mark.parametrize("variable", [
    {"of": "front", "vary": "r2", "bounds": [1, 100]},
    {"of": "front", "vary": "r1", "bounds": [-10, 55]},
    {"of": "front", "vary": "r1", "bounds": [40, 45]},
    {"of": "front", "vary": "r1", "bounds": [50, 50]},
    {"of": "front", "vary": "gap_after", "bounds": [False, 12]},
    {"of": "bad", "vary": "gap_after", "bounds": [1, 12]},
    {"of": "front", "vary": "diameter", "bounds": [10, 15]},
])
def test_unsupported_design_variables(variable):
    data = yaml.safe_load(PAIR.read_text())
    data["optimize"]["variables"] = [variable]
    with pytest.raises(SceneError):
        prescription_from_dict(data)


def test_design_roundtrip_and_duplicates():
    from optomech.sequential.design import prescription_data

    spec = load_prescription(PAIR)
    data = json.loads(json.dumps(prescription_data(spec), allow_nan=False))
    assert prescription_from_dict(data) == spec
    data["optimize"]["variables"] *= 2
    with pytest.raises(SceneError, match="repeats"):
        prescription_from_dict(data)


def test_design_output_guards(tmp_path, capsys):
    path = tmp_path / "output.yaml"
    assert main(["sequential", str(PAIR), "--rays", "17", "--batch-size", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["rays_per_wavelength"] == 17
    for args in (["--strategy", "v"], ["--optimize", str(path), "--bench", str(path)], ["--png", str(path)],
                 ["--export-only", "--bench", str(path), "--imaging"]):
        assert main(["sequential", str(PAIR), *args]) == 2
        assert "error" in json.loads(capsys.readouterr().out)
        assert not path.exists()
    for args in (["--export-only"], ["--rays", "0"], ["--batch-size", "-1"]):
        assert main(["sequential", str(PAIR), *args]) == 2
        assert "error" in json.loads(capsys.readouterr().out)

    png = tmp_path / "image.png"
    args = ["sequential", str(PAIR), "--optimize", str(path), "--samples", "64", "--png", str(png)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert load_prescription(path).lenses[-1].gap_after == report["image_gap_mm"]
    assert png.read_bytes().startswith(b"\x89PNG")
    assert main(args) == 2
