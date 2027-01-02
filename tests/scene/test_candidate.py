import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from optomech import cli
from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription, prescription_data, run_design
from optomech.sequential.exchange import convert, read_system
from optomech.sequential.model import FocalConstraint, Optimization

STUDY = Path("examples/tolerancing/prescription.yaml")
PAIR = Path("examples/sequential/pair.yaml")


def test_candidate(tmp_path):
    pair = load_prescription(PAIR)
    variables = (
        ("front", "thickness", 2.0, 6.0),
        ("rear", "thickness", 2.0, 6.0),
        ("front", "gap_after", 3.0, 14.0),
        ("rear", "gap_after", 36.0, 50.0),
        ("front", "r1", 40.0, 65.0),
    )
    constraint = FocalConstraint("effective_focal_length_mm", 50.0, 587.6, "rear", "r1", (40.0, 65.0))
    spec = replace(pair, optimize=Optimization(variables, 60, focal_constraint=constraint))
    fields = [[x, y] for x in (0, 4, -4) for y in (0, 4, -4)]
    solved, report = PreparedPrescription(spec, rays=512).optimize(fields_deg=fields)
    assert report["converged"]
    data = prescription_data(solved)
    assert data["fields_deg"] == fields
    path = tmp_path / "candidate.yaml"
    path.write_text(yaml.safe_dump(data))
    loaded = load_prescription(path)
    assert loaded == solved
    assert PreparedPrescription(loaded, rays=512).trace() == PreparedPrescription(solved, rays=512).trace_fields(fields)
    assert solved.lenses[0].r1 == pytest.approx(48.24137052890972)
    assert solved.lenses[1].r1 == pytest.approx(44.94228387042807)
    assert [(lens.thickness, lens.gap_after) for lens in solved.lenses] == [(6, 14), (6, 36)]
    again, repeated = PreparedPrescription(loaded, rays=512).optimize()
    assert again.fields_deg == solved.fields_deg
    assert repeated["initial_merit"] == pytest.approx(report["merit"])
    for i, (grid, weights) in enumerate([(fields, [1] * 9), ([[1, -3], [-2, 1]], [0.25, 2])]):
        data.update(fields_deg=grid, field_weights=weights)
        path.write_text(yaml.safe_dump(data))
        for suffix, keys in [("seq", ("XAN", "YAN", "WTF")), ("zmx", ("XFLN", "YFLN", "FWGN"))]:
            out = tmp_path / f"out{i}.{suffix}"
            result = convert(path, out)
            assert "optimization plan" in result["warnings"][0]
            rows = {k: list(map(float, v)) for k, *v in map(str.split, out.read_text().splitlines()) if k in keys}
            assert [rows[k] for k in keys] == [list(x) for x in zip(*grid)] + [weights]
            system = read_system(out, [])
            assert system.primary == 1
            assert system.fields_deg == grid and system.field_weights == weights
            back = tmp_path / f"restored{i}{suffix}.yaml"
            convert(out, back, native=True, strict=True)
            restored = load_prescription(back)
            assert restored.fields_deg == tuple(map(tuple, grid))
            assert restored.field_weights == tuple(weights)


@pytest.mark.parametrize("name", ["doublet", "prescription"])
@pytest.mark.parametrize("suffix", ["seq", "zmx"])
def test_study(tmp_path, name, suffix):
    src = Path(f"examples/tolerancing/{name}.yaml")
    out = tmp_path / f"out.{suffix}"
    with pytest.raises(SceneError, match="tolerancing"):
        convert(src, out, strict=True)
    assert not out.exists()
    result = convert(src, out)
    assert "compensators" in result["warnings"][0]
    assert any(d["property"] == "tolerancing" and d["disposition"] == "omitted" for d in result["diagnostics"])
    before = out.read_bytes()
    with pytest.raises(SceneError):
        convert(src, out, strict=True)
    assert out.read_bytes() == before
    saved = tmp_path / "same.yaml"
    convert(src, saved, native=name == "prescription", strict=True)
    assert yaml.safe_load(saved.read_text())["tolerancing"] == yaml.safe_load(src.read_text())["tolerancing"]


def test_cli_and_mcp_save(tmp_path, capsys):
    from optomech import mcp_server

    fields = [[0, 0], [-1, 2]]
    out = tmp_path / "grid.yaml"
    assert (
        cli.main(
            [
                "sequential",
                str(PAIR),
                "--optimize",
                str(out),
                "--rays",
                "64",
                "--trace-field-deg",
                "0",
                "0",
                "--trace-field-deg",
                "-1",
                "2",
            ]
        )
        == 0
    )
    capsys.readouterr()
    saved = yaml.safe_load(out.read_text())
    mcp = mcp_server.sequential_design(scene_yaml=PAIR.read_text(), optimize=True, rays=64, fields_deg=fields)
    assert saved == yaml.safe_load(mcp["prescription_yaml"])
    assert saved["fields_deg"] == fields


def test_diagnostics(tmp_path):
    from optomech.sequential.exchange import ConversionError

    source = tmp_path / "input.yaml"
    out = tmp_path / "output.seq"
    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("entrance_pupil_mm")
    data["image_fno"] = 10
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ConversionError) as exc:
        convert(source, out, strict=True)
    assert not out.exists()
    records = {d["property"]: d for d in exc.value.diagnostics}
    assert records["aiming"]["disposition"] == records["optimize"]["disposition"] == "omitted"
    assert records["image_fno"]["disposition"] == "frozen"
    assert records["wavelengths_nm"]["exported_value"] == [656.3, 587.6, 486.1]
    data.pop("optimize")
    data.pop("image_fno")
    data["entrance_pupil_mm"] = 4
    data["surfaces"][2]["inner_radius"] = 1
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ConversionError) as exc:
        convert(source, out)
    assert exc.value.diagnostics[-1]["disposition"] == "unsupported"
    for study in ([], {"errors": "wrong"}):
        source.write_text(yaml.safe_dump(dict(yaml.safe_load(PAIR.read_text()), tolerancing=study)))
        with pytest.raises(SceneError, match="tolerancing"):
            convert(source, out)
    with pytest.raises(SceneError, match="bench.*sequential prescription"):
        convert("examples/fluorescence_branch.yaml", out)
    assert not out.exists()


def test_reference_packet(tmp_path):
    from scripts.validation.exchange_reference import compare, generate

    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("optimize")
    data["surfaces"][1].pop("stop")
    data["surfaces"][2].update(stop=True, semi_diameter=2)
    data["surfaces"][4]["decenter_mm"] = [0.1, -0.2]
    source = tmp_path / "input.yaml"

    def packet(name, values):
        source.write_text(yaml.safe_dump(values))
        generate(source, tmp_path / name, 16)
        return tmp_path / name

    ref = packet("ref", data)
    reordered = dict(data, wavelengths_nm=data["wavelengths_nm"][::-1])
    assert not list(compare(ref, packet("reordered", reordered)))
    for name, values, key in [
        ("deleted", dict(data, fields_deg=[[0, 0]], field_weights=[1]), "fields/"),
        ("swapped", dict(data, field_weights=[0.5, 1]), "fields/"),
        ("aim", dict(data, aiming="paraxial"), "ray "),
    ]:
        assert any(key in line for line in compare(ref, packet(name, values)))
    data["surfaces"][2]["material"] = "N-SF5"
    data["surfaces"][4]["thickness"] += 0.1
    changes = list(compare(ref, packet("geometry", data)))
    assert any("S2/material" in line for line in changes)
    assert any("S5/vertex_mm" in line for line in changes)


def test_surface_override():
    system = load_prescription("examples/sequential/optimize_doublet.yaml")
    grid = [[0.5, 1.0], [-1.0, 0.5], [0.0, 0.0]]
    solved, _ = PreparedPrescription(system, rays=64).optimize(fields_deg=grid)
    assert solved.fields_deg == grid and solved.field_weights == [1, 1, 1]
    assert system.field_weights == [1, 0.5]


def test_clean_and_combined(tmp_path):
    data = yaml.safe_load(PAIR.read_text())
    plan = data.pop("optimize")
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(data))
    report = convert(path, tmp_path / "clean.seq", strict=True)
    assert not report["warnings"]
    assert all(d["disposition"] == "preserved" for d in report["diagnostics"])
    assert "fields_deg" not in prescription_data(load_prescription(path))
    study = yaml.safe_load(Path("examples/tolerancing/prescription.yaml").read_text())["tolerancing"]
    path.write_text(yaml.safe_dump(dict(data, tolerancing=study, optimize=plan)))
    report = convert(path, tmp_path / "study.zmx")
    assert {d["property"] for d in report["diagnostics"] if d["disposition"] == "omitted"} == {
        "optimize",
        "tolerancing",
    }


def test_packet_clipping(tmp_path):
    import csv

    from scripts.validation.exchange_reference import generate

    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("optimize")
    data["surfaces"][4]["semi_diameter"] = 1
    source = tmp_path / "clipped.yaml"
    source.write_text(yaml.safe_dump(data))
    folder = tmp_path / "packet"
    generate(source, folder, 32)
    manifest = json.loads((folder / "manifest.json").read_text())
    with (folder / "rays.csv").open() as stream:
        clipped = [row for row in csv.DictReader(stream) if row["status"] == "clipped"]
    assert clipped and all(row["terminal"] == "4" and not row["image_x"] for row in clipped)
    assert sum(spot["counts"].get("clipped", 0) for spot in manifest["model"]["spots"].values()) == len(clipped)


def test_packet_integrity(tmp_path):
    from shutil import copytree

    from scripts.validation.exchange_reference import compare, generate

    ref, candidate = tmp_path / "ref", tmp_path / "candidate"
    generate(Path("examples/sequential/optimize_doublet.yaml"), ref, 16)
    copytree(ref, candidate)
    assert not list(compare(ref, candidate))
    seq = candidate / "candidate.seq"
    seq.write_text(seq.read_text().replace("WTF 1 0.5", "WTF 0.5 1"))
    (candidate / "candidate.zmx").unlink()
    manifest = candidate / "manifest.json"
    data = json.loads(manifest.read_text())
    data["last_surface"] += 1
    data["rms"] = "chief ray"
    manifest.write_text(json.dumps(data))
    differences = list(compare(ref, candidate))
    for key in ("candidate.seq SHA-256", "candidate.zmx missing", "last_surface", "rms"):
        assert any(key in line for line in differences)


def test_packet_matches_physical_rows(tmp_path):
    from scripts.validation.exchange_reference import compare, generate

    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("optimize")
    data["aiming"] = "paraxial"
    data["wavelengths_nm"][0] = 501.3
    data["surfaces"][4]["decenter_mm"] = [0.1, -0.2]
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(data))
    ref = tmp_path / "ref"
    generate(source, ref, 16)
    for ext in ("zmx", "seq"):
        target = tmp_path / ext
        generate(ref / f"candidate.{ext}", target, 16)
        assert not list(compare(ref, target))


@pytest.mark.parametrize("name", ["doublet", "prescription"])
def test_optimized_study_remains_visible(name, tmp_path):
    data = yaml.safe_load(Path(f"examples/tolerancing/{name}.yaml").read_text())
    plan = "optimize_doublet" if name == "doublet" else "pair"
    data["optimize"] = yaml.safe_load(Path(f"examples/sequential/{plan}.yaml").read_text())["optimize"]
    src = tmp_path / "combined.yaml"
    src.write_text(yaml.safe_dump(data))
    solved, _ = PreparedPrescription(load_prescription(src), rays=64).optimize()
    saved = tmp_path / "saved.yaml"
    saved.write_text(yaml.safe_dump(prescription_data(solved)))
    assert yaml.safe_load(saved.read_text())["tolerancing"] == data["tolerancing"]
    with pytest.raises(SceneError, match="tolerancing"):
        convert(saved, tmp_path / "candidate.zmx", strict=True)
    result = convert(saved, tmp_path / "candidate.seq")
    assert {d["property"] for d in result["diagnostics"] if d["disposition"] == "omitted"} == {
        "tolerancing",
        "optimize",
    }


def test_prior_warnings_and_aiming_metadata(tmp_path):
    src = tmp_path / "input.yaml"
    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("optimize")
    src.write_text(yaml.safe_dump(data))
    out = tmp_path / "aim.json"
    with pytest.raises(SceneError, match="configure iterative"):
        convert(src, out, strict=True)
    assert not out.exists()
    report = convert(src, out)
    assert report["warnings"] == ["configure iterative aiming separately in the destination program"]
    aiming = next(row for row in report["diagnostics"] if row["property"] == "aiming")
    assert aiming["disposition"] == "preserved"
    assert aiming["exported_value"] == {"mode": "iterative", "reference": "stop"}
    assert read_system(out, []).aiming == "iterative"
    data.update(aiming="paraxial", import_warnings=["changed material"])
    src.write_text(yaml.safe_dump(data))
    for ext in ("seq", "zmx"):
        with pytest.raises(SceneError, match="changed material"):
            convert(src, tmp_path / f"out.{ext}", strict=True)
    saved = tmp_path / "out.yaml"
    convert(src, saved, strict=True)
    assert read_system(saved, []).import_warnings == ["changed material"]


def test_focus_cannot_silently_drop_singlet_study(tmp_path, capsys):
    out = tmp_path / "solution.yaml"
    args = ["sequential", str(STUDY), "--optimize", str(out), "--focus-gap-mm", "39", "45", "--rays", "32"]
    assert cli.main([*args, "--aiming", "iterative"]) == 2
    assert "tolerancing" in json.loads(capsys.readouterr().out)["error"]
    assert not out.exists()
    assert cli.main(args) == 0
    assert yaml.safe_load(out.read_text())["tolerancing"] == yaml.safe_load(STUDY.read_text())["tolerancing"]
    spec = load_prescription(STUDY)
    _, report = run_design(spec, aiming="iterative", rays=32)
    assert report["rays_per_wavelength"] == 32


def test_vendor_warning_survives_yaml(tmp_path):
    data = yaml.safe_load(Path("examples/sequential/pair.yaml").read_text())
    data.pop("optimize")
    src = tmp_path / "src.yaml"
    src.write_text(yaml.safe_dump(data))
    vendor = tmp_path / "input.zmx"
    convert(src, vendor, strict=True)
    vendor.write_text(vendor.read_text().replace("MODE SEQ", "MODE SEQ\nUNKN 5"))
    warnings = ["unmapped commands: UNKN"]
    intermediate = tmp_path / "intermediate.yaml"
    assert convert(vendor, intermediate)["warnings"] == warnings
    assert yaml.safe_load(intermediate.read_text())["import_warnings"] == warnings
    assert prescription_data(read_system(vendor, []))["import_warnings"] == warnings
    copy = tmp_path / "copy.yaml"
    convert(intermediate, copy, strict=True)
    target = tmp_path / "target.seq"
    with pytest.raises(SceneError, match="UNKN"):
        convert(copy, target, strict=True)
    assert not target.exists()
    assert "UNKN" in convert(copy, target)["warnings"][0]


def _objective():
    data = yaml.safe_load(Path("examples/sequential/optimize_doublet.yaml").read_text())
    data.pop("optimize")
    data.pop("aiming")
    return data


@pytest.mark.parametrize("case", ["break", "wavelength"])
def test_packet_physical_round_trip(tmp_path, case):
    from scripts.validation.exchange_reference import compare, generate

    data = _objective()
    if case == "break":
        data["surfaces"].insert(3, {"coordinate_break": True})
        ext = "seq"
    else:
        data["wavelengths_nm"][0] = 500.000000000025
        ext = "zmx"
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    a, b = tmp_path / "original", tmp_path / "roundtrip"
    generate(source, a, 16)
    generate(a / f"candidate.{ext}", b, 16)
    assert not list(compare(a, b))
    model = json.loads((a / "manifest.json").read_text())["model"]
    assert all(channel["efl_mm"] is not None for channel in model["wavelengths"].values())


def test_packet_channel_matching_boundaries(tmp_path):
    from scripts.validation.exchange_reference import compare, generate

    data = _objective()
    source = tmp_path / "input.yaml"

    def packet(name, wave):
        data["wavelengths_nm"][0] = wave
        source.write_text(yaml.safe_dump(data))
        generate(source, tmp_path / name, 8)
        return tmp_path / name

    original = packet("ref", 500.0)
    changed = packet("changed", 500.000001)
    assert any("wavelengths/" in d for d in compare(original, changed))
    ambiguous = packet("ambiguous", 587.6 + 1e-11)
    with pytest.raises(SceneError, match="Ambiguous"):
        list(compare(original, ambiguous))


def _fixed_pair():
    system = read_system(PAIR, [])
    return system.data()


def test_marginal_reference_survives_aiming_override(tmp_path):
    data = _fixed_pair()
    data["aiming_reference"] = "marginal"
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    loaded = load_prescription(source)
    _, actual = run_design(loaded, aiming="iterative", rays=32)
    _, expected = run_design(read_system(source, []), aiming="iterative", rays=32)
    assert actual["by_source"]["source_1"]["rms_radius_mm"] == pytest.approx(
        expected["by_source"]["source_1"]["rms_radius_mm"], abs=1e-12
    )
    with pytest.raises(SceneError, match="aiming"):
        loaded.native()
    for suffix in ("yaml", "json"):
        out = tmp_path / f"keep.{suffix}"
        convert(source, out, strict=True)
        assert read_system(out, []).aiming_reference == "marginal"
    for suffix in ("seq", "zmx", "yaml"):
        out = tmp_path / f"omit.{suffix}"
        with pytest.raises(SceneError, match="marginal"):
            convert(source, out, strict=True, native=suffix == "yaml")
        assert not out.exists()
        result = convert(source, out, native=suffix == "yaml")
        assert result["aiming_reference"] == "marginal"
        assert any(d["property"] == "aiming_reference" and d["disposition"] == "omitted" for d in result["diagnostics"])


def test_focus_rejects_existing_singlet_plan(tmp_path, capsys):
    target = tmp_path / "focus.yaml"
    args = ["sequential", str(PAIR), "--optimize", str(target), "--focus-gap-mm", "39", "45", "--rays", "32"]
    assert cli.main(args) == 2
    assert "optimize plan" in json.loads(capsys.readouterr().out)["error"]
    assert not target.exists()
    with pytest.raises(SceneError, match="optimize plan"):
        PreparedPrescription(load_prescription(PAIR), rays=32).focus([39, 45])


@pytest.mark.parametrize("name", ["HIKARI-SF4", "SF4_HIKARI", "SF4_SCHOTT"])
def test_vendor_catalog_names(tmp_path, name):
    data = _fixed_pair()
    for i in (1, 3):
        data["surfaces"][i]["material"] = name
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    catalog = "SCHOTT" if "SCHOTT" in name else "HIKARI"
    for suffix in ("seq", "zmx"):
        out = tmp_path / f"glass.{suffix}"
        convert(source, out, strict=True)
        if suffix == "seq":
            assert f" SF4_{catalog}\n" in out.read_text()
        else:
            assert f"GCAT {catalog}\n" in out.read_text()
            assert out.read_text().count(" GLAS SF4 ") == 2
        assert read_system(out, []).surfaces[1].index(587.6) == read_system(source, []).surfaces[1].index(587.6)


def test_zemax_catalog_selection(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(_fixed_pair()))
    vendor = tmp_path / "input.zmx"
    convert(source, vendor, strict=True)
    raw = vendor.read_text().replace("N-BK7", "SF4").replace("GCAT SCHOTT", "GCAT HIKARI")
    vendor.write_text(raw)
    out = tmp_path / "import.yaml"
    convert(vendor, out, strict=True)
    face = read_system(out, []).surfaces[1]
    assert face.material == "HIKARI-SF4"
    assert face.index(587.6) == pytest.approx(1.7551948985383992, abs=1e-13)
    for catalogs in ("HIKARI SCHOTT", "SCHOTT HIKARI", "UNKNOWN"):
        vendor.write_text(raw.replace("GCAT HIKARI", "GCAT " + catalogs))
        with pytest.raises(SceneError, match="catalog"):
            convert(vendor, tmp_path / "bad.yaml", strict=True)
        assert not (tmp_path / "bad.yaml").exists()
    data = _fixed_pair()
    data["surfaces"][1]["material"] = "HIKARI-SF4"
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(SceneError, match="catalog"):
        convert(source, tmp_path / "ambiguous.zmx")
    assert not (tmp_path / "ambiguous.zmx").exists()


@pytest.mark.parametrize("token", ["SF4_HOYA", "NBK7_HIKARI", "SF4_OHARA"])
@pytest.mark.parametrize("ext", ["zmx", "seq", "yaml"])
def test_unavailable_catalog_cannot_fall_back(tmp_path, token, ext):
    data = _fixed_pair()
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    if ext == "yaml":
        data["surfaces"][1]["material"] = token
        source.write_text(yaml.safe_dump(data))
    else:
        vendor = tmp_path / f"in.{ext}"
        convert(source, vendor, strict=True)
        vendor.write_text(vendor.read_text().replace("N-BK7" if ext == "zmx" else "NBK7_SCHOTT", token))
        source = vendor
    target = tmp_path / "target.json"
    with pytest.raises(SceneError, match="catalog"):
        convert(source, target, strict=True)
    assert not target.exists()


def test_codev_unqualified_ambiguous_glass(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(_fixed_pair()))
    vendor = tmp_path / "input.seq"
    convert(source, vendor, strict=True)
    vendor.write_text(vendor.read_text().replace("NBK7_SCHOTT", "SF4"))
    with pytest.raises(SceneError, match="ambiguous"):
        read_system(vendor, [])


@pytest.mark.parametrize("name", ["UVFS", "FUSED_SILICA", "SiO2", "BGG"])
def test_optiland_material_selectors(tmp_path, name):
    data = _fixed_pair()
    data["surfaces"][1]["material"] = name
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    out = tmp_path / "export.json"
    convert(source, out, strict=True)
    row = json.loads(out.read_text())["surface_group"]["surfaces"][1]["material_post"]
    expected = ("BGG", "misc", "Zelmon") if name == "BGG" else ("SiO2", "SiO2", "Malitson")
    assert (row["name"], row["catalog"], row["reference"]) == expected
    before = read_system(source, []).surfaces[1]
    after = read_system(out, []).surfaces[1]
    for wave in data["wavelengths_nm"]:
        assert after.index(wave) == before.index(wave)


@pytest.mark.parametrize("ext", ["seq", "json"])
def test_folded_break_annotations(tmp_path, ext):
    data = _fixed_pair()
    data["surfaces"].insert(2, {"coordinate_break": True, "decenter_mm": [0.5, 0], "comment": "datum"})
    data["surfaces"].insert(3, {"coordinate_break": True, "comment": "second"})
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(data))
    target = tmp_path / f"out.{ext}"
    with pytest.raises(SceneError, match="coordinate.break"):
        convert(source, target, strict=True)
    assert not target.exists()
    report = convert(source, target)
    assert report["warnings"]
    omitted = [d for d in report["diagnostics"] if d["disposition"] == "omitted"]
    assert omitted[0]["source_value"] == {"S2": "datum", "S3": "second"}
    assert read_system(target, []).surfaces[2].decenter_mm == [0.5, 0]
    zmx = tmp_path / "keep.zmx"
    convert(source, zmx, strict=True)
    assert [face.comment for face in read_system(zmx, []).surfaces[2:4]] == ["datum", "second"]


@pytest.mark.parametrize("name", ["FUSED_SILICA", "BGG"])
def test_optiland_external_material_readback(tmp_path, name):
    io = pytest.importorskip("optiland.fileio")
    data = _fixed_pair()
    data["surfaces"][1]["material"] = name
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(data))
    out = tmp_path / "export.json"
    convert(source, out, strict=True)
    optic = io.load_optiland_file(str(out))
    saved = tmp_path / "saved.json"
    io.save_optiland_file(optic, str(saved))
    before = read_system(source, []).surfaces[1]
    after = read_system(saved, []).surfaces[1]
    for wave in data["wavelengths_nm"]:
        assert after.index(wave) == before.index(wave)
