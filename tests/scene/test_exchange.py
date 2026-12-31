"""Whole-system interchange exercises external readers as well as our own."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import cli
from optomech.scene import SceneError, load_prescription
from optomech.sequential.exchange import Face, System, convert, read_system
from optomech.sequential.exchange.optiland import from_optiland, to_optiland

PAIR = Path("examples/sequential/pair.yaml")
FORMATS = [".zmx", ".seq", ".json", ".yaml"]


@pytest.fixture
def objective(tmp_path):
    # Finite conjugate, separate stop, cemented doublet, aspheric exit face.
    system = System(
        "Objective",
        4.0,
        [486.1, 587.6, 656.3],
        [
            Face(thickness=200),
            Face(thickness=3, stop=True, semi_diameter=2),
            Face(50, 4, "N-BK7", 6),
            Face(-25, 2, "N-SF5", 6),
            Face(-80, 40, None, 5, conic=-0.5, asphere=[1e-7, -2e-10]),
            Face(),
        ],
        2,
        [1, 2, 1],
        [[0, 0], [1, -2]],
        [1, 0.5],
    )
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(system.data()))
    return path, system


@pytest.mark.parametrize("source", FORMATS)
@pytest.mark.parametrize("target", FORMATS)
def test_system(tmp_path, objective, source, target):
    path, expected = objective
    a, b = tmp_path / ("first" + source), tmp_path / ("second" + target)
    convert(path, a, strict=True)
    convert(a, b, strict=True)
    assert read_system(b, []) == expected
    assert load_prescription(b) == expected


@pytest.mark.parametrize("suffix", FORMATS)
def test_native(tmp_path, suffix):
    path = tmp_path / ("out" + suffix)
    native = tmp_path / "native.yaml"
    with pytest.raises(SceneError, match="optimization plan"):
        convert(PAIR, path, strict=True)
    assert not path.exists()
    assert convert(PAIR, path)["warnings"]
    assert load_prescription(path).lenses == load_prescription(PAIR).lenses
    convert(path, native, native=True)
    assert load_prescription(native) == load_prescription(path)
    with pytest.raises(SceneError, match="exists"):
        convert(PAIR, path)


def test_fixtures_and_unsupported(tmp_path, capsys):
    fixtures = Path("tests/data/lensfiles")
    out = tmp_path / "out.yaml"
    assert cli.main(["sequential-convert", str(fixtures / "la1131_synthetic.seq"), "-o", str(out), "--native"]) == 0
    assert math.isinf(load_prescription(out).lenses[0].r1)
    zmx = fixtures / "al1225_synthetic.zmx"
    assert read_system(zmx, []).surfaces[2].coating == "THORB"
    assert cli.main(["sequential-convert", str(zmx), "-o", str(tmp_path / "out.json")]) == 2
    assert "coating" in capsys.readouterr().out
    bad = tmp_path / "bad.zmx"
    bad.write_text(zmx.read_text().replace("TYPE EVENASPH", "TYPE COORDBRK"))
    with pytest.raises(SceneError, match="coordinate break"):
        read_system(bad, [])


def test_decentered_optic(objective):
    _, system = objective
    data = to_optiland(system)
    data["surface_group"]["surfaces"][1]["geometry"]["cs"]["x"] = 1
    assert from_optiland(data).surfaces[1].decenter_mm == [1, 0]
    data["surface_group"]["surfaces"][1]["geometry"]["cs"]["reference_cs"] = {"x": 2}
    with pytest.raises(SceneError, match="surface 1"):
        from_optiland(data)


@pytest.mark.parametrize("suffix", FORMATS[:3])
def test_external_reader(tmp_path, suffix):
    io = pytest.importorskip("optiland.fileio")
    path = tmp_path / ("optic" + suffix)
    convert(PAIR, path)
    optic = {".json": io.load_optiland_file, ".zmx": io.load_zemax_file, ".seq": io.load_codev_file}[suffix](str(path))
    assert len(optic.surfaces) == 6
    assert float(optic.surfaces.positions.ravel()[-1]) == pytest.approx(56.0)
    dest = tmp_path / "saved.json"
    io.save_optiland_file(optic, str(dest))
    spec = read_system(dest, [])
    assert spec.surfaces[1].semi_diameter == 6
    assert spec.surfaces[3].material == "N-BK7"
    assert spec.surfaces[1].stop
    assert sorted(spec.wavelengths_nm) == pytest.approx([486.1, 587.6, 656.3])
    assert spec.wavelengths_nm[spec.primary - 1] == pytest.approx(486.1)


def test_mcp_conversion(tmp_path):
    from physics_bench import call

    path = tmp_path / "pair.zmx"
    args = {"file_path": str(PAIR), "output_path": str(path)}
    assert not call("convert_sequential", args).is_error
    assert load_prescription(path).lenses == load_prescription(PAIR).lenses
    assert call("convert_sequential", args).is_error


def test_optiland_cemented(objective, tmp_path):
    io = pytest.importorskip("optiland.fileio")
    source, expected = objective
    path = tmp_path / "objective.json"
    convert(source, path)
    optic = io.load_optiland_file(str(path))
    dest = tmp_path / "saved.json"
    io.save_optiland_file(optic, str(dest))
    assert read_system(dest, []) == expected


def test_zemax_dimensions_and_warnings(tmp_path):
    source = tmp_path / "example.zmx"
    source.write_text("""MODE SEQ
UNIT CM
ENPD 0.4
FTYP 0 0 1 1 0 0 0
WAVM 1 0.55 1
UNKNOWN_SETTING 1
SURF 0
DISZ INFINITY
SURF 1
STOP
CURV 0.2
GLAS N-BK7
DIAM 0.6
DISZ 0.4
SURF 2
TYPE EVENASPH
PARM 2 0.0001
DIAM 0.6
DISZ 4
SURF 3
""")
    out = tmp_path / "result.yaml"
    with pytest.raises(SceneError, match="UNKNOWN_SETTING"):
        convert(source, out, strict=True)
    assert not out.exists()
    with pytest.raises(SceneError, match="UNKNOWN_SETTING"):
        load_prescription(source)
    assert convert(source, out)["warnings"]
    system = read_system(out, [])
    assert system.entrance_pupil_mm == 4
    assert system.wavelengths_nm == [550]
    assert system.surfaces[1].radius == 50
    assert system.surfaces[2].asphere == pytest.approx([1e-7])
    assert system.surfaces[2].thickness == 40


def test_trace_preserved_through_all_formats(tmp_path):
    from optomech.sequential.design import PreparedPrescription

    path = PAIR
    for suffix in FORMATS:
        out = tmp_path / ("converted" + suffix)
        convert(path, out)
        path = out

    def trace(source):
        prepared = PreparedPrescription(load_prescription(source), rays=101)
        return prepared.trace(detailed=True)["by_source"]

    expected, actual = trace(PAIR), trace(path)
    assert set(actual) == set(expected)
    for key in expected:
        assert actual[key]["rays"] == pytest.approx(expected[key]["rays"], abs=1e-12, rel=1e-12)


def test_codev_sorts_weights_and_reference_together(tmp_path, objective):
    path, system = objective
    system.primary = 1
    system.wavelength_weights = [1.0, 2.0, 3.0]
    path.write_text(yaml.safe_dump(system.data()))
    seq = tmp_path / "ordered.seq"
    convert(path, seq)
    commands = seq.read_text().splitlines()
    assert commands[0] == "LEN NEW"
    assert "REF 3" in commands and "WTW 3 2 1" in commands
    assert "NBK7_SCHOTT" in seq.read_text()
    assert read_system(seq, []) == system
    # A third-party editor may discard comments. The prescription still has
    # the same physical weights and primary wavelength in its own order.
    seq.write_text("\n".join(line for line in commands if not line.startswith("!")))
    result = read_system(seq, [])
    assert result.wavelengths_nm == system.wavelengths_nm[::-1]
    assert result.wavelengths_nm[result.primary - 1] == system.wavelengths_nm[0]
    assert result.wavelength_weights == system.wavelength_weights[::-1]


def test_second_order_term_preserved_or_refused(tmp_path, objective):
    path, system = objective
    system.surfaces[4].a2 = 1e-6
    path.write_text(yaml.safe_dump(system.data()))
    zmx = tmp_path / "test.zmx"
    optic = tmp_path / "test.json"
    convert(path, zmx, strict=True)
    convert(zmx, optic, strict=True)
    assert read_system(optic, []) == system
    with pytest.raises(SceneError, match="A2"):
        convert(optic, tmp_path / "test.seq")
