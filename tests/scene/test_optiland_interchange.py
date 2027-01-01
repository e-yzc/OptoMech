"""Optiland import diagnostics, dispersion selection and aiming round trips."""

import json
import math

import pytest

from optomech import cli
from optomech.parts.lensfile.lenses import glass_name
from optomech.scene import SceneError, load_prescription
from optomech.sequential.exchange import Face, System, convert, from_optiland, to_optiland


def _data(**medium):
    system = System("Example", 4., [486.1, 587.6, 656.3], [
        Face(thickness=math.inf), Face(50., 4., "N-BK7", stop=True), Face(thickness=80.), Face()
    ])
    data = to_optiland(system)
    del data["optomech_aiming"]
    data["surface_group"]["surfaces"][1]["material_post"] = dict(type="Material", **medium)
    return data


@pytest.mark.parametrize("name", ["F5", "SF1", "SF4", "SF15", "LF5"])
def test_legacy_models_by_reference_or_catalog(name):
    schott = from_optiland(_data(name=name, catalog="SCHOTT"))
    hikari = from_optiland(_data(name=name, reference="hikari"))
    assert schott.surfaces[1].material == name
    assert hikari.surfaces[1].material == f"HIKARI-{name}"
    assert schott.surfaces[1].index(587.6) != hikari.surfaces[1].index(587.6)
    assert glass_name(f"{name}_HIKARI") == (f"HIKARI-{name}", True)
    assert from_optiland(to_optiland(hikari)) == hikari
    with pytest.raises(SceneError, match="ambiguous"):
        from_optiland(_data(name=name, match_policy="strict"))


def test_report_all_unresolved_materials():
    data = _data(name="SF4", catalog="wrong")
    data["surface_group"]["surfaces"][2]["material_post"] = dict(type="Material", name="Absent")
    with pytest.raises(SceneError, match="surface 1: .*wrong.*surface 2: .*Absent"):
        from_optiland(data)


def test_caf2_dispersion_choices_and_provenance(tmp_path):
    data = _data(name="CAF2")
    warnings = []
    default = from_optiland(data, warnings=warnings)
    assert "Malitson" in warnings[0]
    alternative = from_optiland(_data(name="CAF2", reference="Daimon-20"))
    for item in (default, alternative):
        assert from_optiland(to_optiland(item)) == item
    delta = [alternative.surfaces[1].index(w) - default.surfaces[1].index(w) for w in default.wavelengths_nm]
    assert delta == pytest.approx([2.1401771608e-5, 2.7581123347e-5, 3.0467835380e-5], abs=1e-14)
    path = tmp_path / "source.json"
    path.write_text(json.dumps(data))
    out = tmp_path / "result.yaml"
    with pytest.raises(SceneError, match="Malitson"):
        convert(path, out, strict=True)
    report = convert(path, out, strict=True, material_overrides={"CAF2": "CaF2-Daimon-20"})
    assert report["dispersion"][0]["source"].endswith("CaF2/Daimon-20.yml")
    assert load_prescription(out) == alternative


def test_wide_field_strategy(tmp_path, capsys):
    data = _data(name="SF4", reference="schott")
    data["fields"]["fields"][0]["y"] = 50.
    path = tmp_path / "wide.json"
    path.write_text(json.dumps(data))
    out = tmp_path / "out.yaml"
    assert "aiming" in load_prescription(path).import_warnings[0]
    with pytest.raises(SceneError, match="aiming"):
        convert(path, out, strict=True)
    assert not out.exists()
    assert cli.main(["sequential-convert", str(path), "-o", str(out), "--strict", "--aiming", "iterative",
                     "--material", "SF4=HIKARI-SF4"]) == 0
    assert json.loads(capsys.readouterr().out)["aiming"] == "iterative"
    system = load_prescription(out)
    assert system.surfaces[1].material == "HIKARI-SF4"
    assert system.aiming == "iterative" and system.aiming_reference == "marginal"
    assert from_optiland(to_optiland(system)) == system
