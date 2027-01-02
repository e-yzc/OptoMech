"""The draft builder needs independent focal evidence and must not borrow a neighbor's CAD."""
import copy
import math
import sys
from pathlib import Path

import pytest

from optomech.parts import catalog

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/catalog/shared"))
try:
    import discovery_prescriptions as drafts
finally:
    sys.path.pop(0)


def edmund(**changes):
    row = {"Stock Number": "32-023", "Type": "Double-Convex Lens", "Title": "3 mm double-convex",
           "Radius R1=-R2 (mm)": "3.50", "Substrate": "N-SF5", "Coating": "Uncoated",
           "Wavelength Range (nm)": "380 - 2500", "Dia. (mm)": "3.00  +0.0/-0.025",
           "CT (mm)": "2.30 ±0.05", "ET (mm)": "1.64", "CA (mm)": "2.5",
           "EFL (mm)": "3.00", "BFL (mm)": "2.21", "Focal Length Specification Wavelength (nm)": "587.6"}
    return drafts.edmund_record(row | changes, product="/p/3mm-dia-x-3mm-fl-uncoated-double-convex-lens/2099/",
                                family="12004", digest="f"*64, checked="2027-01-01")


def test_symmetric_and_plano_radii():
    r = edmund()
    assert (r["optical"]["r1"], r["optical"]["r2"]) == (3.5, -3.5)
    assert r["mechanical"] == {"diameter": 3., "edge_thickness": 1.64}
    assert r["nominal"] == {"wavelength_nm": 587.6, "efl": 3., "bfl": 2.21}
    assert r["source"]["table_sha256"] == "f"*64
    assert "productFamilyID=12004" in r["source"]["table_url"]
    r = edmund(**{"Type": "Plano-Concave Lens", "Radius R1 (mm)": "-4.71", "BFL (mm)": "-6.56", "EFL (mm)": "-6"})
    assert (r["optical"]["r1"], r["optical"]["r2"]) == (-4.71, math.inf)


def test_explicit_reference_in_microns():
    r = edmund(**{"Focal Length Specification Wavelength (nm)": "", "EFL (mm)": "12.50 @ 10.6µm",
                  "BFL (mm)": "12.11", "Wavelength Range (nm)": "2000 - 14000", "Substrate": "Germanium (Ge)"})
    assert r["nominal"]["wavelength_nm"] == 10600
    assert r["optical"]["material"] == "Ge"


@pytest.mark.parametrize("changes", [
    {"BFL (mm)": ""}, {"Focal Length Specification Wavelength (nm)": ""},
    {"EFL (mm)": "3 @ 550nm"}, {"BFL (mm)": "2.21 @ 587.6mm"},
    {"Type": "Double-Concave Lens"}, {"Type": "Aspheric Lens"},
    {"Radius R1=-R2 (mm)": "1.2"}, {"CA (mm)": "5"},
    {"Wavelength Range (nm)": "633"}, {"Stock Number": "../invalid"},
])
def test_unresolved_edmund_rows(changes):
    with pytest.raises((ValueError, KeyError)):
        edmund(**changes)


def thorlabs(coat="C", treatment="AR Coating: 1050 - 1700 nm", **changes):
    sku = "LA1074-"+coat
    return dict(vendor="Thorlabs", part_number=sku, family="plano_convex", mounted="False",
                checked="2027-01-01", product_url="https://www.thorlabs.com/item/"+sku,
                description='N-BK7 Plano-Convex Lens, Ø1/2", f = 20 mm, '+treatment) | changes


@pytest.fixture
def donors():
    return [copy.deepcopy(catalog.load_part(pn)) for pn in ["LA1074-A", "LA1074-B"]]


def test_variant_inherits_optics_only(donors):
    r = drafts.thorlabs_record(thorlabs(), donors)
    assert r["mechanical"] == {"diameter": 12.7}
    assert "ar_reflectance" not in r["optical"]
    assert r["optical"]["wavelength_range_nm"] == [1050, 1700]
    assert r["source"]["geometry_from"] == ["LA1074-A", "LA1074-B"]
    r = drafts.thorlabs_record(thorlabs("YAG", "532/1064 nm V-Coat"), donors)
    assert r["optical"]["coating_lines_nm"] == [532, 1064]
    assert "wavelength_range_nm" not in r["optical"]


@pytest.mark.parametrize("row", [
    thorlabs("YAG", "532 nm V-Coat"), thorlabs("633", "780 nm V-Coat"),
    thorlabs(mounted="True"), thorlabs("AB"), thorlabs(family="plano_concave"),
    thorlabs(description='N-BK7 Plano-Convex Lens, Ø1", f = 20 mm, AR Coating: 1050 - 1700 nm'),
])
def test_variant_rejects_bad_identity(row, donors):
    with pytest.raises(ValueError):
        drafts.thorlabs_record(row, donors)


def test_variant_rejects_stale_or_indirect_geometry(donors):
    donors[0]["source"]["geometry_from"] = ["LA1074"]
    with pytest.raises(ValueError):
        drafts.thorlabs_record(thorlabs(), donors)
    donors[0]["source"].pop("geometry_from")
    donors[0]["mechanical"]["step"]["audit"]["record"] = "stale"
    with pytest.raises(ValueError):
        drafts.thorlabs_record(thorlabs(), donors)


def test_export_requires_discovered_grid_and_checks_workbook(tmp_path, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    path = tmp_path / "12004-grid.html"
    with pytest.raises(ValueError):
        drafts.fetch_table(path)
    path.touch()
    monkeypatch.setattr(drafts.time, "sleep", lambda _: None)
    monkeypatch.setattr(drafts.urllib.request, "urlopen", lambda req, timeout: BytesIO(b"<html>not a workbook"))
    with pytest.raises(ValueError):
        drafts.fetch_table(path)
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
    calls = []

    def export(req, timeout):
        calls.append(req.full_url)
        return BytesIO(data.getvalue())

    monkeypatch.setattr(drafts.urllib.request, "urlopen", export)
    assert drafts.fetch_table(path).name == "12004.xlsx"
    assert drafts.fetch_table(path).read_bytes() == data.getvalue()
    assert calls == [drafts.export_url("12004")]


def test_mounted_draft_keeps_glass_only(donors):
    row = thorlabs("A-ML", mounted="True",
                   description='Ø1/2" N-BK7 Plano-Convex Lens, SM05-Threaded Mount, f = 20 mm, ARC: 350 - 700 nm')
    r = drafts.thorlabs_mounted_record(row, donors[0])
    assert r["mechanical"] == {"diameter": 12.7, "cell_thread": "SM05"}
    assert r["source"]["geometry_from"] == ["LA1074-A"]
    assert r["nominal"] == donors[0]["nominal"]
    assert "ar_reflectance" not in r["optical"]
    with pytest.raises(ValueError):
        drafts.thorlabs_mounted_record(row, donors[1])
    for before, after in [("SM05", "SM1"), ("20 mm", "50 mm"), ("700 nm", "750 nm"), ("N-BK7", "UVFS")]:
        changed = row | {"description": row["description"].replace(before, after)}
        with pytest.raises(ValueError):
            drafts.thorlabs_mounted_record(changed, donors[0])
