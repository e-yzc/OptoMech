"""Offline draft adapters with vendor specification labels and synthetic product rows."""

import csv
import math
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/catalog/shared"))
try:
    from vendor_tables import read_table
finally:
    sys.path.pop(0)

EO = "Edmund Optics"
TL = "Thorlabs"


def table(tmp_path, vendor, **row):
    path = tmp_path / "table.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Description", "Drawing URL", *row])
        writer.writerow(["Sample, part", "https://example.org/drawing.pdf", *row.values()])
    (line, rec, errors), = read_table(path, vendor)
    assert line == 2
    if rec:
        assert yaml.safe_load(yaml.safe_dump(rec)) == rec
    return rec, errors


def test_edmund_plano_convex(tmp_path):
    rec, errors = table(tmp_path, EO, **{
        "Stock Number": "#32-479", "Type": "Plano-Convex Lens", "Diameter (mm)": "25.00 +0.0/-0.025",
        "Center Thickness CT (mm)": "4.50 ±0.10", "Radius R1 (mm)": 38.76, "Substrate": "N-BK7",
        "Effective Focal Length EFL (mm)": "75.00 @ 587.6nm", "Wavelength Range (nm)": "350 – 2200",
        "Coating": "Uncoated", "Clear Aperture CA (mm)": 24, "Price": "$33.00",
    })
    assert not errors
    assert rec["part_number"] == "32-479" and "commercial" not in rec
    assert rec["optical"]["r2"] == math.inf
    assert rec["optical"]["wavelength_range_nm"] == [350, 2200]
    assert rec["optical"]["thickness"] == 4.5
    assert rec["nominal"] == {"efl": 75, "wavelength_nm": 587.6}
    assert rec["mechanical"] == {"diameter": 25}


def test_thorlabs_post(tmp_path):
    rec, errors = table(tmp_path, TL, **{
        "Item #": "TR30/M", "Kind": "post", "Length": "30 mm", "Diameter (inches)": ".5", "Stud Thread": "M4 x 0.7",
        "STEP URL": "https://media.thorlabs.com/file.step", "STEP Origin (mm)": "[0, 0, 0]",
        "STEP X": "1 0 0", "STEP Z": "0 1 0", "Checked": "2026-11-01", "Price (USD)": "$8.99",
    })
    assert not errors
    assert rec["mechanical"]["step"]["z"] == [0, 1, 0]
    assert rec["mechanical"]["diameter"] == 12.7
    assert rec["mechanical"]["stud_thread"] == "M4"
    assert rec["commercial"] == {"checked": "2026-11-01", "price_usd": 8.99}


def test_mount_range_and_post(tmp_path):
    rec, errors = table(tmp_path, EO, **{
        "Stock #": "34-720", "Kind": "mount", "Size of Compatible Optics (mm)": "12.5 - 12.7",
        "Centerline Height (mm)": "15", "Width (mm)": "23.5", "Thickness (mm)": "19.26",
        "Compatible Post": "8/32", "Min. Thickness of Compatible Optics (mm)": "1.9",
    })
    assert not errors
    assert rec["mechanical"]["optic_diameter_range"] == [12.5, 12.7]
    assert rec["mechanical"]["post_thread"] == "8-32"


@pytest.mark.parametrize("kind, fields", [
    ("mirror", {"Diameter (mm)": 25, "Thickness (mm)": 6, "Reflectance (%)": "99%"}),
    ("post_holder", {"Length (mm)": 50.8, "Diameter (mm)": 25.4, "Post Hole Depth (mm)": 44.45,
                     "Mounting Threads": "M6 x 1.0"}),
    ("base", {"Width (mm)": 35, "Length (mm)": 60, "Thickness (mm)": 7, "Hole From End (mm)": 30,
              "Reach Min (mm)": 18, "Reach Max (mm)": 25}),
])
def test_draft_shapes(tmp_path, kind, fields):
    rec, errors = table(tmp_path, EO, **{"Stock Number": "01-002", "Kind": kind, **fields})
    assert not errors and rec["part_number"] == "01-002"
    if kind == "mirror":
        assert rec["optical"]["reflectance"] == .99


@pytest.mark.parametrize("value", ["1 in", "0", "1 yard", "NaN", "-1", "1,500", "1..0", "25-50"])
def test_bad_values_do_not_produce_dimensions(tmp_path, value):
    rec, errors = table(tmp_path, TL, **{"Item #": "TR30/M", "Kind": "post", "Length (mm)": value, "Diameter": 1,
                                       "Checked": "2026-02-31", "Price USD": "$9.00", "STEP URL": "file:///tmp/file"})
    assert errors and not rec["mechanical"]
    assert "commercial" not in rec


def test_duplicate_rows_and_physical_lines(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text('Item #,Kind,Description\nTR30/M,post,"two\nlines"\ntr30/m,post,second\n\n../bad,post,x\n')
    rows = list(read_table(path, TL))
    assert [n for n, _, _ in rows] == [2, 4, 6]
    assert all(rec is None for _, rec, _ in rows)
    assert all("duplicate" in e[0] for _, _, e in rows[:2])


def test_fail_closed_on_bad_header_and_encoding(tmp_path):
    path = tmp_path / "table.csv"
    for data in (b"Item #,Kind,kind\n", b"Stock #,Kind\n", b"Item #,Kind\n\xff", b'Item #,Kind\n"bad'):
        path.write_bytes(data)
        (_, rec, errors), = read_table(path, TL)
        assert rec is None and errors


def test_dual_dimensions_must_agree(tmp_path):
    row = {"Stock #": "58-952", "Kind": "post", "Length (mm)": "50.80", "Length (inches)": "2.0",
           "Diameter (mm)": "12.70", "Diameter (inches)": "0.5"}
    rec, errors = table(tmp_path, EO, **row)
    assert not errors and rec["mechanical"]["length"] == 50.8
    row["Diameter (inches)"] = "0.6"
    rec, errors = table(tmp_path, EO, **row)
    assert errors and "diameter" not in rec["mechanical"]


def test_mount_contact_dimensions(tmp_path):
    rec, errors = table(tmp_path, EO, **{
        "Stock Number": "13-787", "Kind": "mount", "Optic diameter (mm)": "25.0-25.4",
        "Axis height (mm)": "25.4", "Width (mm)": "30", "Thickness (mm)": "12",
        "Shoulder X (mm)": "-5", "Shoulder aperture (mm)": "23", "Post offset (mm)": "0",
        "Ring thickness (mm)": "3", "Ring aperture (mm)": "22"})
    assert not errors
    m = rec["mechanical"]
    assert (m["shoulder_x"], m["post_offset"], m["ring_aperture"], m["ring_thickness"]) == (-5, 0, 22, 3)


@pytest.mark.parametrize("datum", ["true", "false", "unknown"])
def test_post_length_datum(tmp_path, datum):
    rec, errors = table(tmp_path, EO, **{
        "Stock Number": "58-952", "Kind": "post", "Diameter (mm)": "12.7",
        "Length (mm)": "50.8", "Length between shoulders": datum})
    if datum == "unknown":
        assert errors
    else:
        assert not errors
        assert rec["mechanical"]["length_between_shoulders"] is (datum == "true")


@pytest.mark.parametrize("vendor,identifier", [(EO, "Stock Number"), (TL, "Item #")])
def test_infinity_objective_csv(tmp_path, vendor, identifier):
    row = {identifier: "TEST", "Kind": "objective", "Maximum Diameter (mm)": 34, "Working Distance (mm)": 20,
           "Magnification": "20X", "Numerical Aperture NA": .4, "Parfocal Length (mm)": 95,
           "Tube Lens Focal Length (mm)": 200, "Conjugate": "Infinity", "Immersion": "Air"}
    rec, errors = table(tmp_path, vendor, **row)
    assert not errors
    assert rec["optical"]["focal_length"] == 10
    assert rec["optical"]["pupil_diameter"] == 8
    barrel = row | {"Shoulder to Nose (mm)": 75, "Mounting Projection (mm)": 5,
                    "Thread Diameter (mm)": 26, "External Thread": "M26 x 36 TPI"}
    placed, errors = table(tmp_path, vendor, **barrel)
    assert not errors
    assert placed["mechanical"]["length"] == 80
    assert placed["mechanical"]["shoulder_to_nose"] == 75
    assert table(tmp_path, vendor, **(barrel | {"Length (mm)": 75}))[1]
    assert table(tmp_path, vendor, **(row | {"Thread Length (mm)": 5}))[1]
    assert rec["mechanical"]["diameter"] == 34
    for change in ({"Conjugate": "finite"}, {"Immersion": "oil"}, {"NA": 1.2}, {"Focal Length (mm)": 20}):
        assert table(tmp_path, vendor, **(row | change))[1]
