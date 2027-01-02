"""Retention screening with synthetic solids and the recorded checks, without a vendor cache."""

import csv
from pathlib import Path

import pytest

from optomech.mechanics.stacks import retention_warning
from optomech.parts import catalog
from optomech.scene import _build_element

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("build123d")
    monkeypatch.syspath_prepend(ROOT / "scripts/catalog/edmund")
    import check_retention

    return check_retention


@pytest.mark.parametrize("centre, expected, overlap", [
    (0., "Full", 1.), (0.501, "Full", .999), (0.502, "Partial", .998),
    (-1.001, "Partial", .499), (-1.002, "Centre misses", .498), (1.5, "No overlap", 0.),
])
def test_tip_projection(audit, centre, expected, overlap):
    margin, projected, status = audit.coverage(-1., 1., centre, 1.)
    assert status == expected
    assert margin == pytest.approx(1 - abs(centre))
    assert projected == pytest.approx(overlap)


def test_measure_a_synthetic_tip_and_opposite_bore(audit, monkeypatch):
    bd = audit.bd
    # The screw starts 0.5 mm above the rim. On the opposite side the bore allows
    # 0.2 mm radial displacement. Separate those gaps from the axial shoulder.
    plate = bd.Cylinder(9, 6, rotation=(0, 90, 0)) - bd.Cylinder(4, 8, rotation=(0, 90, 0))
    plate -= bd.Pos(1, 0, 0) * bd.Cylinder(5.2, 4, rotation=(0, 90, 0))
    screw = bd.Pos(.25, 0, 6.5) * bd.Cylinder(.7, 2)
    shape = bd.Compound([plate, screw])
    name = "synthetic"
    monkeypatch.setitem(audit.SCREWS, name, (90, 1))
    monkeypatch.setattr(audit, "body", lambda _: shape)
    monkeypatch.setattr(catalog, "load_part", lambda _: {"mechanical": {"shoulder_x": -1}})
    _, tip, seats = audit.mount_features(name)
    assert tip == pytest.approx((.25, 1.4, 5.5))
    assert seats[0].center().X == pytest.approx(-1.)
    assert audit.opposite_gap(name, 5) == pytest.approx(.2)
    assert audit.coverage(-1., 1., tip[0], tip[1])[2] == "Full"


def test_recorded_retention_covers_set_screws_and_matches_seats():
    def read(name):
        with (ROOT / "docs/catalog/reports" / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    checks = read("edmund-retention.csv")
    step = {(r["Lens"], r["Mount STEP"]): r for r in read("edmund-step.csv")}
    pairs = [(r["Lens"], r["Mount"]) for r in read("edmund-mounts.csv")
             if "ring_thickness" not in catalog.load_part(r["Mount"])["mechanical"]]
    assert pairs and pairs == [(r["Lens"], r["Mount"]) for r in checks]
    elements = {}
    warnings = {"Full": "", "Partial": "partly", "Centre misses": "centre misses", "No overlap": "no overlap"}
    for row in checks:
        key = row["Lens"], row["Mount"]
        assert row["Lens geometry"] == step[key]["Lens geometry"]
        assert row["Intersection mm3"] == step[key]["Intersection mm3"]
        assert float(row["Seat gap mm"]) == pytest.approx(float(step[key]["Shoulder gap mm"]), abs=1e-6)
        assert "Verify travel and preload" in row["Review"]
        assert ("Incomplete tip coverage" in row["Review"]) == (row["Coverage"] != "Full")
        spec = catalog.load_part(row["Mount"])["mechanical"]
        seat = float(row["Seat X mm"])
        assert seat == pytest.approx(spec["shoulder_x"], abs=1e-4)
        assert float(row["Tip X mm"]) - seat == pytest.approx(spec["screw_from_shoulder"], abs=1e-6)
        assert float(row["Tip width mm"]) == pytest.approx(spec["screw_tip_diameter"], abs=1e-6)
        lens = row["Lens"]
        if lens not in elements:
            elements[lens] = _build_element(dict(name="L", part=lens, position=[0, 0, 0], axis=[1, 0, 0]))
        warning = retention_warning(elements[lens], spec)
        expected = warnings[row["Coverage"]]
        assert (expected in (warning or "") if expected else warning is None), key
    by_pair = {(r["Lens"], r["Mount"]): r for r in checks}
    assert by_pair["LA1951", "58-854"]["Coverage"] == "No overlap"
    assert by_pair["32-477", "KS1"]["Coverage"] == "Centre misses"
    assert by_pair["32-481", "KS1D"]["Coverage"] == "Partial"
    assert by_pair["32-994", "KS1D"]["Coverage"] == "Full"


def test_split_rim_does_not_bridge_a_bevel(audit):
    lands = [(-2., -.2), (.2, 2.)]
    margin, length, status = audit.land_coverage(lands, 0., 1.)
    assert status == "Centre misses"
    assert (margin, length) == pytest.approx((-.2, .6))
    assert audit.land_coverage(lands, 0., .2)[2] == "No overlap"
    assert audit.land_coverage(lands, .6, 1.)[2] == "Partial"
    assert audit.land_coverage(lands, 1., 1.)[2] == "Full"
