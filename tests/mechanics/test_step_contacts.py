"""Check individual STEP contact lands using synthetic CAD without a vendor cache."""

from pathlib import Path

import build123d as bd
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2] / "scripts/catalog/edmund")
    import check_edmund_step

    return check_edmund_step


def cylinder(radius, start, stop):
    return bd.Pos((start + stop)/2, 0, 0) * bd.Cylinder(radius, stop - start, rotation=(0, 90, 0))


def ring(start):
    return cylinder(6, start, start + 1) - cylinder(4, start - 1, start + 2)


def test_two_rings_measure_both_faces_and_reuse_carrier(audit):
    carrier = cylinder(8, -3, 3) - cylinder(6.1, -4, 4)
    # Deliberately list the moving ring first. The rear ring supplies the fixed shoulder.
    local = bd.Compound([ring(2), carrier, ring(-3)])
    m = dict(shoulder_x=-2, ring_thickness=1, ring_aperture=8, thickness=6)
    geometry = audit.contact_geometry(local, m)
    glass = cylinder(5, -2, 1)
    pieces, shoulder, gap, excess = audit.contacts(geometry, glass, 2.1)
    assert len(pieces) == 3
    assert (shoulder, gap, excess) == pytest.approx((0, 1.1, 0.1))
    assert audit.review(shoulder, gap, excess, 0.) == "Ring gap | Ring protrusion"

    _, shoulder, gap, excess = audit.contacts(geometry, glass.translate((0.05, 0, 0)), 1.05)
    assert (shoulder, gap, excess) == pytest.approx((0.05, 0, 0))
    assert audit.review(shoulder, gap, excess, 0.) == "Shoulder gap"
    assert audit.contacts(geometry, glass, 1)[1:] == pytest.approx((0, 0, 0))


def test_radial_contact_cannot_hide_missing_shoulder_contact(audit):
    carrier = cylinder(8, -3, 3) - cylinder(5, -4, 4)
    local = bd.Compound([ring(-4), carrier])
    glass = cylinder(5, -2.9, 0)
    assert glass.distance_to(carrier) == pytest.approx(0)
    geometry = audit.contact_geometry(local, dict(shoulder_x=-3))
    _, shoulder, gap, excess = audit.contacts(geometry, glass, None)
    assert shoulder == pytest.approx(0.1)
    assert gap is excess is None
    assert audit.review(shoulder, gap, excess, 0.) == "Shoulder gap"


def test_flags_keep_failures_and_overlaps_separate(audit):
    assert audit.review(0.001, 0.001, 0.001, 0.001) == "Clear"
    assert audit.review(0., None, None, 0.002) == "Overlap"
    assert audit.review(0., None, None, None) == "Boolean failed"


def test_axial_alignment_alone_does_not_establish_contact(audit):
    geometry = audit.contact_geometry(ring(-3), dict(shoulder_x=-2))
    # Back face is exactly in the shoulder plane but fits through the clear bore.
    glass = cylinder(3.9, -2, 0)
    assert audit.contacts(geometry, glass, None)[1] == pytest.approx(0.1)


def test_step_land_span_excludes_spherical_vertex(audit, monkeypatch):
    from types import SimpleNamespace

    glass = bd.Sphere(5)
    monkeypatch.setattr(audit, "lens", lambda name: (SimpleNamespace(surfaces=[]), glass, "STEP"))
    assert audit.land_span("synthetic", 6) == pytest.approx((-4, 4))


def test_flagged_pairs_rechecked_on_measured_step_surfaces():
    import csv

    root = Path(__file__).parents[2] / "docs/catalog/reports"
    with (root / "edmund-step.csv").open() as f:
        flagged = [(r["Lens"], r["Mount STEP"]) for r in csv.DictReader(f) if r["Contact review"] != "Clear"]
    with (root / "edmund-step-reseated.csv").open() as f:
        seated = list(csv.DictReader(f))
    assert flagged == [(r["Lens"], r["Mount STEP"]) for r in seated]
    for row in seated:
        assert row["Lens geometry"] == "STEP"
        assert float(row["Intersection mm3"]) <= .001
        assert float(row["Shoulder gap mm"]) <= .001
        if row["Ring gap mm"]:
            assert float(row["Ring gap mm"]) <= .001
        protruding = row["Lens"] == "AC127-025-A" and row["Mount STEP"] in {"13-789", "13-790"}
        assert row["Contact review"] == ("Ring protrusion" if protruding else "Clear")
