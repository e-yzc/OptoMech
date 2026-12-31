"""STEP lens measurement with a flat rim and tolerance-padded plane bounds."""

import math
from types import SimpleNamespace

import pytest


def test_flat_annulus_does_not_replace_the_axial_thickness(monkeypatch):
    bd = pytest.importorskip("build123d")
    from optomech.parts import catalog, vendor

    # Concave face with a 0.3 mm flat annulus. A missed plane would substitute the
    # entire axial extent (edge thickness) for the distance between the vertices.
    radius, rho, thickness = 50.0, 12.5, 3.5
    cut = rho - 0.3

    def sag(r):
        return math.sqrt(radius**2 - r**2) - radius - thickness / 2

    arc = bd.ThreePointArc((0, 0, sag(0)), (cut / 2, 0, sag(cut / 2)), (cut, 0, sag(cut)))
    rest = bd.Polyline((cut, 0, sag(cut)), (rho, 0, sag(cut)), (rho, 0, thickness / 2),
                       (0, 0, thickness / 2), (0, 0, sag(0)))
    body = bd.revolve(bd.make_face([arc, rest]), bd.Axis.Z)
    monkeypatch.setattr(vendor, "load_body", lambda record: body)
    original = bd.Face.bounding_box

    def padded(face, *args, **kwargs):
        box = original(face, *args, **kwargs)
        if face.geom_type != bd.GeomType.PLANE:
            return box
        # Reproduce the padding on imported STEP planes independently of the CAD version.
        dz = bd.Vector(0, 0, 3e-7)
        return SimpleNamespace(min=box.min - dz, max=box.max + dz, center=box.center)

    monkeypatch.setattr(bd.Face, "bounding_box", padded)
    measured = vendor.measure(catalog.load_part("LC1715"))
    assert measured["thickness"] == pytest.approx(thickness, abs=1e-6)
    assert measured["edge_with_bevels"] == pytest.approx(thickness / 2 - sag(cut), abs=1e-6)
    assert measured["r1"] == pytest.approx(-radius)
    assert math.isinf(measured["r2"])
