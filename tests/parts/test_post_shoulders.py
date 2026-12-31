"""A stock post's seated length includes the full-width collar, but excludes both studs."""

import pytest

from optomech.parts import catalog, vendor


def test_post_with_removable_collar(monkeypatch):
    bd = pytest.importorskip("build123d")
    barrel = bd.Pos(0, 0, 25) * bd.Cylinder(6.35, 50)
    collar = bd.Pos(0, 0, 53) * bd.Cylinder(6.35, 6)
    bottom_stud = bd.Pos(0, 0, -2) * bd.Cylinder(3, 4)
    top_stud = bd.Pos(0, 0, 58.5) * bd.Cylinder(2, 5)
    body = bd.Compound(children=[barrel, collar, bottom_stud, top_stud])
    monkeypatch.setattr(vendor, "load_body", lambda record: body)
    assert vendor.measure({"kind": "post", "mechanical": {}})["length"] == pytest.approx(50)
    result = vendor.measure({"kind": "post", "mechanical": {"length_between_shoulders": True, "length": 99}})
    assert result == pytest.approx({"length": 56, "diameter": 12.7})


def test_absent_shoulders_do_not_give_a_false_pass():
    bd = pytest.importorskip("build123d")
    with pytest.raises(catalog.CatalogError, match="both post shoulders"):
        vendor._post_shoulders(bd.Sphere(6.35), 12.7)
