"""Recheck the disputed dimensions directly in the original STEP coordinate systems."""

import pytest

from optomech.parts import audit, catalog, vendor


def cached(number):
    rec = catalog.load_part(number)
    if not vendor.has_step(rec):
        pytest.skip(f"Needs locally cached {number} STEP")
    path = vendor.step_path(rec)
    assert vendor.file_sha256(path) == rec["mechanical"]["step"]["audit"]["sha256"]
    return rec, path


def excluded_body(number):
    rec, path = cached(number)
    assert not vendor.has_body(rec)
    return pytest.importorskip("build123d").import_step(path)


def test_lmr18_height_uses_vendor_inch_datum():
    rec = catalog.load_part("LMR18/M")
    assert rec["mechanical"]["axis_height"] == pytest.approx(.75 * 25.4)
    assert audit._dimensions(rec, .05)["status"] == "agrees"


def test_lmr18_contact_geometry():
    rec, _ = cached("LMR18/M")
    bd = pytest.importorskip("build123d")
    m = rec["mechanical"]
    body, ring = sorted(vendor.load_body(rec).solids(), key=lambda b: b.bounding_box().size.X, reverse=True)
    assert -body.bounding_box().min.Z == pytest.approx(m["axis_height"], abs=1e-6)
    assert ring.bounding_box().size.X == pytest.approx(m["ring_thickness"], abs=1e-6)
    for solid, x, sign, key in ((body, m["shoulder_x"], 1, "shoulder_aperture"),
                                (ring, ring.bounding_box().min.X, -1, "ring_aperture")):
        land, = [f for f in solid.faces() if f.geom_type == bd.GeomType.PLANE
                 and sign * f.normal_at().X > .999999 and abs(f.center().X - x) < 1e-6]
        bore = 2 * min(e.radius for e in land.edges() if e.geom_type == bd.GeomType.CIRCLE)
        assert m[key] == pytest.approx(bore, abs=1e-6)
        assert m["clear_aperture"] <= bore


@pytest.mark.parametrize("number", ["PS991", "PS992"])
def test_dove_prism_unbeveled_length(number):
    body = excluded_body(number)
    m = catalog.load_part(number)["mechanical"]
    # Extend the two largest oblique faces to the long polished plane, ignoring the bevels.
    faces = sorted(body.faces(), key=lambda f: -f.area)[:6]
    base, = [f for f in faces if f.normal_at().Y < -.999999]
    ends = []
    for face in faces:
        p, n = face.center(), face.normal_at()
        if abs(n.Z) > .7:
            ends.append(p.Z + (p.Y - base.center().Y) * n.Y / n.Z)
    assert len(ends) == 2
    length = max(ends) - min(ends)
    assert length == pytest.approx(m["step"]["audit"]["measured"]["size"][0], abs=1e-6)
    assert length - m["size"][0] == pytest.approx(.2)


def test_iris_housing_and_leaves():
    body = excluded_body("ID50/M")
    m = catalog.load_part("ID50/M")["mechanical"]
    # Only the post, adjusting lever and screw are narrower than 20 mm across file X.
    boxes = [s.bounding_box() for s in body.solids()]
    iris = [box for box in boxes if box.size.X > 20]
    assert len(iris) == 20 and len(boxes) == 23
    measured = m["step"]["audit"]["measured"]
    # The exported seam adds a few nanometres to the bounding box. Use the cylinder itself.
    bd = pytest.importorskip("build123d")
    ring = max(body.solids(), key=lambda s: s.bounding_box().size.X)
    radius = max(f.radius for f in ring.faces() if f.geom_type == bd.GeomType.CYLINDER)
    assert 2 * radius == pytest.approx(measured["diameter"], abs=1e-6)
    depth = max(b.max.Z for b in iris) - min(b.min.Z for b in iris)
    assert depth == pytest.approx(measured["thickness"], abs=1e-6)
    assert m["thickness"] - depth == pytest.approx(.391)


@pytest.mark.parametrize("number", ["CS135MU", "CS235MU", "CS505MU", "PDP90A"])
def test_detector_envelopes_only(number):
    body = excluded_body(number)
    if number == "PDP90A":
        cable, housing = sorted(body.solids(), key=lambda s: -s.volume)[:2]
        assert cable.bounding_box().size.X == pytest.approx(200)
        assert tuple(housing.bounding_box().size) == pytest.approx((30.48, 50.8, 16.51), abs=1e-6)
    else:
        assert len(body.shells()) == 69 and not body.solids()
        assert tuple(body.bounding_box().size) == pytest.approx((60.325, 47.625, 76.7342), abs=1e-6)
