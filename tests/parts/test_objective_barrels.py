"""Objective seat and nose datums independent of the ideal optical model."""

import pytest

from optomech.parts import audit, catalog, vendor

# Drawing dimensions, mm. The RMS STEP dimensions keep more digits than the PDF.
DRAWINGS = {
    # part: (mounting projection, shoulder to nose, WD, parfocal distance)
    "RMS4X": (4.5, 26.4, 18.5, 45.06),
    "RMS10X": (4.5, 34.3, 10.6, 45.06),
    "RMS20X": (4.8, 43.7, 1.2, 45.06),
    "RMS40X": (4.5, 44.3, 0.6, 45.06),
    "MY5X-822": (5, 57.5, 37.5, 95),
    "MY10X-823": (5, 64, 31, 95),
    "MY20X-824": (5, 75, 20, 95),
    "MY50X-825B": (5, 78, 17, 95),
    "46-402": (5, 57.5, 37.5, 95),
    "46-403": (5, 64.5, 30.5, 95),  # Edmund listing differs from Mitutoyo 378-823-15.
    "46-404": (5, 75, 20, 95),
    "46-405": (5, 78, 17, 95),
}


@pytest.mark.parametrize("number", DRAWINGS)
def test_drawing_datums(number):
    part = catalog.load_part(number)
    m, o = part["mechanical"], part["optical"]
    projection, barrel, wd, parfocal = DRAWINGS[number]
    assert m["thread_length"] == pytest.approx(projection, abs=0.005)
    assert m["shoulder_to_nose"] == pytest.approx(barrel, abs=0.05)
    assert m["length"] == pytest.approx(m["thread_length"] + m["shoulder_to_nose"])
    assert (o["working_distance"], o["parfocal_length"]) == (wd, parfocal)
    offset = parfocal - m["shoulder_to_nose"] - wd
    if number.startswith("RMS"):
        assert offset == pytest.approx(0.17, abs=0.03)
    else:
        assert offset == pytest.approx(0)
    if number == "46-403":
        assert "378-823-15" in m["fit_note"]
    if number.startswith("46-"):
        match = {"46-402": "MY5X-822", "46-405": "MY50X-825B"}.get(number)
        assert m.get("step_equivalent") == match
        if not match:
            return
        same = catalog.load_part(match)["mechanical"]
        for key in ("external_thread", "thread_length", "shoulder_to_nose", "barrel_profile"):
            assert m[key] == same[key]
    else:
        assert audit.recorded(part)["status"] == "agrees"
        assert audit.recorded(part)["record"] == vendor.record_digest(part)
    z, od = zip(*m["barrel_profile"])
    assert z[0] == 0 and z[-1] == m["shoulder_to_nose"]
    assert list(z) == sorted(z)
    assert max(od) == pytest.approx(m["diameter"], abs=0.005)


@pytest.mark.parametrize("number", [n for n in DRAWINGS if not n.startswith("46-")])
def test_cached_vendor_shoulder(number):
    part = catalog.load_part(number)
    path = vendor.step_path(part)
    if path is None or not path.is_file():
        pytest.skip("vendor STEP is not cached")
    bd = pytest.importorskip("build123d")
    assert vendor.file_sha256(path) == audit.recorded(part)["sha256"]
    m = part["mechanical"]
    body = vendor.load_body(part)
    box = body.bounding_box()
    seat = -m["length"] / 2 + m["thread_length"]
    assert seat - box.min.Z == pytest.approx(m["thread_length"], abs=0.0001)
    assert box.max.Z - seat == pytest.approx(m["shoulder_to_nose"], abs=0.0001)
    faces = body.faces()
    assert any(f.geom_type == bd.GeomType.CYLINDER and abs(2 * f.radius - m["thread_diameter"]) < 0.001
               and f.bounding_box().max.Z <= seat + 0.0001 for f in faces)
    # Check the actual bearing plane and outer rim, independently of the bounding box.
    assert any(f.geom_type == bd.GeomType.PLANE and f.normal_at().Z < -0.99999
               and abs(f.center().Z - seat) < 0.0001
               and any(e.geom_type == bd.GeomType.CIRCLE and abs(2 * e.radius - m["barrel_profile"][0][1]) < 0.001
                       for e in f.edges()) for f in faces)
    rim = max(2 * e.radius for e in body.edges() if e.geom_type == bd.GeomType.CIRCLE
              and abs(e.bounding_box().min.Z - box.max.Z) < 0.0001)
    assert rim == pytest.approx(m["barrel_profile"][-1][1], abs=0.001)
