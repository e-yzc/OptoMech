"""Reproduce the disputed Thorlabs edge dimensions in a temporary measurement frame."""

from copy import deepcopy

import pytest

from optomech.parts import audit, catalog, vendor

# Span along Z between outermost straight side surfaces after the edge bevels.
SIDE_SPAN_MM = {
    "AC254-050-C": 7.179965, "AC254-080-B": 6.441441, "AC254-125-A": 5.036965, "AC254-125-B": 9.991018,
    "LK1069L1-A": 3.790735, "LK1662L1-A": 3.671722, "LK1743L1-A": 4.899228, "LK1982L1-A": 5.256454,
}


@pytest.mark.parametrize("number", SIDE_SPAN_MM)
def test_measurement_frame_is_separate_from_assembly(number):
    record = catalog.load_part(number)
    step = record["mechanical"]["step"]
    assert not {"x", "z", "origin"}.intersection(step)
    assert {"x", "z", "origin"} == set(step["audit"]["measurement_frame"])
    report = audit.audit_catalog_dimensions([number])["parts"][0]
    assert report["status"] == "differs"
    assert [c["field"] for c in report["checks"] if not c["agrees"]] == ["edge_thickness"]


@pytest.mark.parametrize("number", SIDE_SPAN_MM)
def test_cached_lens_edge_and_straight_side_span(number):
    bd = pytest.importorskip("build123d")
    record = deepcopy(catalog.load_part(number))
    if not vendor.has_step(record):
        pytest.skip(f"No cached STEP for {number}")
    step = record["mechanical"]["step"]
    stored = step["audit"]
    assert vendor.file_sha256(vendor.step_path(record)) == stored["sha256"]
    assert not vendor.has_body(record)
    step.update(stored["measurement_frame"])
    assert audit.measure_record(record)["status"] == "differs: edge_thickness"

    body = vendor.load_body(record)
    measured = stored["measured"]
    if "radii" in measured:
        # Preserve full vertex precision when extending both spheres to the nominal radius.
        radius = measured["diameter"] / 2
        spheres = [s for f in body.faces() if (s := vendor._sphere(f))]
        spheres.sort(key=lambda surface: surface[1])
        edge = vendor._at_rim(*spheres[-1], radius) - vendor._at_rim(*spheres[0], radius)
        sides = [f.bounding_box() for f in body.faces()
                 if f.geom_type == bd.GeomType.CYLINDER and abs(f.radius - radius) < 1e-5]
    else:
        # The curved face ends beside a bevel. Measure to the plane across the optical axis.
        curved, = [f.bounding_box() for f in body.faces() if f.geom_type == bd.GeomType.CYLINDER]
        planes = [f.bounding_box() for f in body.faces() if f.geom_type == bd.GeomType.PLANE]
        back, = [p for p in planes if p.size.Z < 1e-6]
        edge = back.center().Z - curved.min.Z
        sides = [p for p in planes if p.size.Y < 1e-6]
    assert edge == pytest.approx(measured["edge_thickness"], abs=1e-6)
    span = max(b.max.Z for b in sides) - min(b.min.Z for b in sides)
    assert span == pytest.approx(SIDE_SPAN_MM[number], abs=1e-6)
