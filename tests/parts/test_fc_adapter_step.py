"""Independent FC adapter datum and lock-ring checks on locally cached vendor files."""

import math

import pytest

from optomech.parts import catalog, vendor


def body(number):
    rec = catalog.load_part(number)
    if not vendor.has_body(rec):
        pytest.skip(f"Requires cached {number} STEP")
    assert vendor.file_sha256(vendor.step_path(rec)) == rec["mechanical"]["step"]["audit"]["sha256"]
    return rec["mechanical"], vendor.load_body(rec)


@pytest.mark.parametrize("number", ["SM1FC", "SM1FCA2"])
def test_adapter_stop_and_thread_lands(number):
    bd = pytest.importorskip("build123d")
    a, plate = body(number)
    m, carrier = body("LMR1/M")
    frame, ring = sorted(carrier.solids(), key=lambda s: -s.volume)

    # The annulus at the ferrule stop is perpendicular to the ferrule even on the APC plate.
    planes = [f for f in plate.faces() if f.geom_type == bd.GeomType.PLANE]
    stop, = [f for f in planes if f.center().length < 1e-6]
    n = stop.normal_at()
    assert math.degrees(math.atan2(n.Z, n.X)) == pytest.approx(a["ferrule_angle_deg"], abs=1e-6)
    opening = min(e.radius for e in stop.edges() if e.geom_type == bd.GeomType.CIRCLE)
    assert 2 * opening == pytest.approx(a["clear_aperture"], abs=1e-6)
    assert plate.bounding_box().min.X == pytest.approx(a["body_front_x"], abs=1e-6)
    front, back = sorted(f.center().X for f in planes if f.area > 300)
    assert front == pytest.approx(a["plate_front_x"], abs=1e-6)
    assert back - front == pytest.approx(a["plate_thickness"], abs=1e-6)
    hub = max(f.radius for f in plate.faces() if f.geom_type == bd.GeomType.CYLINDER
              and abs(f.axis_of_rotation.direction.X) > .999999 and f.radius < a["diameter"]/2 - .001)
    assert 2 * hub == pytest.approx(a["connector_diameter"], abs=1e-6)

    # Verify the front and back contact lands separately from the coincident thread cylinders.
    seat = m["thread_seat_x"]
    placed = plate.translate((seat - front, 0, 0))
    lock_x = seat + (back - front)
    assert ring.bounding_box().size.X == pytest.approx(m["thread_ring_thickness"], abs=1e-6)
    lock = ring.translate((lock_x - ring.bounding_box().min.X, 0, 0))
    for solid, x, sign in ((frame, seat, 1), (lock, lock_x, -1)):
        land, = [f for f in solid.faces() if f.geom_type == bd.GeomType.PLANE and f.area > 10
                 and sign * f.normal_at().X > .999999 and abs(f.center().X - x) < 1e-6]
        assert placed.distance_to(land) < .001
        for piece in placed.solids():
            assert sum(shape.volume for shape in solid.intersect(piece) or []) < .001
