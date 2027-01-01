"""Dry fit from carrier face to objective shoulder, with the supplied retaining ring removed."""
import pytest

from optomech.mechanics.objective_cad import model_body
from optomech.parts import audit, catalog, vendor

RMS = ("RMS4X", "RMS10X", "RMS20X", "RMS40X")
MITUTOYO = ("MY5X-822", "MY10X-823", "MY20X-824", "MY50X-825B")
SEATS = {"SM1A3": (-4.064, 1.016), "SM1A27": (5.08, 11.049), "19-398": (5.08, 13.08)}


@pytest.mark.parametrize("name", SEATS)
def test_seating_depth(name):
    record = catalog.load_part(name)
    assert audit.recorded(record)["status"] == "agrees"
    carrier = catalog.load_part("LMR1/M")["mechanical"]
    a = record["mechanical"]
    assert a["external_thread"] == carrier["internal_thread"]
    seat, shoulder = SEATS[name]
    assert seat == carrier["thread_seat_x" if a["carrier_seat"] == "internal" else "thread_front_x"]
    assert seat + a["body_front_z"] >= carrier["thread_seat_x"]
    assert seat + a["shoulder_to_seat"] == pytest.approx(shoulder)
    for part in (MITUTOYO + ("46-402", "46-403", "46-404", "46-405") if name == "SM1A27" else RMS):
        m = catalog.load_part(part)["mechanical"]
        assert a["internal_thread"] == m["external_thread"]
        assert a["thread_diameter"] == m["thread_diameter"]
        assert a["thread_depth"] >= m["thread_length"]


@pytest.mark.parametrize("name", (*SEATS, *RMS, *MITUTOYO, "46-402", "46-403", "46-404", "46-405"))
def test_simplified_body(name):
    pytest.importorskip("build123d")
    record = catalog.load_part(name)
    body = model_body(record)
    m = record["mechanical"]
    box = body.bounding_box()
    assert body.is_valid
    assert box.min.Z == pytest.approx(m.get("body_front_z", -m["length"]/2), abs=1e-6)
    assert box.size.Z == pytest.approx(m["length"])
    assert box.size.X == pytest.approx(m["diameter"], abs=.01)
    if name in SEATS:
        assert not body.is_inside((0, 0, box.center().Z))
    else:
        assert body.is_inside((0, 0, box.center().Z))
        assert not body.is_inside(((m["diameter"] + m["thread_diameter"])/4, 0, box.min.Z + 1))


def _cached(name):
    record = catalog.load_part(name)
    if not vendor.has_body(record):
        pytest.skip(f"local STEP required for {name}")
    return vendor.load_body(record)


def _plane(body, z, sign):
    import build123d as bd

    return max((face for face in body.faces() if face.geom_type == bd.GeomType.PLANE
                and sign * face.normal_at().Z > .99999 and abs(face.center().Z - z) < .001),
               key=lambda face: face.area)


@pytest.mark.parametrize("name", SEATS)
def test_carrier_step_contact(name):
    bd = pytest.importorskip("build123d")
    seat, _ = SEATS[name]
    carrier = max(_cached("LMR1/M").solids(), key=lambda s: s.volume).rotate(bd.Axis.Y, -90)
    adapter = _cached(name).translate((0, 0, seat))
    assert _plane(carrier, seat, 1).distance_to(_plane(adapter, seat, -1)) < .001


@pytest.mark.parametrize("name,part", [(a, p) for a in SEATS for p in (MITUTOYO if a == "SM1A27" else RMS)])
def test_objective_step_contact(name, part):
    pytest.importorskip("build123d")
    seat, shoulder = SEATS[name]
    m = catalog.load_part(part)["mechanical"]
    adapter = _cached(name).translate((0, 0, seat))
    center = shoulder + m["length"]/2 - m["thread_length"]
    barrel = _cached(part).translate((0, 0, center))
    assert _plane(adapter, shoulder, 1).distance_to(_plane(barrel, shoulder, -1)) < .001


@pytest.mark.parametrize("pn", ["13-787", "13-788"])
@pytest.mark.parametrize("name,volume", [("SM1A3", 40.488), ("SM1A27", 22.713), ("19-398", 68.510)])
def test_edmund_sm1_seats(pn, name, volume):
    bd = pytest.importorskip("build123d")
    m = catalog.load_part(pn)["mechanical"]
    carrier = max(_cached(pn).solids(), key=lambda s: s.volume).rotate(bd.Axis.Y, -90)
    seat = m["thread_seat_x" if name == "SM1A3" else "thread_front_x"]
    adapter = _cached(name).translate((0, 0, seat))
    assert _plane(carrier, seat, 1).distance_to(_plane(adapter, seat, -1)) < .001
    # Only the modeled male/female thread envelopes overlap.
    common = carrier & adapter
    assert sum(s.volume for s in common.solids()) == pytest.approx(volume, abs=.01)
    bounds = common.bounding_box()
    assert -4.001 <= bounds.min.Z < bounds.max.Z <= 6.001
