"""Measure the clocked, unloaded ferrule fit separately from the cable route."""

import math

import pytest

from optomech.parts import audit, catalog, vendor


@pytest.mark.parametrize("pn", ["P1-780A-FC-1", "P3-780A-FC-1"])
def test_patch_cable_matches_780hp(pn):
    rec = catalog.load_part(pn, "fiber_cable")
    opt = rec["optical"]
    assert opt["fiber"] == "780HP"
    assert opt["wavelength_range_nm"] == catalog.load_part(opt["fiber"])["optical"]["wavelength_range_nm"]
    assert audit._dimensions(rec, .05)["status"] == "agrees"


def cached(rec):
    if not vendor.has_body(rec):
        pytest.skip(f"Needs cached {rec['part_number']} STEP")
    assert vendor.file_sha256(vendor.step_path(rec)) == rec["mechanical"]["step"]["audit"]["sha256"]
    return vendor.load_body(rec)


@pytest.mark.parametrize(("pn", "adapter", "gap", "key_side"), [
    ("P1-780A-FC-1", "SM1FC", .4572, 1),
    ("P3-780A-FC-1", "SM1FCA2", .3102, -1),
])
def test_keyed_ferrule_against_adapter(pn, adapter, gap, key_side):
    bd = pytest.importorskip("build123d")
    rec, mount = catalog.load_part(pn), catalog.load_part(adapter)
    m = rec["mechanical"]
    cable = cached(rec)
    jacket = max(cable.solids(), key=lambda s: s.bounding_box().size.X)
    radii = [f.radius for f in jacket.faces() if f.geom_type == bd.GeomType.CYLINDER]
    assert radii and all(2 * r == pytest.approx(m["jacket_diameter"], abs=1e-6) for r in radii)
    # Work in ferrule coordinates with the reference stop centred at zero.
    socket = cached(mount).rotate(bd.Axis.Y, mount["mechanical"]["ferrule_angle_deg"])
    annulus, = [f for f in socket.faces() if f.geom_type == bd.GeomType.PLANE and f.center().length < 1e-6]
    plug = min(cable.solids(), key=lambda s: s.bounding_box().min.X)
    face, = [f for f in plug.faces() if f.geom_type == bd.GeomType.PLANE and f.bounding_box().max.X < .2]
    normal = face.normal_at()
    assert abs(face.center().dot(normal)) < 1e-6
    assert math.degrees(math.atan2(-normal.Z, -normal.X)) == pytest.approx(rec["optical"]["polish_angle_deg"])
    key_faces = [f for f in plug.faces() if f.geom_type == bd.GeomType.PLANE
                 and abs(f.normal_at().X) > .999999 and key_side*f.center().Y > 3 and 5 < f.center().X < 7]
    assert len(key_faces) == 2
    assert all(f.bounding_box().size.Z == pytest.approx(m["key_width_step"], abs=1e-6) for f in key_faces)

    seated = plug.translate((m["tip_from_stop"], 0, 0))
    assert seated.distance_to(annulus) < 1e-6
    # Residual distance between parallel connector shoulders at first ferrule contact.
    shoulder, = [f for f in seated.faces() if f.geom_type == bd.GeomType.PLANE
                 and f.normal_at().X < -.999999 and 3.8 < f.center().X < 4.2]
    seat, = [f for f in socket.faces() if f.geom_type == bd.GeomType.PLANE
             and f.normal_at().X > .999999 and 3.5 < f.center().X < 3.7]
    assert shoulder.center().X - seat.center().X == pytest.approx(gap, abs=1e-6)
    shared = [s for solid in socket.solids() for s in seated.intersect(solid) or [] if s.volume > 1e-9]
    if adapter == "SM1FC":
        assert not shared
    else:
        # Locate both 1 µm interferences at the key. A small volume alone cannot establish fit.
        assert len(shared) == 2
        assert sorted(round(s.bounding_box().center().Z, 4) for s in shared) == pytest.approx([-1.0155, 1.0155])
        for s in shared:
            box = s.bounding_box()
            assert box.max.Y < -2.8 and box.size.Z == pytest.approx(.001, abs=1e-6)
