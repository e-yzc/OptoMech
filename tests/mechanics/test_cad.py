"""CAD solids: closed-form volumes, STEP export, solid collisions and the box shortlist that leads to them."""

import math
from collections import Counter
from pathlib import Path

import pytest
from physics_bench import CHIEF_ONLY, CYL_R, CYL_T, STACK, TABLE, boxed, cylinder_lens, det, lens, mirror, mounted_scene

from optomech import load_scene, scene_from_dict, summarize, trace


def test_tilted_mount_plates_are_cut_from_the_body():
    from optomech.mechanics.cad import build_bodies

    scene = mounted_scene([mirror(3.0)])
    plates = {b.piece: b.solid for b in build_bodies(scene, use_vendor=False) if b.role == "mount"}
    # The +x end receives the 25.4 mm optic for 7 mm. The remaining
    # 1.4 mm of the front plate and the back plate have a 24 mm opening.
    section = 49.9 ** 2 - math.pi * 12 ** 2
    seat = 49.9 ** 2 - math.pi * 12.7 ** 2
    assert plates["front"].volume == pytest.approx(7 * seat + 1.4 * section, rel=1e-6)
    assert plates["back"].volume == pytest.approx(12.7 * section, rel=1e-6)
    # the back plate stays upright: the body's front face is 1 mm in front of the mirror (x = 99) and the back plate
    # starts 8.4 mm behind it, at x = 107.4; the front plate's box leans 3 deg over its 49.9 mm height
    assert plates["back"].bounding_box().min.X == pytest.approx(107.4, abs=1e-6)
    bb = plates["front"].bounding_box()
    assert bb.max.X - bb.min.X == pytest.approx(8.4 * math.cos(math.radians(3)) + 49.9 * math.sin(math.radians(3)), abs=1e-3)


# ---------------------------------------------------------------- solid bodies


def test_lens_solid_volume_matches_closed_form():
    from optomech.mechanics.cad import optic_solid

    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "position": [0, 0, 0], "wavelength_nm": 633}],
                             "elements": [{"name": "L", "part": "LA1131", "position": [50, 0, 0], "axis": [1, 2, 0.5]}]})
    R, a, tc = 25.75, 12.7, 5.34
    h = R - math.sqrt(R * R - a * a)  # cylinder of the edge thickness plus a spherical cap
    assert optic_solid(scene.elements[0]).volume == pytest.approx(math.pi * a * a * (tc - h) + math.pi * h * h * (3 * R - h) / 3, rel=1e-6)


def test_step_export_names_every_body(tmp_path):
    import build123d as bd

    from optomech.mechanics.cad import export_step

    out = export_step(mounted_scene([lens("A", 50), mirror()]), tmp_path / "bench.step", table_holes=False, use_vendor=False)
    names = [b["name"] for b in out["bodies"]]
    assert names == ["A LA1509", "M BB1-E02", "A base BA1S/M", "A post holder PH30/M", "A post TR30/M", "A optic mount LMR1/M",
                     "M base BA1S/M", "M post holder PH30/M", "M post TR30/M", "M optic mount KM100", "MB4560/M"]
    assert out["collisions"] == []
    # the post is a plain cylinder; the breadboard without holes is a plain slab
    volumes = {b["name"]: b["volume_mm3"] for b in out["bodies"]}
    assert volumes["A post TR30/M"] == pytest.approx(math.pi * 6.35**2 * 30, abs=0.1)
    assert volumes["MB4560/M"] == pytest.approx(450 * 600 * 12.7, abs=0.1)
    assert len(bd.import_step(tmp_path / "bench.step").solids()) == len(names)


def test_beam_expander_step_matches_parts_list(tmp_path):
    """Account for the four extra bodies in the parts list tutorial."""
    import build123d as bd

    from optomech.mechanics import parts_list
    from optomech.mechanics.cad import export_step

    scene = load_scene(str(Path(__file__).parents[2] / "examples/beam_expander.yaml"))
    bom = parts_list(scene)
    assert bom["total_parts"] == 31
    path = tmp_path / "beam_expander.step"
    report = export_step(scene, path, table_holes=False, use_vendor=False)
    names = [body["name"] for body in report["bodies"]]
    assert len(names) == len(bd.import_step(path).solids()) == 35
    # Each camera has a sensor and housing. The source and its stand are placeholders.
    for camera in ("cam_transmitted", "cam_reflected"):
        names.remove(f"{camera} camera body CS165MU/M")
    names.remove("HeNe laser box")
    names.remove("HeNe laser stand")
    quantities = {item["part_number"]: item["quantity"] for item in bom["items"]}
    assert Counter(name.split()[-1] for name in names) == quantities


def test_solid_collisions_report_overlap_volume():
    from optomech.mechanics.cad import build_bodies, collisions

    hits = collisions(build_bodies(mounted_scene([lens("A", 50), lens("B", 58)]), table_holes=False, use_vendor=False))
    pairs = {(h["a"]["role"], h["b"]["role"]) for h in hits}
    assert ("post_holder", "post_holder") in pairs and all({h["a"]["element"], h["b"]["element"]} == {"A", "B"} for h in hits)
    # the posts are 12.7 mm wide and 8 mm apart: the overlap is a lens-shaped prism as tall as the shorter shared length
    post = next(h for h in hits if (h["a"]["role"], h["b"]["role"]) == ("post", "post"))
    r, d = 6.35, 8.0
    lens_area = 2 * r * r * math.acos(d / (2 * r)) - d / 2 * math.sqrt(4 * r * r - d * d)
    assert post["overlap_mm3"] == pytest.approx(lens_area * 30, rel=1e-3)
    assert "overlap by" in post["message"] and "'A'" in post["message"] and "'B'" in post["message"]


def test_laser_box_is_a_solid_in_the_assembly():
    from optomech.mechanics.cad import build_bodies, collisions

    scene, _ = boxed([lens("L", 20.0)])
    bodies = build_bodies(scene, table_holes=False, use_vendor=False)
    box = next(b for b in bodies if b.role == "laser")
    assert box.solid.volume == pytest.approx(100 * 40 * 40) and box.part is None
    # the lens mount stack at x = 20 stands clear of a box that ends at x = 0
    assert not [h for h in collisions(bodies) if "src" in (h["a"]["element"], h["b"]["element"])]
    scene, _ = boxed([lens("L", -30.0)])
    hits = collisions(build_bodies(scene, table_holes=False, use_vendor=False))
    assert any({h["a"]["role"], h["b"]["role"]} & {"laser", "stand"} for h in hits)


def test_a_pitched_laser_box_is_a_turned_solid():
    from optomech.mechanics.cad import build_bodies

    src = {"name": "src", "type": "collimated", "position": [0, 0, 75], "yaw_deg": 90.0, "pitch_deg": 3.0,
           "diameter": 1, "wavelength_nm": 633, "body": {"size": [100, 40, 40]}}
    scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": [det(300)]})
    box = next(b for b in build_bodies(scene, table_holes=False, use_vendor=False) if b.role == "laser")
    assert box.solid.volume == pytest.approx(100 * 40 * 40)
    bb = box.solid.bounding_box()
    p = math.radians(3.0)  # along y: 100 mm long and 40 mm tall, raised 3 deg towards +y
    assert bb.max.Y == pytest.approx(20 * math.sin(p), abs=1e-6) and bb.min.Y == pytest.approx(-100 * math.cos(p) - 20 * math.sin(p), abs=1e-6)
    assert bb.max.Z == pytest.approx(75 + 20 * math.cos(p), abs=1e-6) and bb.size.X == pytest.approx(40, abs=1e-6)


def test_a_part_that_needs_a_scene_setting_has_a_model():
    """A grating, wave plate, polarizer or iris alone has no order, axis or opening: its model takes a neutral one."""
    from optomech.mechanics.cad import model_body
    from optomech.parts import catalog

    # (part, the model's extent along its axis): a reflecting grating lies behind its ruled face, the others in front
    for pn, z in (("GGR12-1200V", (-6.0, 0.0)), ("GWMH25-633", (0.0, 3.0)), ("GGL10", (0.0, 22.0)), ("GID12", (0.0, 4.5))):
        record = catalog.load_part(pn)
        body, d = model_body(record), record["mechanical"]["diameter"]
        box = body.bounding_box()
        assert (box.size.X, box.size.Y) == pytest.approx((d, d), abs=1e-6), pn
        assert (box.min.Z, box.max.Z) == pytest.approx(z, abs=1e-6), pn
    # the iris stands fully open: the 9 mm hole of its range is cut from the 12.7 mm disc (outlines are polygons)
    assert body.volume == pytest.approx(math.pi / 4 * (12.7 ** 2 - 9.0 ** 2) * 4.5, rel=5e-3)


def test_new_part_models_have_the_recorded_sizes():
    from optomech.mechanics.cad import model_body
    from optomech.parts import catalog

    # Nominal M6 sweep, open at one end on BA1S/M, plus the holder hole.
    for pn, length, width, height, travel, caps in (("BA1S/M", 58.4, 25, 10, 27.9, .5),
                                                   ("GB-60", 60, 24, 8, 24, 1)):
        base = model_body(catalog.load_part(pn))
        assert base.volume == pytest.approx(height * (length*width - 6*travel - (1+caps)*9*math.pi))
    holder = model_body(catalog.load_part("PH30/M"))
    assert holder.volume == pytest.approx(math.pi*(30*12.5**2 - 23.9*6.4**2))

    def extent(pn):
        box = model_body(catalog.load_part(pn)).bounding_box()
        return tuple(box.min), tuple(box.max)

    lo, hi = extent("CS165MU/M")  # x along the light from the sensor plane, z up from the sensor centre
    assert lo == pytest.approx((-1.54 - 14.99 / 2, -43.68 / 2, -23.62)) and hi[2] == pytest.approx(47.24 - 23.62)
    lo, hi = extent("BSH1/M")
    assert lo[2] == pytest.approx(-19.05) and hi[2] == pytest.approx(-19.05 + 8.26)
    lo, hi = extent("AE4M6M")
    assert (lo[2], hi[2]) == pytest.approx((0.0, 10.0))



# ---------------------------------------------------------------- one collision check


def test_report_and_export_share_the_collision_check(tmp_path):
    from unittest.mock import patch

    from optomech.mechanics import cad, cad_assembly

    scene = mounted_scene([lens("A", 50), lens("B", 58)])
    report = summarize(scene, trace(scene), use_vendor=False)
    # Collision checks during export reuse the two lens bodies already built for STEP.
    with patch.object(cad_assembly, "optic_solid", wraps=cad.optic_solid) as make:
        exported = cad.export_step(scene, tmp_path / "bench.step", table_holes=False, use_vendor=False)
    assert make.call_count == 2
    assert report["collisions"] == exported["collisions"] == cad.scene_collisions(scene, use_vendor=False)["collisions"]
    assert any("overlap by" in d and "'A'" in d and "'B'" in d for d in report["diagnostics"])  # and it says so
    post = next(c for c in report["collisions"] if (c["a"]["role"], c["b"]["role"]) == ("post", "post"))
    # two 12.7 mm posts 8 mm apart share a region 12.7 - 8 = 4.7 mm deep
    assert post["depth_mm"] == pytest.approx(4.7, abs=0.01) and "about 4.7 mm deep" in post["message"]
    assert report["mechanics"]["collision_bodies"] == {"mode": "cad", "vendor": 0, "modelled": 8, "modelled_parts": ["BA1S/M", "LMR1/M", "PH30/M", "TR30/M"]}


def test_a_roomy_layout_builds_no_solids():
    from optomech.mechanics.cad import scene_collisions

    built = {}
    out = scene_collisions(mounted_scene([lens("A", 0), lens("B", 250), mirror()]), use_vendor=False, solids=built)
    assert out["collisions"] == [] and built == {}  # the boxes around the bodies already rule every pair out


@pytest.mark.parametrize("profile", [
    {"type": "mirror", "asphere": [0.003]},
    {"type": "lens", "r1": 0, "r2": 0, "asphere2": [0.003], "material": 1.5},
])
def test_the_collision_check_reaches_a_raised_aspheric_rim(profile):
    from optomech.mechanics.cad import scene_collisions

    # At r = 9.1 to 10 the sag is 20.57 to 30 mm. The box at x = 17 to 19 lies entirely in the glass,
    # beyond the radius plus the vertex thickness (13 mm).
    scene = scene_from_dict({
        "sources": [CHIEF_ONLY],
        "elements": [{**profile, "name": "optic", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "diameter": 20, "thickness": 3}],
        "obstacles": [{"name": "block", "center": [18, 9.5, 0], "size": [2, 0.8, 2]}]})
    [hit] = scene_collisions(scene, use_vendor=False)["collisions"]
    assert hit["overlap_mm3"] == pytest.approx(2 * 0.8 * 2)


@pytest.mark.parametrize("profile, x", [({}, 0), ({"asphere2": [0.02]}, 55)])
def test_cylindrical_glass_extends_beyond_its_clear_aperture(profile, x):
    from optomech.mechanics.cad import scene_collisions

    # The glass reaches 10 mm off axis, even though only 6 mm is clear. At y >= 7.5 the aspheric face
    # extends at least 63 mm beyond its vertex, so cutting the outline must preserve the raised rim.
    scene = scene_from_dict({
        "sources": [CHIEF_ONLY],
        "elements": [{"type": "lens", "name": "lens", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "diameter": 20, "clear_aperture": 12, "thickness": 4, "r1": 0, "r2": 0,
                      "material": 1.5, "cylinder_deg": 0, **profile}],
        "obstacles": [{"name": "block", "center": [x, 8, 0], "size": [2, 1, 2]}]})
    [hit] = scene_collisions(scene, use_vendor=False)["collisions"]
    assert hit["overlap_mm3"] == pytest.approx(4)


def test_boxes_only_shortlist_and_solids_decide():
    from optomech.mechanics.cad import scene_collisions

    # The boxes around these two lens mounts overlap at a corner, but one is a ring and the other its stem:
    # as solids they clear each other.
    built = {}
    low = lens("low", 50, z=75.0)
    high = lens("high", 50, y=27.0, z=101.0, post="TR50/M")
    out = scene_collisions(mounted_scene([low, high]), use_vendor=False, solids=built)
    assert ("low", "mount", None) in built and ("high", "mount", None) in built  # (element, role, plate)
    assert not [c for c in out["collisions"] if (c["a"]["role"], c["b"]["role"]) == ("mount", "mount")]


# ---------------------------------------------------------------- collisions within an element and with the table


def test_mount_below_the_table_top_collides_with_the_breadboard():
    from optomech.mechanics.cad import scene_collisions
    from optomech.parts.catalog import load_part

    z = 15.0
    axis_height = load_part(STACK["optic_mount"])["mechanical"]["axis_height"]
    scene = mounted_scene([lens("L", 50, z=z)])
    hits = [h for h in scene_collisions(scene, use_vendor=False)["collisions"]
            if h["b"]["role"] == "table" and h["a"]["role"] == "mount"]
    assert len(hits) == 1 and hits[0]["depth_mm"] == pytest.approx(axis_height - z, abs=0.01)
    assert "into the breadboard" in hits[0]["message"]
    # a correctly mounted lens only stands on the table
    assert scene_collisions(mounted_scene([lens("L", 50)]), use_vendor=False)["collisions"] == []


def test_parts_of_one_element_are_checked_unless_made_to_touch():
    from types import SimpleNamespace as N

    from optomech.mechanics.cad import _checked

    def pair(r1, r2, same=True):
        return _checked(N(owner="L", role=r1), N(owner="L" if same else "M", role=r2))

    for mated in [("optic", "mount"), ("post", "mount"), ("post", "post_holder"), ("post_holder", "base"), ("adapter", "post"),
                  ("optic", "camera"), ("post", "camera"), ("laser", "stand"), ("mount", "mount")]:
        assert not pair(*mated) and not pair(*reversed(mated))
    for clash in [("mount", "post_holder"), ("optic", "post_holder"), ("mount", "base"), ("optic", "post")]:
        assert pair(*clash)
        assert pair(*reversed(clash))
    assert pair("optic", "mount", same=False) and pair("adapter", "post", same=False)


def test_collision_check_never_mixes_vendor_bodies_and_models(monkeypatch):
    from optomech.mechanics import cad
    from optomech.parts import catalog, vendor

    scene = mounted_scene([lens("A", 50)])
    # The default checks against the models: the same verdict whatever this machine has cached.
    monkeypatch.setattr(vendor, "has_body", lambda record: True)
    assert summarize(scene, trace(scene))["mechanics"]["collision_bodies"]["vendor"] == 0
    # Asked for vendor bodies with some not cached, it refuses and names them.
    monkeypatch.setattr(vendor, "has_body", lambda record: record["part_number"] != STACK["post"])
    with pytest.raises(catalog.CatalogError, match=STACK["post"].replace("/", ".")):
        cad.scene_collisions(scene, use_vendor=True, strict=True)


def test_cylindrical_lens_solid_volume_matches_closed_form():
    from optomech.mechanics.cad import optic_solid

    a, b = 3.0, 5.0  # half the 6 x 10 mm outline: across the curve, along the cylinder
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [cylinder_lens(30.0, size=[2 * a, 2 * b])]})
    h = CYL_R - math.sqrt(CYL_R ** 2 - a * a)  # the profile: a rectangle of the edge thickness plus a circular segment
    segment = CYL_R ** 2 * math.acos((CYL_R - h) / CYL_R) - (CYL_R - h) * math.sqrt(2 * CYL_R * h - h * h)
    assert optic_solid(scene.elements[0]).volume == pytest.approx(2 * b * (2 * a * (CYL_T - h) + segment), rel=1e-6)


def test_collision_backend_is_visible_when_box_and_solid_checks_disagree(monkeypatch):
    from optomech.mechanics import cad

    # Circular faces 8 mm apart along both transverse axes clear each other by sqrt(128) - 10 mm.
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [
        dict(det(5), type="monitor", name="m"), det(10, diameter=10),
        dict(det(10, name="other", diameter=10), position=[10, 8, 8])]})
    result = trace(scene)
    solid = summarize(scene, result)
    assert solid["mechanics"]["unmounted"] == ["det", "other"]
    assert solid["mechanics"]["collision_bodies"]["mode"] == "cad" and not solid["collisions"]

    def no_kernel(*args, **kw):
        raise ModuleNotFoundError(name="build123d")

    monkeypatch.setattr(cad, "scene_collisions", no_kernel)
    approximate = summarize(scene, result)
    bodies = approximate["mechanics"]["collision_bodies"]
    assert bodies["mode"] == "primitives" and bodies["note"] in approximate["diagnostics"]
    assert approximate["collisions"] == summarize(scene, result, collisions="primitives")["collisions"]
    assert len(approximate["collisions"]) == 1
    with pytest.raises(ModuleNotFoundError):
        summarize(scene, result, use_vendor=True)
