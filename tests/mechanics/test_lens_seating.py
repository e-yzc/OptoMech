"""A seated lens keeps its vertices fixed while the mount and support follow its profile."""

import math

import pytest
import yaml

from optomech import geometric_trace, mechanics, scene_from_dict
from optomech.parts import catalog


def setup_scene(part, flip=False, base="58-996"):
    stack = dict(optic_mount="13-787", post="58-952", post_holder="58-972")
    if base:
        stack["base"] = base
    return dict(table=dict(part="54-638", corner=[-12.5, -12.5]),
                elements=[dict(name="L", part=part, flip=flip, axis=[1, 0, 0], position=[75, 50, 95], mount=stack)],
                sources=[dict(name="s", type="collimated", axis=[1, 0, 0], position=[0, 50, 95],
                              wavelength_nm=532, diameter=3, rays=20)])


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("part", ["32-477", "32-992", "LA1509-A"])
def test_contact_planes_and_native_placement(tmp_path, part, flip):
    data = setup_scene(part, flip)
    scene = scene_from_dict(data)
    lens = catalog.load_part(part)["optical"]
    r1, r2 = lens["r1"], lens["r2"]
    if flip:
        r1, r2 = -r2, -r1
    half = lens["thickness"] / 2

    def sag(radius, contact):
        if math.isinf(radius):
            return 0.
        return radius - math.copysign(math.sqrt(radius**2 - contact**2), radius)

    # 32-992 has a flat 0.3 mm annulus on each side.
    offset = 5 - half + sag(r1, 11.5 if r1 > 0 else 12.2)
    ring = half + sag(r2, 11 if r2 < 0 else 12.2) - offset
    path = tmp_path / "seated.yaml"
    path.write_text(yaml.safe_dump(data))
    for result in (mechanics.build(scene), geometric_trace(path)["mechanics"]):
        assembly = result["assemblies"]["L"]
        assert assembly["mount_offset_mm"] == pytest.approx(offset, abs=1e-6)
        assert assembly["ring_face_x_mm"] == pytest.approx(ring, abs=1e-6)
        assert assembly.get("post_position_mm", assembly.get("post_xy_mm")) == pytest.approx([75 + offset, 50], abs=.00051)
        assert assembly["bolt_hole_mm"] is not None
    assert tuple(scene.elements[0].position) == (75, 50, 95)


def test_direct_mount_no_longer_lands_on_hole():
    result = mechanics.build(scene_from_dict(setup_scene("32-477", base=None)))
    assert result["assemblies"]["L"]["bolt_hole_mm"] is None
    assert any("5.25 mm" in diagnostic for diagnostic in result["diagnostics"])


def test_move_only_front_ring_without_changing_template():
    bd = pytest.importorskip("build123d")
    from optomech.mechanics.cad import seated_mount

    rear = bd.Pos(-3, 0, 0) * bd.Cylinder(13, 2, rotation=(0, 90, 0))
    front = bd.Pos(3, 0, 0) * bd.Cylinder(13, 2, rotation=(0, 90, 0))
    template = bd.Compound([rear, front])
    m = dict(ring_thickness=2, ring_aperture=22)
    for face in [1.5, 0.7]:
        placed = seated_mount(template, m, face, vendor_body=True)
        assert sorted(s.bounding_box().min.X for s in placed.solids()) == pytest.approx([-4, face])
    assert front.bounding_box().min.X == pytest.approx(2)


@pytest.mark.parametrize("part", ["32-477", "32-992", "45-026"])
def test_nominal_cad_seated_without_intersection(part):
    pytest.importorskip("build123d")
    from optomech.mechanics import cad

    scene = scene_from_dict(setup_scene(part))
    solids = {b.role: b.solid for b in cad.build_bodies(scene, use_vendor=False, table_holes=False)}
    glass, mount = solids["optic"], solids["mount"]
    assert cad._overlap(glass, mount)[0] < 1e-6
    assert sum(glass.distance_to(s) < 1e-6 for s in mount.solids()) == 2


@pytest.mark.parametrize("base", ["58-995", "58-996", "58-997", "58-998"])
def test_center_tapped_base_reaches_a_real_slot(base):
    data = setup_scene("32-477", base=base)
    if base in ("58-997", "58-998"):
        data["table"] = dict(part="56-933", corner=[-12.7, -12.7])
        data["elements"][0]["mount"]["post_holder"] = "58-978"
        data["elements"][0]["position"][2] = 100
    assembly = mechanics.build(scene_from_dict(data))["assemblies"]["L"]
    m = catalog.load_part(base)["mechanical"]
    distance = math.dist(assembly["bolt_hole_mm"], assembly["post_position_mm"])
    assert assembly["reachable"]
    assert m["reach_min"] <= distance <= m["reach_max"]


def test_contact_scan_matches_current_seats():
    import csv
    from pathlib import Path

    from optomech.mechanics.stacks import _mount_offsets, holders, lens_contacts
    from optomech.scene import _build_element

    docs = Path(__file__).resolve().parents[2] / "docs/catalog/reports"
    with (docs / "edmund-mounts.csv").open() as f:
        pairs = [(r["Lens"], r["Mount"]) for r in csv.DictReader(f)]
    with (docs / "edmund-step.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert pairs and pairs == [(r["Lens"], r["Mount STEP"]) for r in checks]
    elements = {}
    for row in checks:
        pn, mount = row["Lens"], row["Mount STEP"]
        if pn not in elements:
            el = _build_element(dict(name="L", part=pn, axis=[1, 0, 0], position=[0, 0, 75]))
            elements[pn] = el, holders(el)
        el, candidates = elements[pn]
        assert mount in candidates
        m = catalog.load_part(mount)["mechanical"]
        offset, post = _mount_offsets(el, m)
        assert float(row["Body offset mm"]) == pytest.approx(offset, abs=1e-6)
        assert float(row["Post offset mm"]) == pytest.approx(post, abs=1e-6)
        if "ring_thickness" in m:
            assert float(row["Ring face x mm"]) == pytest.approx(lens_contacts(el, m)[1] - offset, abs=1e-6)
            assert row["Ring gap mm"]
        else:
            assert not row["Ring gap mm"]
        # STEP glass can differ from the rounded optical prescription. Preserve every nonconformance.
        flags = []
        for field, label in (("Shoulder gap mm", "Shoulder gap"), ("Ring gap mm", "Ring gap"),
                             ("Intersection mm3", "Overlap"), ("Ring protrusion mm", "Ring protrusion")):
            if float(row[field] or 0) > .001:
                flags.append(label)
        assert row["Contact review"] == (" | ".join(flags) or "Clear"), (pn, mount)
        assert row["Intersection mm3"] and row["Shoulder gap mm"]
        assert row["Lens geometry"] == ("STEP" if "origin" in catalog.load_part(pn)["mechanical"].get("step", {})
                                        else "Prescription")
    assert any(r["Contact review"] == "Overlap" and r["Lens"] == "LA1027" for r in checks)



@pytest.mark.parametrize(("lens", "mount", "warning"), [
    ("LA1951", "58-851", "no overlap"),
    ("32-477", "KS1", "centre misses"),
    ("32-481", "KS1D", "partly covers"),
    ("AC127-025-A", "13-789", "projects beyond"),
])
def test_retention_warning_on_explicit_mount_and_selection(tmp_path, lens, mount, warning):
    from optomech.mechanics.selection import suggest_mounts

    data = setup_scene(lens)
    stack = data["elements"][0]["mount"]
    stack["optic_mount"] = mount
    scene = scene_from_dict(data)
    assert any(warning in d for d in mechanics.build(scene)["diagnostics"])
    suggestion = suggest_mounts(scene, ["L"], locks={"L": stack})["items"][0]
    assert any(warning in d for d in suggestion["warnings"])
    path = tmp_path / "retention.yaml"
    path.write_text(yaml.safe_dump(data))
    assert any(warning in d for d in geometric_trace(path)["diagnostics"])
