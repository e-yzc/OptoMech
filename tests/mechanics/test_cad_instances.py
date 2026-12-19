"""CAD bodies each have their own identity and shape: a cage's rods, an adjustable mount's pieces, a laser box without
a table, the breadboard without its holes."""

from pathlib import Path

import pytest
import yaml
from physics_bench import TABLE

from optomech import mechanics, scene_from_dict
from optomech.mechanics import cad


def test_a_body_against_the_fourth_rod_of_a_cage_is_checked_against_that_rod():
    data = yaml.safe_load(Path("examples/cage_stack.yaml").read_text())
    # a 2 x 2 mm keep-out inside the readout cage's rod at (93, 18), the fourth it stands (rods are 4 mm across)
    data["obstacles"] = [{"name": "probe", "center": [93, 18, 75], "size": [2, 2, 10], "yaw_deg": 0}]
    scene = scene_from_dict(data)
    ids = [mechanics.instance(i) for i in cad._items(scene, False, False)]
    assert len(ids) == len(set(ids))  # every body, optics and the table included, is one of its own
    hits = cad.scene_collisions(scene, use_vendor=False)["collisions"]
    assert len(hits) == 1 and hits[0]["b"] == {"element": "readout", "role": "cage_rod", "part": None, "number": 4}
    assert hits[0]["overlap_mm3"] == pytest.approx(2 * 2 * 10, abs=0.1)  # the keep-out lies wholly inside the rod
    assert "cage rod 4 (at [93, 18] mm) of 'readout'" in hits[0]["message"]


def _carrier(mount: str, diameter: float, opening: float):
    return scene_from_dict({
        "sources": [{"name": "beam", "type": "collimated", "wavelength_nm": 800., "position": [0., 0., 75.],
                     "axis": [1., 0., 0.], "diameter": 1., "rays": 1}],
        "elements": [{"name": "glass", "type": "lens", "position": [100., 0., 75.], "axis": [1., 0., 0.],
                      "r1": ".inf", "r2": ".inf", "diameter": diameter, "clear_aperture": opening, "thickness": 4.,
                      "material": "fused silica",
                      "mount": {"optic_mount": mount, "post": "GP-25", "post_holder": "GH-40", "base": "GB-60"}}],
        "table": {"part": "GT-4560", "corner": [-112.5, -112.5]}})


@pytest.mark.parametrize("mount, diameter, opening, roles", [
    ("GXY-25", 25.4, 23., {"xy_back", "xy_foot", "xy_carriage"}),
    ("GAX-12", 12.7, 11.5, {"axial_rail", "axial_carriage"}),
])
def test_each_piece_of_an_adjustable_mount_is_its_own_box(mount, diameter, opening, roles):
    items = [i for i in cad._items(_carrier(mount, diameter, opening), False, False) if i.role in roles]
    assert {i.role for i in items} == roles
    volumes = []
    for i in items:
        s, solid = i.bounds, i.make()
        box = solid.bounding_box()
        assert tuple(box.min) == pytest.approx([c - h / 2 for c, h in zip(s.center, s.size)], abs=1e-6), i.role
        assert tuple(box.max) == pytest.approx([c + h / 2 for c, h in zip(s.center, s.size)], abs=1e-6), i.role
        bore = 3.141592653589793 * s.bore_radius ** 2 * s.size[0]  # a through bore along the axis
        assert solid.volume == pytest.approx(s.size[0] * s.size[1] * s.size[2] - bore, rel=1e-6), i.role
        volumes.append(round(solid.volume, 3))
    assert len(set(volumes)) == len(volumes)


def test_a_laser_box_without_a_table_is_a_body():
    src = {"name": "src", "type": "collimated", "position": [0, 0, 75], "yaw_deg": 0.0, "diameter": 1, "rays": 1,
           "wavelength_nm": 633, "body": {"size": [100, 40, 40]}}
    det = {"name": "det", "type": "detector", "position": [-30, 0, 75], "axis": [1, 0, 0], "diameter": 10}
    scene = scene_from_dict({"sources": [src], "elements": [det]})
    assert [s.role for s in mechanics.build(scene)["shapes"]] == ["laser"]  # no table: no stand
    hits = cad.scene_collisions(scene, use_vendor=False)["collisions"]
    assert [(h["a"]["element"], h["b"]["role"]) for h in hits] == [("det", "laser")]  # the detector 30 mm inside it


def test_a_breadboard_without_holes_is_the_model(monkeypatch):
    from optomech.parts import vendor

    monkeypatch.setattr(vendor, "has_body", lambda record: True)  # as if every vendor body were cached
    scene = scene_from_dict({"table": TABLE, "sources": [{"name": "s", "type": "collimated", "position": [0, 0, 75],
                                                          "yaw_deg": 0.0, "diameter": 1, "rays": 1, "wavelength_nm": 633}],
                             "elements": [{"name": "det", "type": "detector", "position": [100, 0, 75],
                                           "axis": [1, 0, 0], "diameter": 10}]})

    def table(holes):
        return next(i.source for i in cad._items(scene, holes, True) if i.role == "table")

    assert (table(True), table(False)) == ("vendor", "model")
