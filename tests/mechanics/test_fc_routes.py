"""FC cable geometry follows the keyed ferrule, independently of the optical beam."""

import math

import pytest

from optomech import mechanics, scene_from_dict
from optomech.parts import catalog, vendor
from optomech.scene import SceneError


def setup(cable, apc=False):
    plate, part = ("SM1FCA2", "P3-780A-FC-1") if apc else ("SM1FC", "P1-780A-FC-1")
    common = dict(part=plate, fiber="780HP", axis=[1, 0, 0],
                  fiber_end=dict(fiber_index=1.45, angle_deg=8 if apc else 0))
    launch = dict(common, name="launch", type="gaussian", position=[-100, 0, 75],
                  wavelength_nm=850, cable=dict(part=part, length_mm=10))
    receiver = dict(common, name="receive", position=[0, 0, 75], cable=dict(part=part, **cable))
    return scene_from_dict(dict(sources=[launch], elements=[receiver]))


@pytest.mark.parametrize("cable", [
    {}, {"length_mm": 890}, {"length_mm": 5, "route_mm": [[80, 0, 75]]},
    {"route_mm": []}, {"route_mm": [[70, 1, 75]]}, {"route_mm": [[80, 0, 75], [80, 0, 75]]},
    {"route_mm": [[80, 0, 75], [70, 0, 75]]}, {"route_mm": [[70, 0, 75], [70, 50, 75]]},
    {"route_mm": [[100, 0, 75], [100, 1, 75]]}, {"route_mm": [[100, 0, 75]], "bend_radius_mm": 1.5},
])
def test_invalid_fc_paths(cable):
    with pytest.raises(SceneError, match="cable|route_mm|bend_radius_mm|jacket"):
        setup(cable)


@pytest.mark.parametrize("apc", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_ends_follow_ferrule_in_cad(apc, cached):
    bd = pytest.importorskip("build123d")
    from optomech.mechanics import cad

    scene = setup({"length_mm": 10}, apc)
    if cached and cad.missing_vendor_bodies(scene):
        pytest.skip("requires the matching local FC plate and cable")
    bodies = cad.build_bodies(scene, use_vendor=cached)
    for entry, direction in [(scene.sources[0], -1), (scene.elements[0], 1)]:
        by_role = {b.role: b for b in bodies if b.owner == entry.name}
        assert set(by_role) == {"optic", "fiber_plug", "fiber_cable"}
        jacket = by_role["fiber_cable"]
        plug = by_role["fiber_plug"]
        assert plug.source == ("vendor" if cached else "model")
        assert jacket.source == "model" and jacket.solid.volume == pytest.approx(math.pi * 1.5**2 * 10)
        assert len(plug.solid.solids()) == (4 if cached else 1)
        m = catalog.load_part(plug.part)["mechanical"]
        angle = math.radians(4.05 if apc else 0)
        distance = m["tip_from_stop"] + m["plug_length"] + 5
        position = entry.fiber_port.position
        center = jacket.solid.bounding_box().center()
        assert center.X == pytest.approx(position[0] + direction * distance * math.cos(angle), abs=1e-5)
        assert center.Z == pytest.approx(position[2] + distance * math.sin(angle), abs=1e-5)
        # The exposed jacket starts flush with the boot exit. The STEP boot
        # has a 3.4417 mm bore there, leaving radial clearance around the 3 mm cord.
        assert plug.solid.distance_to(jacket.solid) == pytest.approx(.22085 if cached else 0, abs=1e-5)
        if cached:
            assert vendor.has_body(catalog.load_part(plug.part))
            # Check the actual polish plane. The threaded plate is independently
            # checked against the ferrule in test_fc_cable_step.py.
            tip, normal = bd.Vector(*entry.fiber_port.tip), bd.Vector(*entry.fiber_port.end.normal)
            assert any(f.geom_type == bd.GeomType.PLANE and (f.center() - tip).length < .25
                       and (f.normal_at() - normal).length < 1e-6 for f in plug.solid.faces())


def test_fc_tangent_bend_length_and_bounds():
    pytest.importorskip("build123d")
    from optomech.mechanics import cad

    scene = setup({"route_mm": [[100, 0, 75], [100, 30, 115]], "bend_radius_mm": 20})
    parts = [item for item in cad._items(scene, use_vendor=False) if item.owner == "receive" and item.role == "fiber_cable"]
    assert len(parts) == 8
    solids = [item.make() for item in parts]
    length = (100 - 56.891 - 20) + 20 * math.pi / 2 + (50 - 20)
    assert sum(s.volume for s in solids) == pytest.approx(math.pi * 1.5**2 * length)
    for a, b in zip(solids, solids[1:]):
        assert a.distance_to(b) < 1e-6
    for item, solid in zip(parts, solids):
        bound = item.bounds
        for vertex in solid.vertices():
            for axis, dim in zip(mechanics.frame(bound), bound.size):
                delta = (v - c for v, c in zip(vertex.center(), bound.center))
                assert abs(sum(x * y for x, y in zip(delta, axis))) <= dim / 2 + 1e-5


def test_primitive_and_solid_collisions_at_boot_and_jacket():
    from optomech.mechanics import cad

    scene = setup({"route_mm": [[120, 0, 75], [120, 80, 75]]})
    assert mechanics.primitive_collisions(scene)["collisions"] == []
    assert cad.scene_collisions(scene, use_vendor=False)["collisions"] == []
    scene.obstacles = [dict(name="clip", center=(120, 50, 75), size=(4, 4, 4), yaw_deg=0),
                       dict(name="block", center=(-115, 0, 75), size=(4, 4, 4), yaw_deg=0)]
    primitive = mechanics.primitive_collisions(scene)["collisions"]
    assert len(primitive) == 2
    pytest.importorskip("build123d")
    exact = cad.scene_collisions(scene, use_vendor=False)["collisions"]
    assert len(exact) == 2
    for hits in (primitive, exact):
        assert {h[k]["role"] for h in hits for k in ("a", "b")} == {"obstacle", "fiber_plug", "fiber_cable"}
