"""Chief paths and traced margins keep their source and branch identities."""

from optomech import scene_from_dict
from optomech.engine.trace import trace
from optomech.view.bench.payload import schematic_rays


def test_blocked_margins_are_local_to_each_beam():
    scene = scene_from_dict({
        "sources": [dict(name=f"s{i}", type="collimated", position=[0, y, 0], axis=[1, 0, 0],
                         diameter=10, wavelength_nm=532, rays=100) for i, y in enumerate([-30, 0, 30])],
        "elements": [dict(name="screen", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=100)],
        "obstacles": [dict(name="upper", center=[50, 4, 0], size=[2, 4, 20]),
                      dict(name="lower", center=[70, 26, 0], size=[2, 4, 20])],
    })
    fates: list[list[str]] = []
    blocks: dict[int, dict] = {}
    rows = schematic_rays(scene, trace(scene), fates=fates, blocks=blocks)
    assert [r[7] for r in rows] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [(i, block["element"], rows[i][3]) for i, block in blocks.items()] == [(4, "upper", 49), (8, "lower", 69)]
    assert fates == [["stopped"] if i in blocks else ["arriving"] for i in range(9)]


def test_vertical_chief_keeps_margins_through_a_monitor():
    scene = scene_from_dict({
        "sources": [dict(name="up", type="collimated", position=[0, 0, 0], axis=[0, 0, 1],
                         diameter=4, wavelength_nm=532, rays=9)],
        "elements": [dict(name=kind, type=kind, position=[0, 0, z], axis=[0, 0, 1], diameter=10)
                     for kind, z in (("monitor", 20), ("detector", 40))],
    })
    rows = schematic_rays(scene, trace(scene))
    assert [row[:6] for row in rows] == [[x, 0, z, x, 0, z + 20] for z in (0, 20) for x in (0, 2, -2)]
