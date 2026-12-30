"""The collision check without a CAD kernel (mechanics.primitive_collisions), against closed-form overlaps."""

import json
import math

import pytest

from optomech import mechanics, scene_from_dict
from optomech.mechanics import Shape, penetration

TABLE = {"part": "MB4560/M", "corner": [-112.5, -137.5]}
STACK = {"optic_mount": "LMR1/M", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}
SRC = {"name": "src", "type": "collimated", "position": [0, 0, 75], "axis": [1, 0, 0], "diameter": 0.02,
       "wavelength_nm": 633, "rays": 1}


def lens(name, x, y=0.0, z=75.0, **mount):
    return {"name": name, "part": "LA1509", "position": [x, y, z], "axis": [1, 0, 0], "mount": {**STACK, **mount}}


def bench(elements, **extra):
    return scene_from_dict({"table": TABLE, "sources": [SRC], "elements": elements, **extra})


def box(cx, cy, sx, sy, yaw_deg=0.0, z=(0.0, 10.0)):
    return Shape("a", "obstacle", None, (cx, cy, (z[0] + z[1]) / 2), (sx, sy, z[1] - z[0]), math.radians(yaw_deg))


def disc(cx, cy, r, z=(0.0, 10.0), owner="b"):
    return Shape(owner, "post", None, (cx, cy, (z[0] + z[1]) / 2), (2 * r, 2 * r, z[1] - z[0]), 0.0, round=True)


def test_box_box_depth_is_the_shortest_separating_move():
    # two 10 mm squares 7 mm apart in x overlap by 3 mm; their heights overlap by 4 mm
    assert penetration(box(0, 0, 10, 10), box(7, 0, 10, 10)) == pytest.approx(3.0)
    assert penetration(box(0, 0, 10, 10), box(7, 0, 10, 10, z=(6, 20))) == pytest.approx(3.0)
    assert penetration(box(0, 0, 10, 10), box(7, 0, 10, 10, z=(8, 20))) == pytest.approx(2.0)  # heights decide
    assert penetration(box(0, 0, 10, 10), box(12, 0, 10, 10)) == pytest.approx(-2.0)
    # a square turned 45 deg reaches 5 sqrt(2) from its centre along x: with centres 11 mm apart the overlap is
    # 5 + 5 sqrt(2) - 11 along x, and that is the shortest way apart
    d = penetration(box(0, 0, 10, 10), box(11, 0, 10, 10, yaw_deg=45))
    assert d == pytest.approx(5 + 5 * math.sqrt(2) - 11)


def test_cylinders_and_boxes():
    assert penetration(disc(0, 0, 6.35), disc(8, 0, 6.35)) == pytest.approx(12.7 - 8)
    # a disc of radius 3 whose centre is 1 mm outside a box face: 2 mm deep
    assert penetration(box(0, 0, 10, 10), disc(6, 0, 3)) == pytest.approx(2.0)
    # off a corner: the distance to the corner decides
    assert penetration(box(0, 0, 10, 10), disc(8, 9, 5)) == pytest.approx(5 - math.hypot(3, 4))
    # centre inside, 1 mm from the nearest face: out through that face, 1 + r
    assert penetration(box(0, 0, 10, 10), disc(4, 0, 2)) == pytest.approx(3.0)


def test_neighbouring_stacks_report_each_overlap_with_its_depth():
    out = mechanics.primitive_collisions(bench([lens("A", 50), lens("B", 58)]))
    depth = {(c["a"]["role"], c["b"]["role"]): c["depth_mm"] for c in out["collisions"]}
    assert all({c["a"]["element"], c["b"]["element"]} == {"A", "B"} for c in out["collisions"])
    assert depth[("post", "post")] == pytest.approx(12.7 - 8, abs=1e-3)  # TR30/M: 12.7 mm, 8 mm apart
    assert depth[("mount", "mount")] == pytest.approx(10.2 - 8, abs=1e-3)  # LMR1/M: 10.2 mm thick
    assert out["max_depth_mm"] == max(depth.values())
    json.dumps(out, allow_nan=False)
    assert mechanics.primitive_collisions(bench([lens("A", 50), lens("B", 150)]))["collisions"] == []


def test_parts_of_one_stack_may_touch():
    assert mechanics.primitive_collisions(bench([lens("A", 50)]))["collisions"] == []


def test_a_mount_below_the_table_top_is_in_the_breadboard():
    # the optic 10 mm above the table: an LMR1/M (axis 22.1 mm above its bottom) reaches 12.1 mm into it
    scene = bench([lens("L", 50, z=10.0)])
    hit = {c["a"]["role"]: c for c in mechanics.primitive_collisions(scene)["collisions"] if c["b"]["role"] == "table"}
    assert hit["mount"]["depth_mm"] == pytest.approx(12.1, abs=1e-3)
    assert "into the breadboard" in hit["mount"]["message"]


def test_keepouts_and_obstacles_collide_with_everything():
    scene = bench([lens("L", 50)])
    keep = [{"name": "zone", "center": [50, 0, 75], "size": [2, 2, 2]}]
    hits = mechanics.primitive_collisions(scene, keepouts=keep)["collisions"]
    assert any(c["a"]["role"] == "optic" and c["b"]["element"] == "zone" for c in hits)
    walled = bench([lens("L", 50)], obstacles=[{"name": "wall", "center": [50, 30, 50], "size": [20, 40, 100]}])
    hits = mechanics.primitive_collisions(walled)["collisions"]
    assert any(c["b"]["element"] == "wall" or c["a"]["element"] == "wall" for c in hits)


def test_off_table_names_the_element():
    assert mechanics.off_table(bench([lens("L", 50)])) == []
    # the table (600 x 450 mm) ends at x = 487.5; a 10.2 mm thick LMR1/M centred at 485 reaches past it
    assert mechanics.off_table(bench([lens("far", 485)])) == ["far"]


def test_a_keepout_reaching_into_the_table_is_not_a_collision():
    """A keep-out marks space to stay out of; one drawn from below the table top does not hit the breadboard."""
    deep = {"name": "pit", "center": [200, 100, 20], "size": [40, 40, 50]}  # bottom at z = -5
    for kw in ({"keepouts": [deep]}, {}):
        scene = bench([lens("L", 50)], **({} if kw else {"obstacles": [deep]}))
        out = mechanics.primitive_collisions(scene, **kw)
        assert out["collisions"] == [], [c["message"] for c in out["collisions"]]
    # A real part reaching into the table still does.
    sunk = bench([lens("L", 50)], obstacles=[deep])
    built = mechanics.build(sunk)
    low = Shape("L", "post", None, (50, 0, 0), (12.7, 12.7, 20), 0.0, round=True)
    assert penetration(low, mechanics.table_slab(built)) > 0


def _optic(part=None, mount="LMR1/M", **spec):
    el = {"name": "O", "position": [100, 0, 75], "axis": [1, 0, 0], "mount": {**STACK, "optic_mount": mount}, **spec}
    if part:
        el["part"] = part
    return el


def test_a_cube_needs_a_platform_and_a_platform_takes_only_a_cube():
    from optomech import SceneError
    bench([_optic("BS013", "BSH1/M")])
    for el, words in ((_optic("BS013", "LMR1/M"), "platform mount"), (_optic("BS013", "KM100"), "platform mount"),
                      (_optic(type="beamsplitter", cube_side=25.4, diameter=25.4, reflectance=0.5), "platform mount"),
                      (_optic("LA1509", "BSH1/M"), "not a cube"), (_optic("BSN11", "BSH1/M"), "not a cube")):
        with pytest.raises(SceneError, match=words):
            bench([el])


def test_a_ring_mount_takes_the_glass_outside_its_opening():
    """LMR1/M takes 7.1 mm in its bore, outside its 22.9 mm opening. A plano-convex lens is held near its edge: LA1027
    (7.2 mm centre, 2.0 mm edge) spans 18 - sqrt(18^2 - 11.45^2) less, 3.09 mm, there, and fits; so does LA1951
    (11.7 mm centre, 1.8 mm edge, 4.96 mm at the opening). A flat 10 mm window does not, nor a 7.5 mm one."""
    from optomech import SceneError
    for part in ("LA1027", "LA1951", "BB1-E02", "LC1715"):
        bench([_optic(part)])
    held = mechanics.held_thickness(bench([_optic("LA1027")]).elements[0], {"optic_diameter": 25.4,
                                                                            "clear_aperture": 22.9})
    assert held[0] == pytest.approx(7.2 - (18 - math.sqrt(18 ** 2 - 11.45 ** 2)), abs=1e-9)
    window = dict(type="lens", r1=".inf", r2=".inf", diameter=25.4, material="N-BK7")
    for t in (10.0, 7.5):
        with pytest.raises(SceneError, match="up to 7.1 mm"):
            bench([_optic(**window, thickness=t)])
    bench([_optic(**window, thickness=7.0)])
    # A saddle can protrude into the retaining lip on its weaker axis,
    # even when the stronger curvature recedes into the glass.
    saddle = {**window, "r1": [40, -80]}
    with pytest.raises(SceneError, match="up to 7.1 mm"):
        bench([_optic(**saddle, thickness=6.4)])
    lens = bench([_optic(**saddle, thickness=6.)]).elements[0]
    extent, _ = mechanics.held_thickness(lens, {"optic_diameter": 25.4, "clear_aperture": 22.9})
    assert extent == pytest.approx(6 + 80 - math.sqrt(80**2 - 12.7**2), abs=1e-10)



def test_a_curved_mirror_box_takes_its_face_from_vertex_to_rim():
    # A concave paraboloid (GPM50-109-DV: R 217.4, 50.8 mm, 10 mm behind the vertex) bulges towards the light by its
    # rim sag a^2 / 2R; an aspheric term that turns the face back is followed to its lowest point, not only the rim.
    def span(**shape):
        el = scene_from_dict({"sources": [SRC], "elements": [
            {"name": "M", "position": [100, 0, 75], "axis": [1, 0, 0], **shape}]}).elements[0]
        b = mechanics.optic_envelope(el)
        return b.center[0] - b.size[0] / 2 - 100, b.center[0] + b.size[0] / 2 - 100

    assert span(part="GPM50-109-DV") == pytest.approx((-10.0, 25.4 ** 2 / (2 * 217.4)))
    a4, a = -3e-5, 12.7  # a sphere of R 100 and A4 r^4 on a 25.4 mm mirror without a part (6 mm behind the vertex)
    zs = [(r := a * i / 1000) ** 2 / (100 + math.sqrt(100 ** 2 - r * r)) + a4 * r ** 4 for i in range(1001)]
    assert 0 < zs[-1] < max(zs) - 0.15  # the face rises to about 9 mm out, then turns back towards the rim
    lo, hi = span(type="mirror", diameter=25.4, radius=100, asphere=[a4])
    assert hi == pytest.approx(max(zs), abs=1e-6) and lo == pytest.approx(-6.0)
