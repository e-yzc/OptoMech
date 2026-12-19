"""Mount stacks: beam height, holes, bases, mount fit and tilt range, laser boxes, cameras, platforms, clamps,
collisions reported by the bench."""

import math

import pytest
from physics_bench import (
    CHIEF_ONLY,
    CLAMP,
    STACK,
    TABLE,
    bench,
    boxed,
    camera,
    cylinder_lens,
    lens,
    mirror,
    mounted,
    mounted_scene,
)

from optomech import SceneError, scene_from_dict


def test_post_insertion_sets_beam_height():
    a = bench([lens("L", 50)])["mechanics"]["assemblies"]["L"]
    # base 10 + holder 30 + post 30 - inserted + axis height 22.1 = 75
    assert a["reachable"] and a["post_inserted_mm"] == pytest.approx(17.1)
    assert a["bolt_hole_mm"] == [50.0, -25.0]


def test_unreachable_beam_height_suggests_parts():
    out = bench([lens("L", 50, z=120.0)], height=120.0)
    msg = next(d for d in out["diagnostics"] if "out of reach" in d)
    assert "range 68.2 to 82.1 mm" in msg and "PH75/M with TR30/M" in msg


def test_holder_without_base_must_sit_on_a_hole():
    stack = {k: v for k, v in STACK.items() if k != "base"}
    off = bench([{"name": "L", "part": "LA1509", "position": [53, 0, 65], "axis": [1, 0, 0], "mount": stack}], height=65.0)
    assert any("3.00 mm from the nearest table hole at [50, 0]" in d for d in off["diagnostics"])
    on = bench([{"name": "L", "part": "LA1509", "position": [50, 0, 65], "axis": [1, 0, 0], "mount": stack}], height=65.0)
    assert on["diagnostics"] == [] and on["mechanics"]["assemblies"]["L"]["bolt_hole_mm"] == [50.0, 0.0]


def test_parts_list_counts_every_part():
    items = {i["part_number"]: i["quantity"] for i in bench([lens("A", 50), lens("B", 150)])["parts_list"]["items"]}
    assert items == {"MB4560/M": 1, "LA1509": 2, "LMR1/M": 2, "TR30/M": 2, "PH30/M": 2, "BA1S/M": 2}


def test_mount_must_fit_the_optic():
    wide = {"name": "M", "type": "mirror", "position": [50, 0, 75], "axis": [-1, 0, 0], "diameter": 50.8, "mount": STACK}
    with pytest.raises(SceneError, match="holds 25.4 mm optics"):
        bench([wide])


def test_front_loaded_mount_puts_the_post_behind_the_mirror():
    a = bench([mirror()])["mechanics"]["assemblies"]["M"]
    # KM100: post hole 16 mm behind the front face, 6 mm mirror in a 7 mm bore -> 15 mm behind the mirror face
    assert a["post_position_mm"] == pytest.approx([115.0, 0.0])
    assert bench([lens("L", 50)])["mechanics"]["assemblies"]["L"]["post_position_mm"] == [50.0, 0.0]


def test_tilt_is_checked_against_the_mount_adjustment_range():
    ok = bench([mirror(pitch=3.0)])
    assert not any("tilted" in d for d in ok["diagnostics"])
    assert ok["mechanics"]["assemblies"]["M"]["adjust_range_deg"] == 4.0
    assert ok["mechanics"]["assemblies"]["M"]["tilt_deg"] == pytest.approx(3.0)
    assert any("tilted 6.00 deg" in d and "KM100 adjusts only +/-4 deg" in d for d in bench([mirror(pitch=6.0)])["diagnostics"])
    tipped = {**lens("L", 50), "pitch_deg": 2.0}
    del tipped["axis"]
    assert any("LMR1/M is a fixed mount" in d for d in bench([tipped])["diagnostics"])


def test_kinematic_mount_splits_into_plates_only_when_tilted():
    from optomech import mechanics

    def mount_shapes(pitch):
        return [s for s in mechanics.build(mounted_scene([mirror(pitch)]))["shapes"] if s.role == "mount"]

    (whole,) = mount_shapes(0.0)
    back, front = mount_shapes(-3.0)
    # KM100: 21.1 mm body, 8.4 mm front plate; the back plate is the rest, upright where the body was
    assert (back.piece, front.piece) == ("back", "front") and back.pitch == 0.0 and front.pitch == pytest.approx(math.radians(-3))
    assert back.size == pytest.approx((12.7, *whole.size[1:])) and front.size == pytest.approx((8.4, *whole.size[1:]))
    assert back.center[0] == pytest.approx(whole.center[0] + 4.2) and back.center[1:] == pytest.approx(whole.center[1:])
    assert back.split == front.split == pytest.approx(21.1 / 2 - 8.4)
    # the front plate turns about the mirror centre [100, 0, 75]: its distance from there is kept
    upright_front = (whole.center[0] - 6.35, whole.center[1], whole.center[2])
    assert math.dist(front.center, (100, 0, 75)) == pytest.approx(math.dist(upright_front, (100, 0, 75)))
    ex = mechanics.frame(front)[0]  # its local x is the mirror normal, turned down 3 deg (the mirror faces -x)
    assert ex == pytest.approx((-math.cos(math.radians(3)), 0, -math.sin(math.radians(3))), abs=1e-12)
    # the primitive checks see the upright box around the tilted plate
    box = mechanics.upright(front)
    c, s = math.cos(math.radians(3)), math.sin(math.radians(3))
    assert box.pitch == 0.0 and box.size == pytest.approx((8.4 * c + 50.35 * s, 49.9, 8.4 * s + 50.35 * c))


def test_laser_box_sits_behind_the_beam_exit_on_a_stand():
    from optomech import mechanics

    scene, out = boxed([{"name": "det", "type": "detector", "position": [300, 0, 75], "axis": [1, 0, 0], "diameter": 10}])
    shapes = {s.role: s for s in mechanics.build(scene)["shapes"]}
    assert shapes["laser"].center == pytest.approx((-50.0, 0.0, 75.0)) and shapes["laser"].size == (100.0, 40.0, 40.0)
    # the stand fills the gap between the table top and the bottom of the box at z = 75 - 20
    assert shapes["stand"].center[2] == pytest.approx(27.5) and shapes["stand"].size[2] == pytest.approx(55.0)
    assert out["diagnostics"] == []  # the beam leaving through the front face is not reported as blocked
    assert out["parts_list"]["not_in_catalog"] == ["det", "src (generic laser box)"]


def test_laser_box_problems_are_reported():
    _, low = boxed(size=(100, 40, 60), height=20.0)
    assert any("reaches 10 mm below the table top" in d for d in low["diagnostics"])
    _, long = boxed(size=(200, 40, 40))
    assert any("reaches past the edge of the table" in d for d in long["diagnostics"])
    _, hit = boxed([lens("L", -30.0)])  # a lens stack standing inside the box
    assert any("laser" in d and "overlap by" in d and "'L'" in d for d in hit["diagnostics"])
    with pytest.raises(SceneError, match="generic laser box"):
        boxed(size=(100, 40))


def test_camera_sits_on_a_post_through_its_own_tap():
    out = bench([camera()])
    a = out["mechanics"]["assemblies"]["cam"]
    # sensor centre 23.62 mm above the tapped face: base 10 + holder 30 + post 30 - inserted + 23.62 = 75
    assert a["reachable"] and a["post_inserted_mm"] == pytest.approx(18.62)
    assert a["post_position_mm"] == pytest.approx([100 - 3.04, 0.0])  # the tap is 3.04 mm in front of the sensor
    assert out["diagnostics"] == [] and out["detectors"]["cam"]["rays"] == 1
    items = {i["part_number"]: i["quantity"] for i in out["parts_list"]["items"]}
    assert items["CS165MU/M"] == 1 and items["AE4M6M"] == 1 and "LMR1/M" not in items
    assert out["detectors"]["cam"]["pixel_um"] == 3.45


def test_only_parts_with_a_tap_can_skip_the_optic_mount():
    bare = {**lens("L", 50)}
    bare["mount"] = {k: v for k, v in STACK.items() if k != "optic_mount"}
    with pytest.raises(SceneError, match="needs an 'optic_mount'.*LMR1/M") as e:
        bench([bare])
    assert "placeholder holder" in str(e.value)  # only for a part no mount of its vendor holds


def cube(yaw=-45.0):
    return {"name": "BS", "part": "BS013", "position": [100, 0, 75], "yaw_deg": yaw, "mount": {**STACK, "optic_mount": "BSH1/M"}}


def test_platform_mount_carries_a_cube_from_below():
    from optomech import mechanics

    scene = mounted_scene([cube()])
    built = mechanics.build(scene)
    a = built["assemblies"]["BS"]
    # seat 6.35 mm above the mount bottom plus half the 25.4 mm cube: base 10 + holder 30 + post 30 - inserted + 19.05 = 75
    assert a["post_inserted_mm"] == pytest.approx(14.05) and a["post_position_mm"] == [100.0, 0.0]
    platform = next(s for s in built["shapes"] if s.role == "mount")
    assert platform.center[2] + platform.size[2] / 2 == pytest.approx(75 - 19.05 + 8.26)  # top of the slab, below the beam
    assert math.degrees(platform.yaw) % 90 == pytest.approx(0.0, abs=1e-9)  # square to the cube faces, 45 deg from the splitting normal
    assert "BS" not in built["rings"]


def test_two_assemblies_in_one_table_hole_are_reported():
    no_base = {"base": None}
    elements = [lens("A", 50, **no_base), lens("B", 50, z=60, **no_base)]
    for e in elements:
        del e["mount"]["base"]
    out = bench(elements)
    assert out["mechanics"]["assemblies"]["A"]["bolt_hole_mm"] == out["mechanics"]["assemblies"]["B"]["bolt_hole_mm"] == [50, 0]
    assert any("'A' and 'B' are bolted into the same table hole at [50, 0]" in d for d in out["diagnostics"])


def test_bases_turn_to_free_holes_clear_of_each_other():
    from optomech import mechanics

    # B's post is 20 mm along and 25 mm aside from A's: the hole nearest to the side of the beam for B turns its
    # base into A's, so it takes another one.
    scene = mounted_scene([lens("A", 50), lens("B", 70, 25)])
    mech = mechanics.build(scene)
    bolts = [tuple(mech["assemblies"][n]["bolt_hole_mm"]) for n in "AB"]
    assert len(set(bolts)) == 2
    floor = [s for s in mech["shapes"] if s.role in ("base", "post_holder")]
    assert not [(a.owner, b.owner) for i, a in enumerate(floor) for b in floor[i + 1:]
                if a.owner != b.owner and mechanics._collide(a, b)]
    assert not any("same table hole" in d for d in mech["diagnostics"])
    # Bases are placed in order of element name: the same bench listed the other way round bolts down the same way.
    again = mechanics.build(mounted_scene([lens("B", 70, 25), lens("A", 50)]))
    assert [tuple(again["assemblies"][n]["bolt_hole_mm"]) for n in "AB"] == bolts


def test_bases_stay_on_the_table():
    """The table (MB4560/M at [-112.5, -137.5]) ends at x = 487.5 and y = 312.5. A base used to turn to the hole
    that scored best without looking at the edge: a KM100 at [445, 100] facing yaw 135 bolted its base to [475, 100],
    14.2 mm past the edge; it now takes [425, 75]."""
    from optomech import mechanics

    told = 0
    for x in (430.0, 438.5, 445.0, 450.0, 455.0, 462.0):
        for yaw in range(0, 360, 45):
            for part, mount in (("BB1-E02", "KM100"), ("LA1509", "LMR1/M")):
                el = {"name": "M", "part": part, "position": [x, 285.0, 75.0], "yaw_deg": yaw,
                      "mount": {**STACK, "optic_mount": mount}}
                mech = mechanics.build(mounted_scene([el]))
                base = next(s for s in mech["shapes"] if s.role == "base")
                over = mechanics._overrun(base, mech["table"])
                # Only where no reachable hole keeps it on (a post within half a base width of the edge) is it off,
                # and then the diagnostic says by how much.
                said = [d for d in mech["diagnostics"] if "keeps the base clear" in d]
                assert over == 0.0 or (said and f"past the edge of the table by {over:.2f} mm" in said[0]), (x, yaw, mount)
                told += bool(said)
    assert told <= 5  # of 96: posts so close to the edge (10 to 17 mm) that the base cannot stay on
    el = {"name": "M", "part": "BB1-E02", "position": [445.0, 100.0, 75.0], "yaw_deg": 135,
          "mount": {**STACK, "optic_mount": "KM100"}}
    assert mechanics.build(mounted_scene([el]))["assemblies"]["M"]["bolt_hole_mm"] == [425.0, 75.0]


def test_a_base_turns_away_from_a_keepout():
    """Beside the beam at y = -25 (where a base would turn first) stands a keep-out; the base takes another hole."""
    from optomech import mechanics
    from optomech.mechanics import primitive_collisions

    wall = {"name": "wall", "center": [50, -30, 40], "size": [80, 20, 80], "yaw_deg": 0}
    data = {"table": TABLE, "sources": [{**CHIEF_ONLY, "position": [0, 0, 75], "wavelength_nm": 633}],
            "elements": [lens("L", 50)], "obstacles": [wall]}
    scene = scene_from_dict(data)
    mech = mechanics.build(scene)
    assert mech["assemblies"]["L"]["bolt_hole_mm"] == [50.0, 25.0] and mech["assemblies"]["L"]["base_deg"] == 90.0
    assert not [c for c in primitive_collisions(scene, mech)["collisions"] if c["b"]["element"] == "wall"
                or c["a"]["element"] == "wall"]
    assert mech["diagnostics"] == []
    # Boxed in on both sides of the beam and behind: the best hole left still overlaps, and the diagnostic says
    # by how much and which way the base was turned.
    walls = [wall, {**wall, "name": "wall2", "center": [50, 30, 40]}, {"name": "back", "center": [15, 0, 40],
                                                                       "size": [20, 100, 80], "yaw_deg": 0},
             {"name": "front", "center": [85, 0, 40], "size": [20, 100, 80], "yaw_deg": 0}]
    mech = mechanics.build(scene_from_dict({**data, "obstacles": walls}))
    msg = [d for d in mech["diagnostics"] if "keeps the base clear" in d]
    assert len(msg) == 1 and msg[0].startswith("'L': no table hole") and " deg (the hole at [" in msg[0], msg
    assert "keep-out obstacle" in msg[0] and " mm. Move 'L'" in msg[0], msg


def test_base_deg_chooses_the_hole():
    from optomech import mechanics

    for want, hole in ((180, [25.0, 0.0]), (270, [50.0, -25.0]), (45, [75.0, 25.0]), (-90, [50.0, -25.0])):
        mech = mechanics.build(mounted_scene([{**lens("L", 50), "base_deg": want}]))
        a = mech["assemblies"]["L"]
        assert a["bolt_hole_mm"] == hole and a["base_deg"] == want % 360, (want, a)
        base = next(s for s in mech["shapes"] if s.role == "base")
        assert math.degrees(base.yaw) % 360 == pytest.approx(want % 360)
    # Asked into a keep-out: the base goes where it is told, and the diagnostic names the overlap and the clear ways.
    wall = {"name": "wall", "center": [50, -45, 40], "size": [80, 20, 80], "yaw_deg": 0}
    scene = scene_from_dict({"table": TABLE, "sources": [{**CHIEF_ONLY, "position": [0, 0, 75], "wavelength_nm": 633}],
                             "elements": [{**lens("L", 50), "base_deg": 270}], "obstacles": [wall]})
    mech = mechanics.build(scene)
    assert mech["assemblies"]["L"]["bolt_hole_mm"] == [50.0, -25.0]
    msg = [d for d in mech["diagnostics"] if "'base_deg'" in d]
    assert len(msg) == 1 and "turned to 270 deg" in msg[0] and "keep-out obstacle 'wall' by" in msg[0], msg
    assert "Set 'base_deg' to one of" in msg[0] and " 90" in msg[0], msg
    with pytest.raises(SceneError, match="'base_deg' turns the mounting base.*no 'base'"):
        mounted_scene([{**lens("L", 50), "base_deg": 90, "mount": {k: v for k, v in STACK.items() if k != "base"}}])
    with pytest.raises(SceneError, match="'base_deg' is the direction"):
        mounted_scene([{**lens("L", 50), "base_deg": "left"}])


def test_a_mirror_of_unknown_thickness_in_a_ring_mount_is_reported():
    """LMR1/M takes optics up to 7.1 mm thick. A mirror without a catalog part has no thickness to check: it used to
    pass in silence; now the report says the fit is not checked. A catalog mirror (BB1-E02, 6 mm) is checked."""
    from optomech import mechanics

    plain = {"name": "M", "type": "mirror", "diameter": 25.4, "position": [50, 0, 75], "yaw_deg": 135, "mount": STACK}
    msg = [d for d in mechanics.build(mounted_scene([plain]))["diagnostics"] if "not checked" in d]
    assert len(msg) == 1 and "LMR1/M takes optics up to 7.1 mm thick" in msg[0] and msg[0].startswith("'M'"), msg
    part = {"name": "M", "part": "BB1-E02", "position": [50, 0, 75], "yaw_deg": 135, "mount": STACK}
    assert not [d for d in mechanics.build(mounted_scene([part]))["diagnostics"] if "not checked" in d]
    kinematic = {**plain, "mount": {**STACK, "optic_mount": "KM100"}}  # KM100 takes 1 inch optics up to 7 mm thick
    msg = [d for d in mechanics.build(mounted_scene([kinematic]))["diagnostics"] if "not checked" in d]
    assert len(msg) == 1 and "KM100 takes optics up to 7 mm thick" in msg[0], msg
    assert not [d for d in mechanics.build(mounted_scene([{**part, "mount": kinematic["mount"]}]))["diagnostics"]
                if "not checked" in d]


def test_a_kinematic_mount_refuses_an_optic_thicker_than_its_seat():
    """KM100 and the generated GKM-25 take optics no thicker than their bore (7 and 6.5 mm): a 14 mm thick cemented
    doublet (AC254-030-A) is refused in either, and a 6 mm mirror (BB1-E02) is held in KM100."""
    from optomech.scene import SceneError

    doublet = {"name": "L", "part": "AC254-030-A", "position": [50, 0, 75], "axis": [1, 0, 0]}
    with pytest.raises(SceneError, match=r"does not fit KM100, which takes optics up to 7 mm thick"):
        mounted_scene([{**doublet, "mount": {**STACK, "optic_mount": "KM100"}}])
    with pytest.raises(SceneError, match=r"does not fit GKM-25, which takes optics up to 6.5 mm thick"):
        mounted_scene([{**doublet, "mount": {**STACK, "optic_mount": "GKM-25"}}])
    mirror = {"name": "M", "part": "BB1-E02", "position": [50, 0, 75], "yaw_deg": 135,
              "mount": {**STACK, "optic_mount": "KM100"}}
    mounted_scene([mirror])


def test_a_rectangular_lens_stands_in_a_clamp_holder_and_only_there():
    """A rectangular lens is refused by a ring mount and held by CH1A, which takes nothing else; it must stand with a
    side level and be no taller than the arms open (40.6 mm)."""
    spec = {**cylinder_lens(size=[10, 12]), "position": [50, 0, 75]}
    with pytest.raises(SceneError, match="rectangular lens, and LMR1/M takes round optics. Hold it in a clamp holder"):
        mounted_scene([{**spec, "mount": STACK}])
    mounted_scene([{**spec, "mount": CLAMP}])
    with pytest.raises(SceneError, match="CH1A is a clamp holder for rectangular lenses"):
        mounted_scene([{**cylinder_lens(), "position": [50, 0, 75], "mount": CLAMP}])
    with pytest.raises(SceneError, match="no side is level; set 'cylinder_deg' to 0 or 90"):
        mounted_scene([{**spec, "cylinder_deg": 30, "mount": CLAMP}])
    with pytest.raises(SceneError, match="'C' is 45 mm tall and CH1A opens to 40.6 mm"):
        mounted_scene([{**cylinder_lens(size=[20, 45]), "position": [50, 0, 75], "mount": CLAMP}])


def test_a_part_no_mount_of_its_vendor_holds_stands_on_a_placeholder_block():
    """I780R5 (a 30.5 mm housing 41.9 mm long, centred on its position) has no Thorlabs mount: given none, it stands
    on a 10 mm block under its housing, which no output passes off as a part."""
    from optomech import mechanics

    stack = {k: v for k, v in STACK.items() if k != "optic_mount"}
    scene = mounted_scene([{"name": "R", "part": "I780R5", "position": [100, 0, 75], "axis": [1, 0, 0], "mount": stack}])
    built = mechanics.build(scene)
    a = built["assemblies"]["R"]
    # base 10 + holder 30 + post 30 - inserted + block 10 + half the 30.5 mm housing = 75
    assert a["reachable"] and a["post_inserted_mm"] == pytest.approx(20.25) and a["post_position_mm"] == [100.0, 0.0]
    assert a["placeholder_holder"] == {"block_mm": [41.9, 30.5, 10.0], "body_mm": [41.9, 30.5, 30.5]}
    block = next(s for s in built["shapes"] if s.role == "placeholder")
    assert block.part is None and block.center[2] == pytest.approx(54.75)
    assert built["diagnostics"] == ["'R': no Thorlabs mount holds I780R5 (its body is 41.9 mm along the beam, 30.5 mm "
                                    "across and 30.5 mm tall), so it stands on a placeholder holder, a 10 mm block "
                                    "under it that is not a catalog part. Choose a holder for it; the parts list names "
                                    "it under not_in_catalog."]
    assert mechanics.primitive_collisions(scene, built)["collisions"] == []
    parts = mechanics.parts_list(scene)
    assert {i["part_number"] for i in parts["items"]} == {"MB4560/M", "I780R5", "TR30/M", "PH30/M", "BA1S/M"}
    assert parts["not_in_catalog"] == ["R (placeholder holder for I780R5: no part number, no price; choose a holder)"]


@pytest.mark.slow
def test_every_thorlabs_optic_stands_on_the_table():
    """Each Thorlabs record that can be an element stands 100 mm over the table: in the first mount of its vendor
    that holds it, else (no optic_mount) on a placeholder holder, with a post and holder that reach."""
    from optomech import mechanics
    from optomech.parts import catalog

    kinds = {"lens", "mirror", "beamsplitter", "filter", "grating", "prism", "waveplate", "faraday_rotator",
             "detector", "block"}
    failed = []
    for rec in catalog.list_parts(vendor="Thorlabs"):
        if rec["kind"] not in kinds:
            continue
        o = rec["optical"]
        nm = o.get("design_wavelength_nm") or (rec.get("nominal") or {}).get("wavelength_nm") or (
            sum(o["wavelength_range_nm"]) / 2 if "wavelength_range_nm" in o else 633)
        el = {"name": "E", "part": rec["part_number"], "position": [0, 0, 100], "axis": [1, 0, 0]}
        el.update({"waveplate": {"fast_axis_deg": 0}, "grating": {"order": 1}}.get(rec["kind"], {}))
        if "hole_range" in o:
            el["opening"] = o["hole_range"][1]
        data = {**mounted([el]), "sources": [{**CHIEF_ONLY, "position": [-100, 0, 100], "wavelength_nm": nm}]}
        held = mechanics.holders(scene_from_dict(data).elements[0])
        stack = {**STACK, "post": "TR50/M", "post_holder": "PH50/M"}
        stack.pop("optic_mount") if not held else stack.update(optic_mount=held[0])
        el["mount"] = stack
        built = mechanics.build(scene_from_dict(data))
        if not built["stacks"]["E"]["reachable"]:
            holder, post = built["stacks"]["E"]["alternatives"][0].split(" with ")
            el["mount"] = {**stack, "post_holder": holder, "post": post}
            built = mechanics.build(scene_from_dict(data))
        if not built["stacks"]["E"]["reachable"]:
            failed.append(rec["part_number"])
    assert failed == []
