"""Installed supports stay put as knobs, carriages and posts move."""

import math

import pytest
from physics_bench import CHIEF_ONLY, mirror, mounted_scene

from optomech import SceneError, convex_blocker, mechanics, prepare_scene, scene_from_dict, trace


def pieces(scene):
    return {s.piece if s.role == "mount" else s.role: s
            for s in mechanics.build(scene, assembly_hardware=True)["shapes"]}


def test_installed_trials_separate_optical_errors_from_adjustments():
    design = prepare_scene("examples/beam_expander.yaml", installed=True)
    first, shifted, raised = design.evaluate_many([{}, {"L1.y": .001}, {"L1.y": .001, "L1.adjust_height_mm": 1}])
    nominal = mechanics.build(first.scene)["assemblies"]["L1"]
    assert mechanics.blockers(shifted.scene) == mechanics.blockers(first.scene)
    for trial in (shifted, raised):
        frame = mechanics.build(trial.scene)["assemblies"]["L1"]
        assert frame["base_deg"] == nominal["base_deg"]
        assert frame["bolt_hole_mm"] == nominal["bolt_hole_mm"]
        assert frame["optic_offset_mm"] == pytest.approx([0., .001, 0.])
    lo, hi = design.adjustment_limits["L1.adjust_height_mm"]
    assert frame["adjusters"]["adjust_height_mm"]["remaining"] == pytest.approx((1-lo, hi-1))
    assert frame["post_inserted_mm"] == pytest.approx(nominal["post_inserted_mm"]-1)
    stop = design.evaluate({"L1.z": 75.001, "L1.adjust_height_mm": hi})
    assert mechanics.build(stop.scene)["assemblies"]["L1"]["optic_offset_mm"] == pytest.approx([0, 0, .001])
    with pytest.raises(SceneError, match="adjust_height_mm"):
        design.evaluate({"L1.z": 70., "L1.adjust_height_mm": hi+1})


def test_installed_trial_retains_added_support():
    scene = prepare_scene("examples/beam_expander.yaml", installed=True).evaluate().scene
    scene.extra_blockers.append(convex_blocker(
        "wedge", [(5,-2,73), (9,-2,73), (9,-2,79), (5,2,73), (9,2,73), (9,2,79)],
        [(0,1,2), (3,5,4), (0,3,4,1), (1,4,5,2), (2,5,3,0)]))
    assert any(s.owner == "wedge" for s in mechanics.build(scene)["shapes"])
    assert not trace(scene).detector_hits


def test_combined_gimbal_motion_turns_only_the_front_plate_and_bore():
    reference = mounted_scene([mirror()])
    moved = mounted_scene([{**mirror(), "adjust_yaw_deg": 3., "adjust_pitch_deg": -2.}])
    original, tilted = pieces(reference), pieces(moved)
    for key in ("base", "post_holder", "post", "back"):
        assert original[key] == tilted[key]
    face = moved.elements[0]
    front = tilted["front"]
    assert mechanics.frame(front)[0] == pytest.approx(face.axis)
    # KM100's front face is 1 mm ahead of this 6 mm mirror in a 7 mm seat.
    # The part origin is half of 21.1 mm behind that face.
    assert front.anchor == pytest.approx([x - 9.55*u for x, u in zip(face.position, face.axis)])
    assert next(s for s in mechanics.blockers(moved) if s.piece == "front") == front
    for prop in ("bolt_hole_mm", "base_deg", "post_position_mm"):
        assert mechanics.build(reference)["assemblies"]["M"][prop] == mechanics.build(moved)["assemblies"]["M"][prop]


def test_post_swivel_uses_the_post_pivot_not_the_optic_pivot():
    reference = mounted_scene([mirror()])
    moved = mounted_scene([{**mirror(), "adjust_post_deg": 90, "adjust_height_mm": 2, "adjust_yaw_deg": -1}])
    original, changed = pieces(reference), pieces(moved)
    for key in ("base", "post_holder"):
        assert original[key] == changed[key]
    assert changed["post"].center == pytest.approx((115, 0, original["post"].center[2]+2))
    assert moved.elements[0].position == pytest.approx((115, -15, 77))
    assert changed["back"].yaw == pytest.approx(original["back"].yaw + math.pi/2)
    assert mechanics.frame(changed["front"])[0] == pytest.approx(moved.elements[0].axis)
    assert changed["front"].anchor == pytest.approx([x-9.55*u for x,u in zip(
        moved.elements[0].position, moved.elements[0].axis)])
    support = mechanics.build(moved)["assemblies"]["M"]
    assert support["post_inserted_mm"] == pytest.approx(mechanics.build(reference)["assemblies"]["M"]["post_inserted_mm"]-2)


def _stage(carrier="GXYZ-25", **adjustments):
    small = carrier.endswith("-12")
    return scene_from_dict({
        "sources": [{**CHIEF_ONLY, "position": [0, 11.7, 75]}],
        "table": {"part": "GT-4560", "corner": [-112.5, -112.5]},
        "elements": [{"name": "lens", "type": "lens", "position": [100, 0, 75], "yaw_deg": 0,
                      "r1": ".inf", "r2": ".inf", "diameter": 12.7 if small else 25.4,
                      "clear_aperture": 11.5 if small else 23., "thickness": 4., "material": "fused silica",
                      "mount": {"optic_mount": carrier, "post": "GP-25", "post_holder": "GH-40", "base": "GB-60"},
                      **adjustments}]})


@pytest.mark.parametrize("carrier", ["GXY-25", "GXYZ-25"])
def test_xy_aperture_and_collisions_follow_the_carriage(carrier):
    reference = _stage(carrier)
    moved = _stage(carrier, adjust_x_mm=.45, adjust_y_mm=.2)
    original, changed = pieces(reference), pieces(moved)
    for key in original.keys() - {"xy_carriage"}:
        assert original[key] == changed[key]
    assert changed["xy_carriage"].anchor == pytest.approx((100, .45, 75.2))
    assert changed["xy_carriage"].anchor == pytest.approx(moved.elements[0].position)
    # The ray at 11.7 mm clears the 12.3 mm guide, but only clears the 11.5 mm
    # carriage bore after the stage slides toward it.
    def obstruction(scene):
        return [s["role"] for s in trace(scene).blockers if s["power"] > 0]
    assert obstruction(reference) == ["xy_carriage"]
    assert obstruction(moved) == []

    probe = {"name": "fixture", "center": [100,17.25,75], "size": [.2,.2,.2], "yaw_deg": 0}
    def overlaps(scene):
        return [c for c in mechanics.primitive_collisions(scene, keepouts=[probe])["collisions"]
                if c["b"]["element"] == "fixture"]
    assert not overlaps(reference)
    assert [c["a"]["role"] for c in overlaps(moved)] == ["xy_carriage"]


@pytest.mark.parametrize("carrier,moving", [("GAX-12", {"axial_carriage"}), ("GXYZ-25", {"xy_carriage", "xyz_back"})])
def test_axial_slide_carries_guide_along_rotated_local_axis(carrier, moving):
    original = pieces(_stage(carrier, adjust_post_deg=90))
    scene = _stage(carrier, adjust_post_deg=90, adjust_axial_mm=-.35)
    for key, item in pieces(scene).items():
        if key in moving:
            x, y, z = original[key].center
            assert item.center == pytest.approx((x, y-.35, z))
        else:
            assert item == original[key]
    assert scene.elements[0].position == pytest.approx((100, -.35, 75))


def test_cad_slide_solids_match_their_displaced_collision_bodies():
    pytest.importorskip("build123d")
    from optomech.mechanics.cad import build_bodies

    scene = _stage(adjust_x_mm=.4, adjust_y_mm=-.3, adjust_axial_mm=.25)
    solids = {b.role: b.solid for b in build_bodies(scene, table_holes=False, use_vendor=False)}
    shapes = pieces(scene)
    for role in ("xy_foot", "xyz_back", "xy_carriage"):
        assert tuple(solids[role].bounding_box().center()) == pytest.approx(shapes[role].center, abs=1e-6)


def test_reselection_keeps_the_articulated_carrier_and_uses_post_reach():
    from optomech.mechanics.selection import suggest_mounts

    # Post at its low stop, optic a further 0.3 mm down on the carriage.
    scene = _stage(adjust_y_mm=-.3, adjust_height_mm=-2., adjust_axial_mm=.25)
    stack = scene.elements[0].mount
    suggestion, = suggest_mounts(scene, ["lens"], locks={"lens": stack})["items"]
    assert suggestion["mount"] == stack
    assert suggestion["assembly"]["carrier_height_mm"] == pytest.approx(73.)
    assert suggestion["assembly"]["beam_height_mm"] == pytest.approx(72.7)
    plan, = suggest_mounts(scene, ["lens"])["items"]
    assert plan["mount"]["optic_mount"] == "GXYZ-25"
    assert all(alt["mount"]["optic_mount"] == "GXYZ-25" for alt in plan["alternatives"])
    incompatible = {"lens": {"optic_mount": "GXY-25"}}
    blocked, = suggest_mounts(scene, ["lens"], locks=incompatible)["items"]
    assert blocked["mount"] is None
    assert "Reset" in blocked["error"]
