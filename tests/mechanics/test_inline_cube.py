"""A splitter cube has the same glass, diagonal and pose whether inline or from a catalog."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY

from optomech import mechanics, scene_from_dict, trace
from optomech.mechanics import cad
from optomech.mechanics.shapes import frame
from optomech.view.bench.payload import build_payload

SIDE = 25.4
POSE = {"name": "B", "position": [50, 0, 0], "axis": [1, -1, 0]}
CUBE = {**POSE, "type": "beamsplitter", "cube_side": SIDE, "diameter": SIDE}


def _scene(spec):
    return scene_from_dict({"sources": [CHIEF_ONLY], "elements": [spec]})


def test_inline_cube_and_catalog_cube_share_their_body_and_viewer_diagonal():
    for spec in (CUBE, {**POSE, "part": "BS013"}):
        scene = _scene(spec)
        el = scene.elements[0]
        box = mechanics.optic_envelope(el)
        assert mechanics.cube_side(el) == SIDE
        assert box.center == el.position
        assert box.size == (SIDE,) * 3 and box.yaw == pytest.approx(0)
        # Inside the corner of the glass, well away from the diagonal splitting plane.
        obstacle = {"center": [61, -11, 0], "size": [1, 1, 1]}
        assert mechanics.primitive_collisions(scene, keepouts=[obstacle])["collisions"]
        drawn = build_payload(scene, trace(scene))["elements"][0]
        assert drawn["cube_side"] == SIDE
        assert drawn["span"] == [0, 0]
        np.testing.assert_allclose(np.ptp(drawn["outline"], axis=0), [math.sqrt(2) * SIDE, SIDE])
        np.testing.assert_allclose(drawn["frame"], el.surfaces[0].frame)


@pytest.mark.parametrize("axis", [[1, -1, 0], [1, 2, -3], [0, 0, 1]])
def test_cad_and_collision_box_follow_the_physical_cube_at_any_pitch(axis):
    pytest.importorskip("build123d")
    # Deliberately give a different nominal diameter. Only the specified side sets the glass size.
    scene = _scene({**CUBE, "axis": axis, "diameter": 30, "substrate": 1.5})
    el = scene.elements[0]
    solid = cad.optic_solid(el)
    assert solid.volume == pytest.approx(SIDE**3, rel=1e-9)
    corners = np.array([(v.X, v.Y, v.Z) for v in solid.vertices()]) - el.position
    assert len(corners) == 8
    # In element coordinates the diagonal is z = 0. Each end has four corners on a diamond.
    d = SIDE / math.sqrt(2)
    for y in (-SIDE / 2, SIDE / 2):
        for x, z in ((d, 0), (-d, 0), (0, d), (0, -d)):
            expected = np.array([x, y, z]) @ el.surfaces[0].frame
            assert np.linalg.norm(corners - expected, axis=1).min() < 1e-8
    box = mechanics.optic_envelope(el)
    assert box.center == el.position
    np.testing.assert_allclose(np.ptp(corners @ np.asarray(frame(box)).T, axis=0), box.size, atol=1e-8)


def test_a_rectangular_plate_with_the_same_diagonal_is_still_a_plate():
    spec = {**POSE, "type": "beamsplitter", "aperture": {"rectangle": [SIDE * math.sqrt(2), SIDE]}}
    el = _scene(spec).elements[0]
    assert mechanics.cube_side(el) is None
    assert mechanics.optic_envelope(el).size[0] == pytest.approx(1.0)


@pytest.mark.parametrize(("optic", "end"), [
    (CUBE, 62.7),
    ({**POSE, "type": "block", "axis": [1, 0, 0], "diameter": SIDE}, 53.0),
])
def test_shortlist_skips_clearance_but_keeps_a_shallow_collision(optic, end):
    pytest.importorskip("build123d")
    # At the +x face a 20 µm overlap across 10 × 10 mm
    # exceeds the CAD volume threshold despite being below the primitive depth tolerance.
    for gap in (0.5, -0.02):
        scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [optic], "obstacles": [
            {"name": "block", "center": [end + 1 + gap, 0, 0], "size": [2, 10, 10]}]})
        built = {}
        hits = cad.scene_collisions(scene, use_vendor=False, solids=built)["collisions"]
        if gap > 0:
            assert not hits and not built
        else:
            assert [hit["overlap_mm3"] for hit in hits] == [2.0]
