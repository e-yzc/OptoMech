import sys

import numpy as np
import pytest

from optomech import SceneError, mechanics, scene_from_dict, trace
from optomech.engine.trace import trace_many
from optomech.mechanics import cad

VERTICES = ((5, -2, 0), (9, -2, 0), (9, -2, 4), (5, 2, 0), (9, 2, 0), (9, 2, 4))
FACES = ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0))


def wedge_spec():
    return {"name": "Wedge", "vertices": VERTICES, "faces": FACES}


def bench(obstacles=()):
    # The source points along world X, so its local XYZ are world YZX.
    launches = [
        {"offset": [0, 1, 0], "direction": [0, 0, 1]},
        {"offset": [0, -0.5, 4], "direction": [0, 1, 1]},
        {"offset": [0, 2, 8], "direction": [0, 0, 1]},
        {"offset": [3, 1, 0], "direction": [0, 0, 1]},
    ]
    return scene_from_dict({
        "sources": [{"name": "S", "type": "rays", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "wavelength_nm": 530, "launch": launches}],
        "elements": [{"name": "D", "type": "detector", "position": [12, 0, 0], "axis": [1, 0, 0], "diameter": 30}],
        "obstacles": list(obstacles),
    })


def test_convex_wedge_ray_distances_and_additive_blockers():
    scene = bench([{"name": f"wall{i}", "center": [30 + 2 * i, 30, 1], "size": [1, 1, 1]} for i in range(7)])
    scene.extra_blockers.append(mechanics.convex_blocker("Wedge", VERTICES, FACES))
    assert len(mechanics.blockers(scene)) == 8
    ordinary, convex = trace_many([bench(), scene])
    np.testing.assert_array_equal(ordinary.detector_hits["D"]["ray"], [0, 1, 2, 3])
    np.testing.assert_array_equal(convex.detector_hits["D"]["ray"], [1, 3])
    blocked = convex.seg_surface == -2
    np.testing.assert_array_equal(convex.seg_ray[blocked], [0, 2])
    # The wedge occupies z <= x - 5. A start inside it stops at trace epsilon.
    np.testing.assert_allclose(convex.seg_end[blocked, 0], [6, 8 + 1e-9], rtol=0, atol=1e-11)


def test_convex_wedge_bisects_a_box_without_build123d(monkeypatch):
    monkeypatch.setitem(sys.modules, "build123d", None)
    # The plane z = x - 5 cuts the 2 × 3 × 2 mm box through opposite edges.
    probe = {"name": "probe", "center": [7, 0, 2], "size": [2, 3, 2]}
    hit, = cad.scene_collisions(bench([wedge_spec(), probe]), use_vendor=False)["collisions"]
    assert hit["overlap_mm3"] == 6 and hit["depth_mm"] == 2


def test_convex_wedge_exports_same_volume_and_checks_exact_solid(tmp_path):
    bd = pytest.importorskip("build123d")
    empty_corner = {"name": "keepout", "center": [6, 0, 3.5], "size": [1, 3, 1]}
    scene = bench([wedge_spec(), empty_corner])
    assert mechanics.primitive_collisions(scene)["collisions"]
    step = tmp_path / "wedge.step"
    report = cad.export_step(scene, step, use_vendor=False)
    assert not report["collisions"]
    wedge = next(s for s in bd.import_step(step).solids() if s.volume == pytest.approx(32))
    assert wedge.is_valid
    np.testing.assert_allclose(tuple(wedge.bounding_box().min), [5, -2, 0], atol=1e-8)
    np.testing.assert_allclose(tuple(wedge.bounding_box().max), [9, 2, 4], atol=1e-8)
    np.testing.assert_array_equal(trace(scene).detector_hits["D"]["ray"], [1, 3])


@pytest.mark.parametrize(("vertices", "faces", "message"), [
    ((*VERTICES[:5], (9, 2, float("nan"))), FACES, "finite"),
    (VERTICES, FACES[:-1], "closed boundary"),
    (((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)), "nondegenerate"),
    (VERTICES, (FACES[0], FACES[1], (0, 4, 3, 1), *FACES[3:]), "no area"),
])
def test_convex_blocker_rejects_invalid_geometry(vertices, faces, message):
    with pytest.raises(ValueError, match=message):
        mechanics.convex_blocker("bad wedge", vertices, faces)


def test_invalid_yaml_convex_blocker_raises_scene_error():
    with pytest.raises(SceneError, match="closed boundary"):
        bench([wedge_spec() | {"faces": FACES[:-1]}])
