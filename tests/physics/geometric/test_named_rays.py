import numpy as np
import pytest

from optomech.engine.trace import trace, trace_many
from optomech.rays import RayBundle, check_path, hits
from optomech.scene import SceneError, scene_from_dict


def _element(name, kind, z, *, axis=(0, 0, 1), **kwargs):
    return {"name": name, "type": kind, "position": [0, 0, z], "axis": axis, **kwargs}


def test_bundle_preserves_original_rows_and_power_across_wavelengths_and_batches():
    origins = np.array([[1, 0, 0], [-1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)
    bundle = RayBundle(origins, [[0, 0, 2]] * 4, [500, 600, 500, 600], [1, 2, 3, 4],
                       ray_ids=["a", "b", "c", "d"], field_ids=[2, "edge", 2, "edge"],
                       pupil_ids=[(4, 3), 50, None, "chief"], chief=[True, False, False, True])
    origins[:] = 300
    legacy = {"name": "legacy", "type": "collimated", "position": [4, 0, 0], "axis": [0, 0, 1],
              "wavelength_nm": 500, "diameter": 1, "rays": 1}
    scenes = [scene_from_dict({"sources": [{"name": "input", "bundle": bundle, "power": 2.0}, legacy],
                               "elements": [_element("sensor", "detector", z, size=[10, 10])]})
              for z in (10, 20)]
    for scene, result in zip(scenes, trace_many(scenes, block=False, record_segments=False), strict=True):
        measured = hits(scene, result, "sensor", source="input")
        assert measured.valid.all()
        assert measured.ray_ids.tolist() == ["a", "b", "c", "d"]
        assert measured.field_ids.tolist() == [2, "edge", 2, "edge"]
        assert measured.pupil_ids.tolist() == [(4, 3), 50, None, "chief"]
        assert measured.chief.tolist() == [True, False, False, True]
        assert measured.launch_ids.tolist() == [0, 2, 1, 3]
        np.testing.assert_allclose(measured.world, [[1, 0, scene.elements[0].position[2]],
                                                    [-1, 0, scene.elements[0].position[2]],
                                                    [2, 0, scene.elements[0].position[2]],
                                                    [3, 0, scene.elements[0].position[2]]])
        np.testing.assert_allclose(measured.power, [0.2, 0.4, 0.6, 0.8])
        assert not bundle.origins.flags.writeable
        assert hits(scene, result, "sensor", source="legacy").launch_ids.tolist() == [4]


@pytest.mark.parametrize(("key", "value", "match"), [
    ("origins", [0, 0, 0], "shape"),
    ("directions", [[0, 0, 0]], "nonzero"),
    ("directions", [[np.inf, 0, 1]], "finite"),
    ("wavelength_nm", [[633]], "scalar"),
    ("weights", -1, "positive"),
    ("ray_ids", ["a", "a"], "hashable IDs"),
    ("chief", [False], "one sample per field"),
])
def test_bundle_rejects_invalid_array_inputs(key, value, match):
    inputs = {"origins": [[0, 0, 0]], "directions": [[0, 0, 1]], "wavelength_nm": 633}
    inputs[key] = value
    with pytest.raises(SceneError, match=match):
        RayBundle(**inputs)


def test_repeated_crossings_and_exact_branch_order():
    bundle = RayBundle([[0, 0, 0]], [[0, 0, 1]], 550)
    scene = scene_from_dict({
        "sources": [{"name": "launch", "bundle": bundle}],
        "elements": [_element("probe", "monitor", 5, size=[4, 4]),
                     _element("fold", "mirror", 10, diameter=8),
                     _element("camera", "detector", -5, axis=(0, 0, -1), size=[8, 8])],
    })
    result = trace(scene, block=False, record_paths=True)
    first, second = (hits(scene, result, "probe", occurrence=i) for i in range(2))
    assert first.valid.tolist() == second.valid.tolist() == [True]
    assert first.events.occurrence.tolist() == [0]
    assert second.events.occurrence.tolist() == [1]
    assert first.events.segment_ids[0] != second.events.segment_ids[0]
    all_crossings = hits(scene, result, "probe", occurrence=None)
    assert all_crossings.reason.tolist() == ["multiple_hits"]
    assert all_crossings.events.occurrence.tolist() == [0, 1]
    assert np.isnan(all_crossings.direction_local).all()
    np.testing.assert_allclose(all_crossings.events.direction_world, [[0, 0, 1], [0, 0, -1]])
    compact = hits(scene, trace(scene, block=False, record_segments=False), "probe", occurrence=None)
    assert np.isnan(compact.direction_world).all()
    np.testing.assert_allclose(compact.events.direction_local, all_crossings.events.direction_local)
    path = check_path(scene, result, ["probe", "fold", "probe", "camera"])
    assert path.meets_minimum and path.coverage == 1.0
    assert not check_path(scene, result, ["fold", "probe", "camera"]).meets_minimum
    assert check_path(scene, result, ["fold", "probe", "camera"], strict=False).meets_minimum


@pytest.mark.parametrize("record_segments", [True, False])
def test_incident_direction_uses_reflected_ray_and_detector_frame(record_segments):
    bundle = RayBundle([[0, 0, 0], [0, 0, 4]], [[1, 0, 0.1]] * 2, 550)
    scene = scene_from_dict({
        "sources": [{"name": "launch", "bundle": bundle}],
        "elements": [dict(name="fold", type="mirror", position=[10, 0, 0], axis=[-1, 1, 0], diameter=12),
                     dict(name="camera", type="detector", position=[10, 10, 2], axis=[0, 1, 0], size=[2, 2])],
    })
    result = trace(scene, block=False, record_segments=record_segments, record_paths=record_segments)
    measured = hits(scene, result, "camera")
    expected_world = np.array([0, 1, 0.1]) / np.sqrt(1.01)
    expected_local = np.array([0, 0.1, 1]) / np.sqrt(1.01)
    assert measured.valid.tolist() == [True, False]
    np.testing.assert_allclose(measured.direction_world[0], expected_world, atol=1e-13)
    np.testing.assert_allclose(measured.direction_local[0], expected_local, atol=1e-13)
    np.testing.assert_allclose(measured.events.direction_world, [expected_world], atol=1e-13)
    np.testing.assert_allclose(measured.events.direction_local, [expected_local], atol=1e-13)
    assert np.isnan(measured.direction_world[1]).all() and np.isnan(measured.direction_local[1]).all()
    empty = hits(scene, result, "camera", path=-1)
    assert empty.events.direction_world.shape == empty.events.direction_local.shape == (0, 3)
    assert np.isnan(empty.direction_world).all()


def test_clipping_blocking_and_unrecorded_losses_are_distinct():
    bundle = RayBundle([[0, 0, 0], [2, 0, 0], [4, 0, 0]], [[0, 0, 1]] * 3, 550)
    scene = scene_from_dict({
        "sources": [{"name": "launch", "bundle": bundle}],
        "elements": [_element("camera", "detector", 10, size=[6, 6])],
        "obstacles": [{"name": "wall", "center": [2, 0, 4], "size": [1, 1, 1]}],
    })
    result = trace(scene, record_paths=True)
    measured = hits(scene, result, "camera")
    assert measured.valid.tolist() == [True, False, False]
    assert measured.first_blocker.tolist() == [None, "wall", None]
    assert measured.first_clipped.tolist() == [None, None, "camera"]
    assert measured.reason.tolist() == ["hit", "blocked", "clipped"]
    stats, = measured.grouped(weighting="uniform")
    assert stats.coverage == pytest.approx(1 / 3)
    assert stats.throughput == pytest.approx(1 / 3)
    compact = trace(scene, record_segments=False)
    assert hits(scene, compact, "camera").reason.tolist() == ["hit", "unrecorded", "unrecorded"]
    with pytest.raises(SceneError, match="record_paths"):
        check_path(scene, compact, ["camera"])


def test_split_is_two_paths_sharing_one_launch():
    bundle = RayBundle([[0, 0, 0]], [[0, 0, 1]], 550, ray_ids=["incident"])
    scene = scene_from_dict({
        "sources": [{"name": "launch", "bundle": bundle}],
        "elements": [_element("split", "beamsplitter", 10, diameter=8, reflectance=0.25),
                     _element("forward", "detector", 20, size=[8, 8]),
                     _element("back", "detector", -5, axis=(0, 0, -1), size=[8, 8])],
    })
    other = scene_from_dict({"sources": [{"name": "launch", "bundle": bundle}], "elements": []})
    result = trace_many([other, scene], record_paths=True, block=False)[1]
    forward = check_path(scene, result, ["split", "forward"])
    back = check_path(scene, result, ["split", "back"])
    assert forward.valid.tolist() == back.valid.tolist() == [True]
    assert forward.events.power.tolist() == pytest.approx([0.75])
    assert back.events.power.tolist() == pytest.approx([0.25])
    assert forward.ray_ids.tolist() == back.ray_ids.tolist() == ["incident"]
    assert not check_path(scene, result, ["split", "forward", "back"], strict=False).meets_minimum
    parent_id = result.segment_links["id"][0]
    assert result.segment_links["parent"].tolist() == [-1, parent_id, parent_id]


def test_named_refracting_faces_and_ghost_power():
    bundle = RayBundle([[0, 0, 0]], [[0, 0, 1]], 550, ray_ids=["incident"])
    scene = scene_from_dict({
        "sources": [{"name": "launch", "bundle": bundle}],
        "elements": [_element("window", "lens", 10, diameter=8, material=1.5, thickness=2, r1=np.inf, r2=np.inf),
                     _element("forward", "detector", 20, size=[8, 8]),
                     _element("back", "detector", -5, axis=(0, 0, -1), size=[8, 8])],
    })
    result = trace(scene, block=False, record_paths=True, ghost_order=2)
    first = hits(scene, result, "window", face=0)
    second = hits(scene, result, "window", face="s2")
    np.testing.assert_allclose(first.world, [[0, 0, 9]])
    np.testing.assert_allclose(second.world, [[0, 0, 11]])
    assert first.medium.tolist() == [1]
    assert second.medium.tolist() == [1.5]
    normal_incidence_r = ((1 - 1.5) / (1 + 1.5)) ** 2
    main = check_path(scene, result, [("window", 0), "window.s2", "forward"])
    assert main.valid.tolist() == [True]
    assert main.events.power.tolist() == pytest.approx([(1 - normal_incidence_r) ** 2])
    assert hits(scene, result, "back").valid.tolist() == [False]
    ghost = check_path(scene, result, ["window.s1", "back"], include_ghosts=True)
    assert ghost.valid.tolist() == [True]
    assert ghost.events.ghost_order.tolist() == [1]
    assert ghost.events.power.tolist() == pytest.approx([normal_incidence_r])
    assert ghost.ray_ids.tolist() == main.ray_ids.tolist() == ["incident"]
