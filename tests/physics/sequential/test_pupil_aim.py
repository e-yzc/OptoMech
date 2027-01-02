from copy import deepcopy

import numpy as np
import pytest

from optomech import SceneError, scene_from_dict, trace
from optomech.engine.trace import trace_many
from optomech.scene.aiming import audit_aim
from optomech.scene.derive import Nominal


def test_direct_aim_and_fixed_direction_through_off_axis_detector():
    data = {
        "sources": [
            dict(name="aimed", type="rays", position=[2, 0, 0], axis=[0, 0, 1], wavelength_nm=500,
                 launch=[dict(target_xy=[1, 2]), dict(target_xy=[-2, 1], offset=[1, 2, 0])],
                 aim=dict(target="D")),
            dict(name="fixed", type="rays", position=[0, 0, 0], axis=[0, 0, 1], wavelength_nm=500,
                 launch=[dict(direction=[0, 0, 1])]),
        ],
        "elements": [dict(name="D", type="detector", size=[10, 10], position=[2, 0, 20], axis=[1, 0, 2])],
    }
    nominal = Nominal(data)
    moved = deepcopy(data)
    moved["elements"][0]["position"][0] += 1
    results = trace_many([nominal.scene, nominal.copy(moved), nominal.copy(data), scene_from_dict(moved)])
    positions = [np.column_stack((r.detector_hits["D"]["x"], r.detector_hits["D"]["y"])) for r in results]
    for p, x in zip(positions, (2, 3, 2, 3)):
        # Local +x = world +y, local +y = (-2, 0, 1)/sqrt(5).
        np.testing.assert_allclose(p, [[1, 2], [-2, 1], [0, x * np.sqrt(5) / 2]], atol=1e-11)


def test_non_coplanar_two_reflection_aim_tracks_new_geometry():
    data = {
        "sources": [dict(name="S", type="rays", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=530,
                         launch=[dict(target_xy=[0, 0]), dict(target_xy=[0.5, -0.1], offset=[0.2, 0.4, 0])],
                         aim=dict(target="Stop", via=["M1", "M2"]))],
        "elements": [
            dict(name="M1", type="mirror", position=[10, 0, 0], axis=[-1, 1, 0], diameter=8),
            dict(name="M2", type="mirror", position=[10, 10, 0], axis=[0, -1, 1], diameter=8),
            dict(name="Stop", type="monitor", position=[10, 10, 10], axis=[0, 0, 1], diameter=5),
        ],
    }
    initial = scene_from_dict(data)
    data["elements"][0]["axis"] = [-1, 1, 0.04]
    data["elements"][2]["axis"] = [0.02, 0.1, 1]
    data["sources"][0]["position"] = [-0.1, 0.2, 0.3]
    moved = scene_from_dict(data)
    for scene, r in zip((initial, moved), trace_many([initial, moved], record_paths=True)):
        np.testing.assert_array_equal(r.seg_surface[(r.seg_ray == 0) & (r.seg_surface >= 0)], [0, 1, 2])
        hits = r.detector_hits["Stop"]
        np.testing.assert_allclose(hits["x"], [0, 0.5], atol=1e-11)
        np.testing.assert_allclose(hits["y"], [0, -0.1], atol=1e-11)
        audit = audit_aim(scene, r, "S")
        assert audit.valid.all()
        np.testing.assert_allclose(audit.error_xy, 0, atol=1e-11)
    original = trace(initial)
    np.testing.assert_allclose(original.seg_end[(original.seg_ray == 0) & (original.seg_surface >= 0)],
                               [[10, 0, 0], [10, 10, 0], [10, 10, 10]], atol=1e-11)
    data["sources"][0]["aim"]["via"] = ["Stop"]
    with pytest.raises(SceneError, match="requires planar mirrors"):
        scene_from_dict(data)


def test_aim_does_not_enlarge_physical_monitor_or_assume_it_is_reachable():
    data = {
        "sources": [dict(name="S", type="rays", position=[0, 0, 0], axis=[0, 0, 1], wavelength_nm=500,
                         launch=[dict(target_xy=[0, 0]), dict(target_xy=[1.5, 0])], aim=dict(target="Stop"))],
        "elements": [dict(name="Stop", type="monitor", position=[0, 0, 20], axis=[0, 0, 1], diameter=2)],
    }
    scene = scene_from_dict(data)
    r = trace(scene, record_paths=True)
    np.testing.assert_array_equal(r.detector_hits["Stop"]["ray"], [0])
    np.testing.assert_array_equal(audit_aim(scene, r, "S").reason, ["hit", "clipped"])
    data["elements"].insert(0, dict(name="Wrong", type="monitor", position=[0, 0, 5], axis=[0, 0, 1], diameter=3))
    data["obstacles"] = [dict(name="Wall", center=[0.7, 0, 10], size=[0.2, 1, 1])]
    wrong = scene_from_dict(data)
    np.testing.assert_array_equal(audit_aim(wrong, trace(wrong, record_paths=True), "S").reason,
                                  ["wrong_path", "blocked"])
    data["elements"].pop(0)
    data["elements"][0]["position"][2] = 0
    with pytest.raises(SceneError, match="unreachable geometry for 2 ray"):
        trace(scene_from_dict(data))
