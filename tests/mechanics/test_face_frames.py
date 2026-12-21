import numpy as np
import pytest

from optomech import mechanics, scene_from_dict, trace
from optomech.engine.kernels import RING
from optomech.geometry import Frame


def test_rotated_frame_round_trip_and_rear_solids():
    f = Frame.from_axis((4, 3, 2), (1, 2, 3), roll_deg=20)
    local = np.array([[2.0, 1.0, 0.0], [1, 3, 8]])
    np.testing.assert_allclose(f.point_to_local(f.point_to_world(local)), local, atol=1e-14)
    np.testing.assert_allclose(f.vector_to_local(f.vector_to_world(local)), local, atol=1e-14)
    for side in (-1, 1):
        rear = mechanics.rear_box("holder", f, (8, 4), 2, side=side)
        np.testing.assert_allclose(f.point_to_local(rear.center), [0, 0, side], atol=1e-14)
        assert rear.size == (8, 4, 2)
    with pytest.raises(ValueError, match="right-handed"):
        Frame((0, 0, 0), ((-1, 0, 0), (0, 1, 0), (0, 0, 1)))


def test_rectangular_mirror_clear_edge_opaque_rim_and_bypass():
    offsets = [1 - 1e-6, 1, 1 + 1e-6, 3, 3 + 1e-6]
    data = {
        "sources": [dict(name="S", type="rays", position=[0, 0, 10], axis=[0, 0, -1], wavelength_nm=500,
                         launch=[dict(offset=[x, 0, 0], direction=[0, 0, 1]) for x in offsets])],
        "elements": [
            dict(name="M", type="mirror", position=[0, 0, 5], axis=[0, 0, 1], footprint=[6, 8],
                 aperture=dict(rectangle=[2, 4]), thickness=2),
            dict(name="Return", type="detector", position=[0, 0, 12], axis=[0, 0, 1], diameter=20),
            dict(name="Bypass", type="detector", position=[0, 0, 2], axis=[0, 0, -1], diameter=20),
        ],
    }
    s = scene_from_dict(data)
    r = trace(s)
    np.testing.assert_array_equal(r.detector_hits["Return"]["ray"], [0, 1])
    np.testing.assert_array_equal(r.seg_ray[r.seg_status == RING], [2, 3])
    np.testing.assert_array_equal(r.detector_hits["Bypass"]["ray"], [4])
    assert mechanics.optic_envelope(s.elements[0]).size == (6, 8, 2)
    s.elements.pop()  # make the rear of the backing accessible
    s.sources[0].position = (0, 0, 0)
    s.sources[0].frame = Frame.from_axis((0, 0, 0), (0, 0, 1)).axes
    r = trace(s)
    np.testing.assert_array_equal(r.seg_ray[r.seg_surface == -2], [0, 1, 2, 3])
    np.testing.assert_allclose(r.seg_end[r.seg_surface == -2, 2], 3)


def test_oriented_blocker_adds_to_generated_hardware_and_yaml_obstacle():
    f = Frame.from_axis((0, 0, 5), (1, 2, 3), roll_deg=30)
    s = scene_from_dict({
        "sources": [dict(name="S", type="rays", position=[0, 0, 0], axis=[0, 0, 1], wavelength_nm=500,
                         launch=[dict(direction=[0, 0, 1])], body=dict(size=[2, 2, 2]))],
        "elements": [dict(name="D", type="detector", position=[0, 0, 10], axis=[0, 0, 1], diameter=20)],
        "obstacles": [dict(name="Keepout", center=[30, 0, 5], size=[3, 4, 2], axes=f.axes)],
    })
    s.extra_blockers.append(mechanics.box_from_frame("Rotated", f, (1, 5, 3)))
    assert {b.owner for b in mechanics.blockers(s)} == {"S", "Rotated", "Keepout"}
    r = trace(s)
    expected_z = 5 - min(h / (2 * abs(a[2])) for h, a in zip((1, 5, 3), f.axes))
    np.testing.assert_allclose(r.seg_end[r.seg_surface == -2, 2], expected_z)
    s.trace_blockers = []
    assert mechanics.blockers(s) == []
