"""Optical path selection for sampled propagation."""

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, monitor, window

from optomech import SceneError, scene_from_dict, trace
from optomech.wave.physical_path import discover, physical_path


def _path(*elements):
    source = dict(CHIEF_ONLY, diameter=2, rays=256)
    scene = scene_from_dict({"sources": [source], "elements": list(elements)})
    return physical_path(scene, trace(scene, wave=False), "src", "det", width_mm=4.)


def test_folded_route_recovers_stops_even_when_chief_is_lost():
    # The first disc absorbs the chief. A ray that passes the iris records no hit there.
    disc = dict(name="disc", type="block", diameter=.4, position=[10, 0, 0], axis=[1, 0, 0])
    mirror = dict(name="M", type="mirror", diameter=10, position=[30, 0, 0], yaw_deg=135)
    iris = dict(name="iris", type="block", aperture={"annulus": [1.5, 10]}, position=[30.1, 20, 0], axis=[0, 1, 0])
    path = _path(iris, det(30, 50, axis=(0, 1, 0)), mirror, monitor(15), disc)
    assert [s.element.name for s in path] == ["disc", "M", "iris", "det"]
    assert [s.distance_mm for s in path] == pytest.approx([10, 20, 20, 30])
    np.testing.assert_allclose(path[2].offset_mm, [-.1, 0, 0], atol=1e-12)


def test_distinguish_bypass_from_passive_monitor():
    # A partial filter gives light two optical paths. A monitor of the same size does not.
    plane = monitor(20, diameter=1)
    assert len(_path(plane, det(40))) == 1
    with pytest.raises(SceneError, match="multiple optical paths"):
        _path(dict(plane, type="filter", transmittance=.5), det(40))


def test_cannot_silently_skip_an_optic_in_the_grid_outside_the_ray_bundle():
    partial = dict(monitor(20, diameter=.2), type="filter", transmittance=.5, position=[20, 1.7, 0])
    with pytest.raises(SceneError, match="may intercept"):
        _path(partial, det(40))


def test_split_needs_ancestry_and_unpruned_children():
    split = dict(name="BS", type="beamsplitter", position=[20, 0, 0], yaw_deg=135, diameter=8, reflectance=.2)
    scene = scene_from_dict(dict(sources=[CHIEF_ONLY], elements=[split, det(50)]))
    with pytest.raises(SceneError, match="record_paths=True"):
        physical_path(scene, trace(scene), "src", "det", width_mm=2)
    with pytest.raises(SceneError, match="min_child_power=0"):
        physical_path(scene, trace(scene, record_paths=True, min_child_power=.3), "src", "det", width_mm=2)


def test_reverse_lens_orders_faces_and_retains_detector_offset():
    path = _path(window(1.5, yaw=180), det(100, y=.01))
    assert [s.surface.name for s in path] == ["W.s2", "W.s1", "det"]
    assert [s.distance_mm for s in path] == pytest.approx([45., 10., 45.])
    np.testing.assert_allclose(path[-1].offset_mm, [0., -.01, 0.], atol=1e-12)


def test_mesh_route_follows_tilted_reverse_plate_and_refuses_hidden_stop():
    plate = dict(window(1.5, yaw=175), position=[50, .5, 0])
    elements = [plate, monitor(30), det(100, axis=(1, .1, 0))]

    def faces():
        scene = scene_from_dict(dict(sources=[CHIEF_ONLY], elements=elements))
        return discover(scene, trace(scene, record_paths=True), "src", "det").mesh_faces(4., {})

    assert [s.name for s in faces()] == ["W.s2", "W.s1", "det"]
    elements.append(dict(name="iris", type="block", aperture={"annulus": [2, 10]},
                         position=[20, 0, 0], axis=[1, 0, 0]))
    with pytest.raises(SceneError, match="block"):
        faces()
