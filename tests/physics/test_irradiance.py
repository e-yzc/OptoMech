"""Geometric pixel irradiance from weighted rays and repeated monitor crossings."""

import json
import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, monitor

from optomech import SceneError, scene_from_dict, trace
from optomech.analysis.irradiance import irradiance


def _bench(sources, *elements):
    scene = scene_from_dict({"sources": sources, "elements": list(elements)})
    return scene, trace(scene, record_segments=False)


def test_weighted_pixels_include_both_outer_edges_and_exclude_only_outside_hits():
    # For the displaced 6 x 2 mm window, the lower left and upper right corners are both lit.
    # The third point sits on two internal boundaries and shares its bin with the fourth.
    points = [(-2.5, -0.5, 1), (3.5, 1.5, 2), (-0.5, 0.5, 3), (1, 1, 4), (-3, 0, 5)]
    src = {"name": "spots", "type": "rays", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 633,
           "power": 15, "launch": [{"offset": [x, y, 0], "direction": [0, 0, 1], "power": p} for x, y, p in points]}
    cam = {"name": "cam", "type": "detector", "position": [20, 0, 0], "axis": [1, 0, 0], "size": [8, 4]}
    bench = _bench([src], cam)
    image = irradiance(*bench, "cam", size_mm=[6, 2], center_mm=[0.5, 0.5], bins=[3, 2])
    direct = irradiance(bench[0], None, "cam", size_mm=[6, 2], center_mm=[0.5, 0.5], bins=[3, 2], batch_size=2)
    assert direct == {**image, "diagnostics": []}
    json.dumps(image, allow_nan=False)
    assert image["frame"] == {"origin_mm": [20, 0, 0], "x_axis": [0, 1, 0], "y_axis": [0, 0, 1], "normal": [1, 0, 0]}
    assert image["pixel_size_mm"] == [2, 1]
    np.testing.assert_allclose(image["irradiance_per_mm2"], [[0.5, 0, 0], [0, 3.5, 1]])
    assert image["peak_power_per_mm2"] == pytest.approx(3.5)
    assert image["selected_power"] == pytest.approx(15)
    assert image["binned_power"] == pytest.approx(10)
    assert image["excluded_power"] == pytest.approx(5)
    full = irradiance(*bench, "cam", bins=(4, 4))
    assert full["effective_direction"] == "forward"
    assert full["size_mm"] == [8, 4]
    assert np.sum(full["irradiance_per_mm2"]) * 2 == pytest.approx(15)


def test_monitor_filters_crossings_sources_and_colours_independently():
    mirror = {"name": "M", "type": "mirror", "position": [30, 0, 0], "axis": [-1, 0, 0],
              "diameter": 20, "reflectance": 0.4}
    sources = [{**CHIEF_ONLY, "name": name, "power": p, "wavelength_nm": nm}
               for name, p, nm in (("a", 2, 532), ("b", 3, 633), ("c", 1, 633))]
    bench = _bench(sources, monitor(10), dict(monitor(20, "return"), direction="backward"), mirror)
    for options, power in [({}, 8.4), ({"direction": "forward"}, 6), ({"direction": "backward"}, 2.4),
                           ({"wavelength_nm": 633}, 5.6), ({"source": "b", "direction": "backward"}, 1.2)]:
        image = irradiance(*bench, "back", bins=(1, 1), **options)
        direct = irradiance(bench[0], None, "back", bins=(1, 1), batch_size=1, **options)
        assert direct["binned_power"] == pytest.approx(power)
        assert image["binned_power"] == pytest.approx(power)
        assert image["excluded_power"] == 0
        assert image["irradiance_per_mm2"][0][0] == pytest.approx(power / 400)
    selected = irradiance(*bench, "return", source="b", wavelength_nm=633)
    assert selected["direction"] == "both" and selected["effective_direction"] == "backward"
    assert selected["selected_power"] == pytest.approx(1.2)
    with pytest.raises(SceneError, match="backward"):
        irradiance(*bench, "return", direction="forward")


def test_dark_sensor_uses_active_diameter():
    bench = _bench([CHIEF_ONLY], {**det(20, y=15), "clear_aperture": 6})
    image = irradiance(*bench, "det", bins=(2, 1))
    assert image["size_mm"] == [6, 6]
    assert image["irradiance_per_mm2"] == [[0, 0]]
    assert image["selected_power"] == image["peak_power_per_mm2"] == 0


def test_invalid_requests_are_rejected_before_allocating_a_map():
    bench = _bench([CHIEF_ONLY], det(20))
    with pytest.raises(SceneError, match="detector or monitor"):
        irradiance(*bench, "src")
    for options in ({"bins": [1025, 1024]}, {"bins": [1, 16385]}, {"bins": [0, 4]}, {"bins": [True, 5]},
                    {"bins": [3.5, 1]}, {"size_mm": [-1, 2]}, {"size_mm": [math.nan, 1]}, {"center_mm": [1]},
                    {"center_mm": [math.inf, 0]}, {"center_mm": [1e30, 0]}, {"size_mm": [1e-200, 1e-200]},
                    {"source": "missing"}, {"wavelength_nm": 900}, {"direction": "sideways"}, {"direction": "backward"}):
        with pytest.raises(SceneError):
            irradiance(*bench, "det", **options)


def test_camera_tiles_have_no_seams_or_double_counted_boundary_rays():
    from optomech.analysis.irradiance import sensor_irradiance

    cam = dict(name="cam", part="CS165MU/M", position=[20, 0, 0], axis=[1, 0, 0])
    bench = _bench([CHIEF_ONLY], cam)
    # The on-axis ray belongs only to the top-right of the four pixels touching the sensor centre.
    tile = irradiance(*bench, "cam", pixel_roi=[719, 539, 2, 2])
    full = sensor_irradiance(*bench, "cam")
    np.testing.assert_array_equal(full.values[539:541, 719:721], tile["irradiance_per_mm2"])
    assert full.summary()["power"] == pytest.approx(1)
    assert tile["sensor_pixels"] == [1440, 1080]
    assert tile["pixel_size_mm"] == pytest.approx([.00345, .00345])
    assert tile["center_mm"] == [0., 0.]
    np.testing.assert_allclose(tile["irradiance_per_mm2"], [[0, 0], [0, .00345**-2]])
    for y in (539, 540):
        for x in (719, 720):
            pixel = irradiance(*bench, "cam", pixel_roi=[x, y, 1, 1])
            assert pixel["binned_power"] == int(x == 720 and y == 540)
            assert pixel["binned_power"] + pixel["excluded_power"] == 1
    for roi in ([-1, 0, 2, 2], [0, 1079, 2, 2], [0, 0, 1.0, 2], [0, 0, 0, 1], [1440, 0, 1, 1]):
        with pytest.raises(SceneError, match="pixel_roi"):
            irradiance(*bench, "cam", pixel_roi=roi)
    with pytest.raises(SceneError, match="pixel_roi"):
        irradiance(*bench, "cam", pixel_roi=[0, 0, 1, 1], bins=[1, 1])


def test_sensor_grid_requires_whole_pixels_on_a_rectangular_detector():
    for shape in (dict(diameter=3, pixel_um=10), dict(size=[2, 2]), dict(size=[2, 2], pixel_um=30)):
        cam = dict(name="cam", type="detector", position=[20, 0, 0], axis=[1, 0, 0], **shape)
        with pytest.raises(SceneError, match="pixel_roi"):
            irradiance(*_bench([CHIEF_ONLY], cam), "cam", pixel_roi=[0, 0, 1, 1])
