"""Infinity objectives use a nominal circular pupil and the ideal-lens propagation law."""

import json

import pytest

from optomech import geometric_trace, scene_from_dict, summarize, trace
from optomech.parts import catalog
from optomech.scene import SceneError


def bench(number, diameter, f):
    source = dict(name="beam", type="collimated", diameter=diameter, wavelength_nm=633,
                  position=[-50, 0, 0], axis=[1, 0, 0], rays=100)
    optic = dict(name="objective", part=number, position=[0, 0, 0], axis=[1, 0, 0])
    detector = dict(name="sample", type="detector", diameter=5, position=[f, 0, 0], axis=[1, 0, 0])
    return dict(sources=[source], elements=[optic, detector])


@pytest.mark.parametrize("number,tube,mag,na", [
    ("RMS4X", 180, 4, .10), ("RMS10X", 180, 10, .25), ("RMS20X", 180, 20, .40), ("RMS40X", 180, 40, .65),
    ("46-402", 200, 5, .14), ("46-403", 200, 10, .26), ("46-404", 200, 20, .40), ("46-405", 200, 50, .42),
])
def test_infinity_objective(number, tube, mag, na, tmp_path):
    f = tube / mag
    data = bench(number, 1.8 * f * na, f)
    scene = scene_from_dict(data)
    surface = scene.elements[0].surfaces[0]
    assert surface.aperture_radius == pytest.approx(f * na)
    assert surface.focal_length == pytest.approx(f)
    result = summarize(scene, trace(scene), collisions="skipped")
    assert any("ideal objective" in s for s in result["diagnostics"])
    assert result["parts_list"]["items"][0]["part_number"] == number
    path = tmp_path / "objective.yaml"
    path.write_text(json.dumps(data))
    for rep in (result, geometric_trace(path)):
        sample = rep["detectors"]["sample"]
        assert sample["rays"] == 100
        assert sample["rms_radius_mm"] < 1e-8
    # A larger beam must clip at the pupil, even if it fits within the barrel.
    data["sources"][0]["diameter"] = 3 * f * na
    path.write_text(json.dumps(data))
    scene = scene_from_dict(data)
    for rep in (summarize(scene, trace(scene), collisions="skipped"), geometric_trace(path)):
        assert 0 < rep["detectors"]["sample"]["rays"] < 100


def test_objective_model_and_mount_limits(tmp_path):
    data = bench("RMS10X", 6, 18)
    data["elements"][0]["mount"] = {"optic_mount": "LMR1/M"}
    with pytest.raises(SceneError, match="objective thread"):
        scene_from_dict(data)
    r = catalog.load_part("RMS10X")
    with pytest.raises(catalog.CatalogError, match="inconsistent infinity"):
        catalog._check(dict(r, optical=dict(r["optical"], magnification=20)), tmp_path / "bad.yaml")


@pytest.mark.parametrize("pn,tube,mag", [("RMS4X", 180, 4), ("RMS20X", 180, 20),
                                           ("46-403", 200, 10), ("46-405", 200, 50)])
def test_objective_and_tube_lens_magnification(pn, tube, mag):
    # An off-axis point at the front focus images to -y * f_tube / f_objective.
    sample_y = .01
    axis = [1, 0, 0]
    source = dict(name="sample", type="point", half_angle_deg=1, rays=100, wavelength_nm=633,
                  position=[-tube / mag, sample_y, 0], axis=axis)
    objective = dict(name="objective", part=pn, position=[0, 0, 0], axis=axis)
    relay = dict(name="tube", type="ideal_lens", focal_length=tube, diameter=30,
                 position=[100, 0, 0], axis=axis)
    detector = dict(name="image", type="detector", diameter=5, position=[100 + tube, 0, 0], axis=axis)
    scene = scene_from_dict(dict(sources=[source], elements=[objective, relay, detector]))
    image = summarize(scene, trace(scene), collisions="skipped")["detectors"]["image"]
    assert image["rays"] == 100
    assert image["centroid_mm"] == pytest.approx([-mag * sample_y, 0], abs=1e-6)
    assert image["rms_radius_mm"] < 1e-6
