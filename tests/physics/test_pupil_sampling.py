"""The forward pupil preserves the phase and absolute power of a Gaussian waist."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from physics_bench import gaussian, monitor

from optomech import load_scene, scene_from_dict, trace
from optomech.analysis.diffraction import focus
from optomech.analysis.pupil import sample_pupil
from optomech.scene import SceneError

EXAMPLE = Path(__file__).parents[2] / "examples/plates/pupil.yaml"


def test_power_normalization_and_finite_window_guard():
    scene = load_scene(EXAMPLE)
    scene.sources[0].power = 3
    result = trace(scene, wave=True)
    pupil = sample_pupil(scene, result, "pupil", source="green", width_mm=8, samples=64)
    assert pupil.metadata["origin_mm"] == [50, 0, 0]
    assert pupil.wavelength_nm == 532
    assert np.sum(np.abs(pupil.field)**2) * pupil.pitch_mm**2 == pytest.approx(3., rel=.001)
    with pytest.raises(SceneError, match="captures"):
        sample_pupil(scene, result, "pupil", source="green", width_mm=.5, samples=64)


@pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")
def test_gaussian_focus_and_exact_rectangular_transmission():
    scene = load_scene(EXAMPLE)
    p = sample_pupil(scene, trace(scene, wave=True), "pupil", source="green", width_mm=8)
    options = dict(pitch_mm=p.pitch_mm, wavelength_nm=p.wavelength_nm, focal_length_mm=100, padding=4)
    clear = focus(p.field, **options)
    waist = .000532 * 100 / math.pi
    assert clear.irradiance.max() == pytest.approx(2/(math.pi*waist**2), rel=.005)
    assert clear.encircled_energy(.02) == pytest.approx(1-math.exp(-2*(.02/waist)**2), abs=.01)
    slit = focus(p.field, slit_mm=(1, 4), **options)
    assert slit.transmitted_power == pytest.approx(math.erf(1/math.sqrt(2))*math.erf(4/math.sqrt(2)), abs=.001)
    assert slit.power == pytest.approx(slit.transmitted_power, rel=1e-12)


def test_reject_mixed_return_and_already_clipped_input():
    mirror = dict(name="mirror", type="mirror", position=[20, 0, 0], axis=[-1, 0, 0], diameter=30)
    for elements, message in (([monitor(10), mirror], "forward"), ([monitor(10, diameter=.5)], "intact")):
        scene = scene_from_dict(dict(sources=[gaussian(.5, rays=512)], elements=elements))
        with pytest.raises(SceneError, match=message):
            sample_pupil(scene, trace(scene, wave=True), "back", source="src", width_mm=4)


def test_downstream_return_can_automatically_polarize_a_forward_pupil():
    pupil = {**monitor(10, "pupil"), "direction": "forward"}
    mirror = dict(name="M", type="mirror", position=[30, 0, 0], axis=[-1, 0, 0], diameter=30)
    scene = scene_from_dict(dict(sources=[gaussian(.5, rays=200)], elements=[pupil, monitor(20), mirror]))
    result = trace(scene, wave=True)
    assert not scene.polarized and result.unpolarized_interference
    with pytest.raises(SceneError, match="pupil.*scalar"):
        sample_pupil(scene, result, "pupil", source="src", width_mm=4, samples=64)


def test_zero_reflectance_return_leaves_forward_pupil_unchanged():
    mirror = dict(name="M", type="mirror", position=[80, 0, 0], axis=[-1, 0, 0], diameter=40, reflectance=0)
    pupils = []
    for elements in ([monitor(65)], [monitor(65), mirror]):
        scene = scene_from_dict(dict(sources=[gaussian(.5, rays=200)], elements=elements))
        res = trace(scene, wave=True)
        hits = res.detector_hits["back"]
        if len(elements) == 2:
            backward = hits["dir"][:, 2] < 0
            assert backward.any() and not hits["power"][backward].any()
        pupils.append(sample_pupil(scene, res, "back", source="src", width_mm=4, samples=64))
    assert pupils[1].metadata["captured_fraction"] == pytest.approx(1, abs=.001)
    np.testing.assert_allclose(pupils[1].field, pupils[0].field, atol=1e-10)
