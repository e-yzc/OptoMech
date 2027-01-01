"""Orthogonal analyzer settings, including the return quarter-wave plate."""

import json
from pathlib import Path

import numpy as np
import pytest

from optomech import SceneError, extinction, load_scene, scene_from_dict, trace
from optomech.cli import main
from optomech.parts.fiber import fiber_end
from optomech.scene import set_rays

EXAMPLES = Path(__file__).parents[2] / "examples"


def test_circular_analyzer_floor_and_refinement():
    scene = load_scene(EXAMPLES / "jones_circular.yaml")
    set_rays(scene, 400)
    result = extinction(scene, "input", "analyzer", "pupil", "output", width_mm=10, samples=64, refine=True)
    # Two reflections restore the handedness. The QWP converts this to V.
    # A 10^6 linear analyzer passes one millionth in the orthogonal setting.
    assert result["desired"]["pupil_power"] == pytest.approx(0.25)
    assert result["leakage"]["pupil_power"] == pytest.approx(0.25e-6)
    for key in ("free_space_db", "fiber_db", "reciprocal_fiber_db"):
        assert result[key] == pytest.approx(60, abs=1e-6)
    assert result["enhancement_db"] == pytest.approx(0, abs=1e-6)
    assert result["converged"] and len(result["previous"]) == 3
    assert scene.sources[0].rays == 400
    assert scene.elements[-4].surfaces[0].pol_axis_deg == 90


def test_linear_reciprocal_fibres_reproduce_analyzer_extinction(capsys):
    assert main(["extinction", str(EXAMPLES / "jones_confocal.yaml"), "output", "--source", "input",
                 "--analyzer", "analyzer", "--monitor", "pupil", "--width-mm", "10", "--samples", "96"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "field" and result["converged"] is None
    # The ideal round trip leaves H unchanged. Residual transmission of H
    # by the crossed analyzer scales amplitude uniformly by 10^-3.
    for key in ("free_space_db", "fiber_db", "reciprocal_fiber_db"):
        assert result[key] == pytest.approx(60, abs=1e-6)
    assert result["enhancement_db"] == pytest.approx(0, abs=1e-6)


def test_bad_analyzer():
    scene = load_scene(EXAMPLES / "jones_confocal.yaml")
    with pytest.raises(SceneError, match="polarizer"):
        extinction(scene, "input", "BS", "pupil", "output", width_mm=10)


def test_upstream_monitor_is_rejected():
    scene = load_scene(EXAMPLES / "jones_confocal.yaml")
    with pytest.raises(SceneError, match="analyzer then return"):
        extinction(scene, "input", "analyzer", "return", "output", width_mm=10)


def test_lp01_angular_spectrum_and_legacy_gaussian():
    # The meridional unit vector tilts through theta, the azimuthal one
    # remains fixed. Compare the 3D launch field before any detector rotation.
    axis = np.array([2., 1., 3.])
    axis /= np.linalg.norm(axis)
    source = dict(name="beam", type="gaussian", wavelength_nm=780, waist_diameter=.005,
                  position=[0, 0, 0], axis=axis.tolist(), rays=300, polarization={"linear_deg": 0})
    sensor = dict(name="out", type="detector", diameter=20, position=(10 * axis).tolist(), axis=axis.tolist())

    def launch(**kwargs):
        scene = scene_from_dict(dict(sources=[source | kwargs], elements=[sensor]))
        result = trace(scene)
        frame = np.asarray(scene.sources[0].frame)
        direction = (result.seg_end - result.seg_start) @ frame.T
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        return direction, result.seg_field @ frame.T

    direction, field = launch(polarization_basis="lp01")
    x, y, z = direction.T
    az = np.arctan2(y, x)
    c, s = np.cos(az), np.sin(az)
    radial = np.column_stack((z*c, z*s, -np.hypot(x, y)))
    tangent = np.column_stack((-s, c, np.zeros_like(c)))
    np.testing.assert_allclose(field, c[:, None]*radial - s[:, None]*tangent, atol=1e-13)
    _, default = launch()
    np.testing.assert_allclose(default, launch(polarization_basis="projected_x")[1], atol=1e-14)
    assert np.max(np.abs(field - default)) > 1e-3
    with pytest.raises(SceneError, match="polarization_basis"):
        launch(polarization_basis="invalid")


def test_fibre_launchers_select_the_reciprocal_basis():
    assert load_scene(EXAMPLES / "fiber_ports.yaml").sources[0].reciprocal_basis
    end = fiber_end("780HP", 780, [1, 0, 0], polish="PC", fiber_index=1.45)
    assert end.gaussian_source("s", [0, 0, 0])["polarization_basis"] == "lp01"
