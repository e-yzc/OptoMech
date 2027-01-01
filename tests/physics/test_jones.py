"""Analytical ray Jones pupils, with the propagation phase kept separate."""

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, monitor

from optomech import SceneError, scene_from_dict
from optomech.analysis.jones import jones_pupil

_MIRROR = {"name": "M", "type": "mirror", "position": [30, 0, 0], "diameter": 20, "axis": [1, 0, 0]}
_SRC = {**CHIEF_ONLY, "rays": 23, "power": 3, "polarization": {"circular": "right"}}


def test_round_trip_keeps_phase_separate_and_flips_handedness():
    scene = scene_from_dict({"sources": [_SRC], "elements": [monitor(10), _MIRROR]})
    with pytest.raises(SceneError, match="Multiple crossings"):
        jones_pupil(scene, "src", "back")
    pupil = jones_pupil(scene, "src", "back", direction="backward")
    np.testing.assert_allclose(pupil.matrix, np.tile(np.diag([-1, 1]), (23, 1, 1)), atol=1e-14)
    np.testing.assert_allclose(pupil.opl_mm, 50)
    np.testing.assert_allclose(pupil.circular(), np.tile([[0, -1], [-1, 0]], (23, 1, 1)), atol=1e-14)
    assert pupil.powers("R", "L") == pytest.approx((3, 0))
    assert pupil.powers("D", "A") == pytest.approx((3, 0))
    assert scene.sources[0].polarization is not None


def test_fold_includes_coating_phase_and_power():
    mirror = {k: v for k, v in _MIRROR.items() if k != "axis"}
    mirror.update(yaw_deg=135, reflectance={"s": 0.81, "p": 0.25}, sp_phase_deg=90)
    scene = scene_from_dict({"sources": [_SRC], "elements": [mirror, det(30, 20, axis=(0, 1, 0))]})
    pupil = jones_pupil(scene, "src", "det")
    np.testing.assert_allclose(pupil.matrix, np.tile(np.diag([0.5j, -0.9]), (23, 1, 1)), atol=1e-14)
    assert pupil.powers("D", "H") == pytest.approx((3 * 0.25 / 2, 3 * 0.81 / 2))


def test_double_pass_quarter_wave_plate_rotates_linear_light():
    plate = {**_MIRROR, "name": "Q", "type": "waveplate", "position": [20, 0, 0],
             "retardance": "quarter", "fast_axis_deg": 45, "design_wavelength_nm": _SRC["wavelength_nm"]}
    scene = scene_from_dict({"sources": [_SRC], "elements": [monitor(10), plate, _MIRROR]})
    pupil = jones_pupil(scene, "src", "back", direction="backward")
    assert pupil.powers("H", "V") == pytest.approx((3, 0))


def test_ideal_polarizer_zero_column_and_clipped_samples():
    polarizer = {**_MIRROR, "type": "polarizer", "transmission_axis_deg": 0, "transmittance": 0.49}
    scene = scene_from_dict({"sources": [CHIEF_ONLY, {**_SRC, "name": "other"}],
                             "elements": [polarizer, det(50, diameter=0.012)]})
    pupil = jones_pupil(scene, "other", "det")
    valid = pupil.valid
    assert 0 < valid.sum() < 23
    np.testing.assert_array_equal(pupil.ray, np.arange(1, 24))
    np.testing.assert_allclose(pupil.matrix[valid, 0, 0], 0.7)
    assert not pupil.present[:, 1].any()
    assert np.isnan(pupil.xy_mm[~valid]).all()
    assert not pupil.matrix[~valid].any()
    assert pupil.powers("R", "H") == pytest.approx((valid.sum() / 23 * 3 * 0.49 / 2, 0))
    with pytest.raises(SceneError):
        pupil.powers("H", [0, 0])


def test_gaussian_probe_uses_launch_weights_and_returns_missing_mask():
    src = dict(name="beam", type="gaussian", waist_diameter=1, power=2, position=[0, 0, 0],
               axis=[1, 0, 0], wavelength_nm=780, rays=200)
    scene = scene_from_dict({"sources": [src], "elements": [monitor(-10), det(10, diameter=1)]})
    pupil = jones_pupil(scene, "beam", "det")
    assert 0 < pupil.valid.sum() < 200
    assert pupil.input_power.sum() == pytest.approx(2)
    assert np.ptp(pupil.input_power) > 0
    assert pupil.powers((2, -2j), "R") == pytest.approx((pupil.input_power[pupil.valid].sum(), 0))
    dark = jones_pupil(scene, "beam", "back")
    assert not dark.valid.any()
    assert np.isnan(dark.opl_mm).all()
    assert dark.powers("V", "H") == (0, 0)


@pytest.mark.parametrize("plane", ["monitor", "detector"])
def test_matching_columns_after_a_long_run_of_extinguished_rays(plane):
    # On-axis H is extinguished. The skew ray is the only paired sample.
    # Its two columns follow the same path regardless of their launch order.
    axis = [0, 0, 1]
    elements = [dict(name="P", type="polarizer", diameter=20, position=[0, 0, 5],
                     axis=[.1, 0, 1], transmission_axis_deg=0),
                dict(name="readout", type=plane, diameter=20, position=[0, 0, 10], axis=axis)]
    launch = [dict(direction=axis)] * 17 + [dict(direction=[.1, .1, 1])]

    def sample(rays):
        src = dict(name="s", type="rays", wavelength_nm=780, position=[0, 0, 0], axis=axis, launch=rays)
        return jones_pupil(scene_from_dict(dict(sources=[src], elements=elements)), "s", "readout")

    first = sample(launch[::-1])
    last = sample(launch)
    assert last.present[-1].all() and not last.present[:-1, 0].any()
    np.testing.assert_allclose(last.matrix, first.matrix[::-1], atol=1e-14)
