"""The RMS divergence is the full angle of each ray to the power-weighted mean direction: light travelling back
through a two-way monitor is pi from the forward beam, not folded onto it."""

import math

import numpy as np
import pytest
from physics_bench import run

from optomech.analysis.measures import measure, ray_deviations


def _hits(dirs, power):
    d = np.asarray(dirs, dtype=np.float64)
    d /= np.linalg.norm(d, axis=-1)[:, None]
    n = d.shape[0]
    return {"x": np.zeros(n), "y": np.zeros(n), "dir": d, "power": np.asarray(power, dtype=np.float64),
            "opl": np.zeros(n), "wavelength_nm": np.full(n, 633.0)}


def test_counter_propagating_rays_are_pi_from_the_mean():
    # 75% along +z, 25% back along -z: the mean is +z, the backward share sits pi away -> sqrt(0.25) pi rad.
    hits = _hits([[0, 0, 1], [0, 0, -1]], [0.75, 0.25])
    assert measure(hits, "divergence_rms_mrad")[0] == pytest.approx(1e3 * math.sqrt(0.25) * math.pi, rel=1e-12)


def test_a_tilted_return_is_pi_minus_its_tilt():
    a = 0.01  # rad: the return comes back 10 mrad off the reversed axis
    hits = _hits([[0, 0, 1], [math.sin(a), 0, -math.cos(a)]], [1.0, 1e-9])
    dev = ray_deviations(hits, "divergence_rms_mrad")
    assert np.linalg.norm(dev[1]) == pytest.approx(1e3 * (math.pi - a), rel=1e-9)


def test_one_way_light_keeps_the_arcsin_angle():
    a = 0.02
    hits = _hits([[math.sin(a), 0, math.cos(a)], [-math.sin(a), 0, math.cos(a)]], [1.0, 1.0])
    assert measure(hits, "divergence_rms_mrad")[0] == pytest.approx(1e3 * a, rel=1e-12)


def test_two_way_monitor_reports_the_return():
    # A collimated beam through a two-way monitor onto a mirror of reflectance 1/3 that sends it straight back.
    mon = {"name": "mon", "type": "monitor", "position": [20, 0, 0], "axis": [1, 0, 0], "diameter": 20}
    mirror = {"name": "M", "type": "mirror", "position": [50, 0, 0], "axis": [-1, 0, 0], "diameter": 25,
              "reflectance": 1 / 3}
    d = run([mon, mirror])["detectors"]["mon"]
    assert d["power"] == pytest.approx(4 / 3, rel=1e-5)
    assert d["divergence_rms_mrad"] == pytest.approx(1e3 * math.sqrt(0.25) * math.pi, rel=1e-5)
    assert d["collimated"] is None and d["best_focus_shift_mm"] is None  # not one beam: no focus to give
    assert [row["direction"] for row in d["wavefront_by_path"]] == ["forward", "backward"]
    one_way = run([{**mon, "direction": "forward"}, mirror])["detectors"]["mon"]
    assert one_way["divergence_rms_mrad"] == 0.0
    assert one_way["collimated"] is True


@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_equal_opposing_rays_have_no_preferred_axis(scale):
    # A zero resultant defines no mean. Give each ray pi/2, independent of units and summation order.
    d = np.array([[1, 2, 3], [1, 2, 3], [-1, -2, -3], [-1, -2, -3]])
    power = scale * np.array([0.1, 0.2, 0.15, 0.15])
    for order in [[0, 1, 2, 3], [1, 3, 2, 0], [3, 2, 1, 0]]:
        hits = _hits(d[order], power[order])
        assert measure(hits, "divergence_rms_mrad")[0] == pytest.approx(500 * math.pi, abs=1e-10)
        np.testing.assert_array_equal(measure(hits, "tilt_mrad"), [0, 0])
    # A real imbalance still has a direction at every power scale.
    hits = _hits([[0, 0, 1], [0, 0, -1]], [3 * scale, scale])
    assert measure(hits, "divergence_rms_mrad")[0] == pytest.approx(500 * math.pi)
    np.testing.assert_allclose(np.linalg.norm(ray_deviations(hits, "divergence_rms_mrad"), axis=1),
                               [0, 1000 * math.pi], atol=1e-10)
