"""Acousto-optic cells (AOM, AOD): the deflection lambda f / v, the Bragg selectivity eta_max sinc^2(dk L / 2) with
order 0 taking the rest, and a double pass through a cat's eye that returns along the incoming ray."""

import math

import numpy as np
import pytest
from physics_bench import _leaving, _toward

from optomech import scene_from_dict, trace

TEO2 = 4200.0  # m/s, longitudinal sound in TeO2
N_C = 2.26
LENGTH = 10.0  # mm


def _aom(rf_mhz=80.0, velocity=TEO2, efficiency=0.85, order=1, **kw):
    return {"name": "A", "type": "aom", "position": [0, 0, 0], "yaw_deg": 0, "diameter": 5, "rf_mhz": rf_mhz,
            "acoustic_velocity_m_s": velocity, "interaction_length": LENGTH, "crystal_index": N_C,
            "efficiency": efficiency, "order": order, **kw}


def _heading(theta):
    """A direction in the table plane, theta (rad) from +x toward +y: the cell's local x is world +y."""
    return math.cos(theta), math.sin(theta), 0.0


def _bragg_angle(wl_nm, rf_mhz, velocity=TEO2):
    """The angle of incidence (rad, toward -y for order +1) at which order 1 leaves symmetric to the incident ray."""
    return math.asin(wl_nm * 1e-6 * rf_mhz * 1e3 / velocity / 2)


def _orders(res, bounce=1):
    """Power and unit direction of every segment leaving the cell."""
    m = res.seg_bounce == bounce
    d = res.seg_end[m] - res.seg_start[m]
    return res.seg_power[m], d / np.linalg.norm(d, axis=1)[:, None]


@pytest.mark.parametrize("rf_mhz, wl, velocity", [(80.0, 800.0, TEO2), (110.0, 532.0, TEO2), (200.0, 1064.0, 5960.0),
                                                  (40.0, 633.0, 650.0)])
def test_the_diffracted_order_turns_by_lambda_f_over_v(rf_mhz, wl, velocity):
    # The sound is a grating of period v / f: sin(out) - sin(in) = lambda f / v exactly, and at the Bragg angle (in
    # and out symmetric about the axis) the deflection is 2 asin(lambda f / 2 v), lambda f / v to (lambda f / v)^3.
    tb = _bragg_angle(wl, rf_mhz, velocity)
    res = trace(scene_from_dict({"sources": [_toward("s", _heading(-tb), wl)],
                                 "elements": [_aom(rf_mhz, velocity)]}))
    out = _leaving(res, "s")
    a = wl * 1e-6 * rf_mhz * 1e3 / velocity
    assert out[1] - math.sin(-tb) == pytest.approx(a, rel=1e-12)
    deflection = math.atan2(out[1], out[0]) + tb
    assert deflection == pytest.approx(a, rel=a * a)


def test_an_aod_steers_by_its_rf():
    # One cell, the RF swept across its band: the order's direction moves by lambda df / v.
    wl, angle = 633.0, -_bragg_angle(633.0, 80.0)
    sins = []
    for f in (60.0, 80.0, 100.0):
        res = trace(scene_from_dict({"sources": [_toward("s", _heading(angle), wl)], "elements": [_aom(f)]}))
        sins.append(_leaving(res, "s")[1])
    assert np.diff(sins) == pytest.approx([wl * 1e-6 * 20e3 / TEO2] * 2, rel=1e-12)


def _mismatch(t_in, a, wl_nm):
    """dk L / 2 for a ray of in-plane direction cosine t_in and an order that adds a (exact, in air)."""
    t_out = t_in + a
    return math.pi * (math.sqrt(N_C ** 2 - t_out ** 2) - math.sqrt(N_C ** 2 - t_in ** 2)) * LENGTH / (wl_nm * 1e-6)


def _zero_shift(period):
    """How far the first zero of sinc^2 lies from the Bragg incidence, in direction cosine: n_c Lambda / L."""
    return N_C * period / LENGTH


@pytest.mark.parametrize("order", [1, -1])
def test_bragg_selectivity_is_eta_max_sinc_squared_and_order_0_takes_the_rest(order):
    wl, f, eta = 800.0, 80.0, 0.85
    a = order * wl * 1e-6 * f * 1e3 / TEO2  # the order's change of direction cosine
    period = TEO2 / (f * 1e3)
    t_bragg = -a / 2
    # The first zero of sinc^2: dk L = 2 pi, to first order in t^2 / n_c^2 where the incident direction cosine is
    # n_c Lambda / L from the Bragg one (Lambda / L inside the crystal).
    t_zero = t_bragg + _zero_shift(period)
    for t_in, expect in [(t_bragg, eta), (t_zero, 0.0)]:
        res = trace(scene_from_dict({"sources": [_toward("s", _heading(math.asin(t_in)), wl)],
                                     "elements": [_aom(f, order=order, efficiency=eta)]}))
        power, d = _orders(res)
        diffracted = abs(d[:, 1] - t_in - a) < 1e-9
        assert power[diffracted].sum() == pytest.approx(expect, abs=2e-6)
        assert power.sum() == pytest.approx(1.0, abs=1e-12)  # order 0 carries 1 - eta
    # Between the two the share follows sinc^2 of the exact mismatch.
    for t_in in np.linspace(t_bragg - 1.5 * _zero_shift(period), t_bragg + 1.5 * _zero_shift(period), 9):
        res = trace(scene_from_dict({"sources": [_toward("s", _heading(math.asin(t_in)), wl)],
                                     "elements": [_aom(f, order=order, efficiency=eta)]}))
        power, d = _orders(res)
        x = _mismatch(t_in, a, wl)
        expected = eta * (math.sin(x) / x) ** 2 if abs(x) > 1e-12 else eta
        assert power[abs(d[:, 1] - t_in - a) < 1e-9].sum() == pytest.approx(expected, rel=1e-9, abs=1e-15)
        assert power[abs(d[:, 1] - t_in) < 1e-9].sum() == pytest.approx(1 - expected, rel=1e-9)


@pytest.mark.parametrize("detune_mhz", [0.0, 7.0])
def test_a_double_pass_through_a_cats_eye_returns_along_the_incoming_ray(detune_mhz):
    # The cell at the front focus of a lens, a mirror at its back focus: the lens's axis on the order leaving at the
    # cell's design RF. The order is turned back through the cell's point of exit and diffracted again in order 1,
    # so it leaves antiparallel to the incident ray from the point it entered, at any RF (the cat's eye maps an
    # angle a to -a about its axis, and the second diffraction undoes the first). Its power is eta^2 at the Bragg RF.
    wl, f0, focal, eta = 780.0, 80.0, 100.0, 0.8
    tb = _bragg_angle(wl, f0)
    out = _heading(tb)  # the order at f0
    lens = {"name": "L", "type": "ideal_lens", "position": [focal * c for c in out], "axis": list(out),
            "focal_length": focal, "diameter": 20}
    mirror = {"name": "M", "type": "mirror", "position": [2 * focal * c for c in out], "axis": [-c for c in out],
              "diameter": 20}
    incident = _heading(-tb)
    res = trace(scene_from_dict({"sources": [_toward("s", incident, wl)],
                                 "elements": [_aom(f0 + detune_mhz, efficiency=eta), lens, mirror]}))
    back = _leaving(res, "s", bounce=5)  # cell, lens, mirror, lens, cell
    assert back == pytest.approx([-c for c in incident], abs=1e-12)
    m = (res.seg_ray == res.chief_ray_ids["s"]) & (res.seg_bounce == 5)
    assert res.seg_start[m][0] == pytest.approx([0, 0, 0], abs=1e-9)
    # Each pass is as far off its Bragg angle as the other (the mismatch changes sign only): eta(dk)^2.
    x = _mismatch(-math.sin(tb), wl * 1e-6 * (f0 + detune_mhz) * 1e3 / TEO2, wl)
    one = eta * (math.sin(x) / x) ** 2 if detune_mhz else eta
    assert res.seg_power[m][0] == pytest.approx(one * one, rel=1e-9)
    assert (one < 0.99 * eta) == bool(detune_mhz)
