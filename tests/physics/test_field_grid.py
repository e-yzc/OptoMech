"""Gaussian superposition and transverse derivatives for scalar and Jones fields."""

import numpy as np
import pytest
from physics_bench import det, gaussian

from optomech import scene_from_dict, trace, wave


def analytic_sum(b, points):
    """Each beamlet contributes c exp(ik S) and ik (p + Q delta) times that field."""
    dx, dy = (points[:, None, :] - b.q).transpose(2, 0, 1)
    gx = b.Q[:, 0, 0] * dx + b.Q[:, 0, 1] * dy
    gy = b.Q[:, 0, 1] * dx + b.Q[:, 1, 1] * dy
    phase = b.opl + b.p[:, 0] * dx + b.p[:, 1] * dy + 0.5 * (gx * dx + gy * dy)
    terms = b.c * np.exp(1j * b.k * phase)
    slopes = b.p + np.stack((gx, gy), axis=-1)
    if b.pol is None:
        return terms.sum(1), 1j * b.k * (terms[:, :, None] * slopes).sum(1)
    vectors = terms[:, :, None] * b.pol
    deriv = vectors[:, :, :, None] * slopes[:, :, None, :]
    masks = [b.copy == i for i in np.unique(b.copy)]
    return (np.concatenate([vectors[:, m].sum(1) for m in masks], axis=1),
            1j * b.k * np.concatenate([deriv[:, m].sum(1) for m in masks], axis=1))


def check_sum(b):
    points, _ = wave._grid(.01, -.02, .62, .44, 13)
    expected, gradient = analytic_sum(b, points)
    actual, d = wave.field(b, points, grad=True)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(d, gradient, rtol=2e-14, atol=2e-13)
    value, no_gradient = wave.field(b, points)
    np.testing.assert_array_equal(value, actual)
    assert no_gradient is None
    return value, d


@pytest.mark.parametrize("difference", [None, "q", "p", "opl", "Q", "c", "clipped", "near_dark"])
def test_incoherent_copies_with_coherent_paths(difference):
    # Two interleaved copies of a tilted astigmatic field. Each contains two cancelling paths.
    q = np.tile([.1, -.03], (4, 1))
    p = np.tile([.01, -.02], (4, 1))
    Q = np.tile([[.1 + .2j, -.03 + .04j], [-.03 + .04j, .3 + .4j]], (4, 1, 1))
    pol = np.tile([[1, 0], [.6j, .8]], (2, 1))
    b = wave.Beamlets(q, p, np.full(4, 140.5), Q, np.array([1j, 1j, -1j, -1j]), 90.,
                      np.ones(4), pol=pol, copy=np.array([0, 1, 0, 1]))
    if difference == "clipped":
        b = wave.subset(b, np.array([True, True, True, False]))
    elif difference == "near_dark":
        b.opl[2:] += 1e-10
    elif difference:
        getattr(b, difference).flat[-1] += .001
    value, gradient = check_sum(b)
    if difference != "near_dark":
        np.testing.assert_array_equal(value[:, :2], 0)
        np.testing.assert_array_equal(gradient[:, :2], 0)
    if difference is None:
        np.testing.assert_array_equal(value, 0)
        np.testing.assert_array_equal(gradient, 0)
    else:
        assert np.any(value[:, 2:])


def test_clipped_scalar_field_and_gradient():
    scene = scene_from_dict({"sources": [gaussian(.5, rays=200)], "elements": [det(100, diameter=.8)]})
    b, = wave.groups(trace(scene, wave=True).detector_hits["det"])
    assert 0 < len(b.q) < 200
    check_sum(b)
