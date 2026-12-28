"""Plane probe boundaries and flux buffer checks."""

from pathlib import Path

import numpy as np
import pytest

from optomech import load_scene, summarize, trace
from optomech._native import native
from optomech.engine import kernels as K
from optomech.engine import trace_power as P


def test_planes_boundary_sides_and_horizon():
    # Start on the plane, stop on it, escape beyond it, miss the extent, or arrive from the back.
    table = np.array([[0., 0., 0., 1., 0., 0., 1., 2., side] for side in (0, 1, -1)])
    pos = np.array([[0., 0., 0.], [-2., 1., 0.], [-3., 2., 0.], [-1., 3., 0.], [1., 0., 0.],
                    [-1.e-9, 0., 0.], [-3., 0., 0.], [-1., 0., 0.]])
    n = len(pos)
    direction = np.tile([1., 0., 0.], (n, 1))
    direction[4, 0] = -1
    entry = np.zeros(n, dtype=np.int64)
    entry[-1] = 1
    hit = np.array([0, 0, -1, -1, 1, 0, 0, 0])
    args = (table, np.array([[0], [0]]), np.array([0, 1]), entry, np.arange(n), np.zeros_like(entry),
            np.arange(1., n + 1), pos, direction, hit, np.full(n, 2.), 4.)
    actual = np.zeros((2, 1, 3, 1, 2))
    native.tally_planes(*args, actual)
    np.testing.assert_array_equal(actual[0, 0, :, 0], [[7, 3], [2, 8], [5, 5]])
    assert not actual[1].any()


def test_achromat_power_by_source_at_the_bounce_limit():
    # At the second bounce the 0.5% front reflection has escaped. Both branches from
    # the cemented interface are still in the glass, independent of wavelength.
    scene = load_scene(Path(__file__).parents[2] / "examples" / "achromat.yaml")
    probe = P.PlaneProbe((10, 0, 0), (1, 0, 0), 100, 100, 1)
    result = trace(scene, ghost_order=1, record_power="summary", power_planes=(probe,), max_bounces=2)
    balances = summarize(scene, result)["power_balance"]
    for i, source in enumerate(scene.sources):
        np.testing.assert_allclose(result.plane_power[i, 0], [[1, 0], [0, .005]])
        assert balances[source.name]["pruned"] == pytest.approx(.995)


def test_flux_rejects_out_of_range_and_unsafe_buffers():
    # Include absorption to exercise the geometry lookup and a split to validate the child index.
    ids, child = np.zeros(2, np.int64), np.array([1])
    args = [np.zeros((3, 3), np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros((2, 5, 3)),
            ids, ids, ids, np.array([K.ABSORBED, K.SPLIT], np.int8), ids, ids, np.ones(2), np.zeros((2, 3)),
            np.array([False, True]), np.array([0., .5]), child, np.array([.5]), child, np.array([True])]
    out = np.zeros((3, 3, 3, 7, P._FLUX_COUNT))
    native.flux_bounce(*args, out)
    assert out.sum() == 1
    for i, value in [(4, -1), (5, -1), (6, 3), (8, 9), (14, len(args[4])), (2, 2)]:
        bad = args.copy()
        bad[i] = np.full_like(args[i], value)
        with pytest.raises(ValueError):
            native.flux_bounce(*bad, out)
    with pytest.raises(TypeError):
        native.flux_bounce(*args, out.astype(np.float32))
    with pytest.raises(ValueError):
        native.flux_bounce(*args[:-1], args[-1][:-1], out)
    args[10] = out.ravel()[:len(args[4])]
    with pytest.raises(ValueError):
        native.flux_bounce(*args, out)
