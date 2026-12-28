"""Verify carried axes and reflection counts."""

import numpy as np
import pytest

from optomech._native import native
from optomech.engine import kernels as K
from optomech.engine.trace import _carry


def _inputs(n):
    rng = np.random.default_rng(147)
    v, incoming, outgoing = rng.normal(size=(3, n, 3))
    for vectors in (v, incoming, outgoing):
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    si = np.zeros((2, 3, K.NI), dtype=np.int64)
    si[0, :, K.I_KIND] = [K.KIND["mirror"], K.KIND["phase_mirror"], K.KIND["refract"]]
    si[1] = si[0, ::-1]
    counts = rng.integers(0, 100, n)
    status = rng.choice(np.array([K.CONTINUES, K.DIFFRACTED, K.MONITORED, K.SPLIT], dtype=np.int8), n)
    best = rng.integers(-1, 5, n)  # Includes misses and hardware hits.
    geo = rng.integers(0, 2, n)
    tir = rng.random(n) < .2
    return counts, v, incoming, outgoing, status, best, geo, tir, si


@pytest.mark.parametrize("n", [0, 1, 173, 32771])
def test_turn_counts_reflections_and_transports_the_axes(n):
    args = _inputs(n)
    counts, v, incoming, outgoing, status, best, geo, tir, si = args
    hit = (best >= 0) & (best < si.shape[1])
    kinds = si[geo, np.where(hit, best, 0), K.I_KIND]
    reflected = tir | (hit & np.isin(status, [K.CONTINUES, K.DIFFRACTED])
                       & np.isin(kinds, [K.KIND["mirror"], K.KIND["phase_mirror"]]))
    new_counts, axes = np.empty_like(counts), np.empty_like(v)
    native.turn(*args, new_counts, axes, 3)
    np.testing.assert_array_equal(new_counts, counts + reflected)
    expected = np.empty_like(v)
    native.carry(v, incoming, outgoing, reflected, expected, 1)
    np.testing.assert_array_equal(axes, expected)


def test_degenerate_reflection_and_projection():
    v = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
    directions = np.array([[1., 0., 0.]] * 3)
    reflected = np.array([True, False, False])
    np.testing.assert_array_equal(_carry(v, directions, directions, reflected), v)
    np.testing.assert_array_equal(_carry(v[::-1], directions, directions, False), v[::-1])


def test_turn_checks_indices_and_shapes():
    args = list(_inputs(4))
    count, out = np.empty_like(args[0]), np.empty_like(args[1])
    for bad in (-1, 2):
        args[6][0] = bad
        with pytest.raises(ValueError, match="Geometry"):
            native.turn(*args, count, out, 1)
    args[6][0] = 0
    with pytest.raises(ValueError):
        native.turn(*args, count[:-1], out, 1)
    with pytest.raises(ValueError):
        native.turn(*args, args[0], out, 1)
    with pytest.raises(ValueError):
        native.turn(*args[:-1], np.empty((2, 3, 0), dtype=np.int64), count, out, 1)


def test_carry_rejects_unsafe_buffers():
    _, v, incoming, outgoing, _, _, _, flags, _ = _inputs(4)
    readonly = np.empty_like(v)
    readonly.flags.writeable = False
    unaligned = np.ndarray(v.shape, dtype=v.dtype, buffer=bytearray(v.nbytes + 1), offset=1)
    for out in [v, readonly, unaligned, v.astype(np.float32), v[::-1], v[:-1], np.empty((4, 2))]:
        with pytest.raises((TypeError, ValueError)):
            native.carry(v, incoming, outgoing, flags, out, 1)


def test_parallel_validation():
    args = _inputs(32771)
    counts, v, _, _, _, _, geo, tir, _ = args
    out = np.empty_like(counts), np.empty_like(v)
    geo[-1] = -1
    with pytest.raises(ValueError, match="Geometry"):
        native.turn(*args, *out, 3)
    geo[-1] = 0
    counts[-1] = np.iinfo(np.int64).max
    tir[-1] = True
    with pytest.raises(OverflowError):
        native.turn(*args, *out, 3)


def test_turn_with_no_surfaces_and_degenerate_pairs():
    args = list(_inputs(7))
    counts, v, incoming, outgoing, _, hits, _, tir, si = args
    args[-1] = si[:, :0]
    hits[:] = [-1, 1, 0, 3, 0, -1, 2]
    tir[:] = [True, False, False, True, True, False, True]
    incoming[0] = outgoing[0]
    v[1] = outgoing[1] = [1., 0., 0.]
    v[3] = 0.
    actual = np.empty_like(counts), np.empty_like(v)
    native.turn(*args, *actual, 1)
    np.testing.assert_array_equal(actual[0], counts + tir)
    np.testing.assert_allclose(actual[1][[0, 1, 3]], v[[0, 1, 3]], rtol=1e-15)
