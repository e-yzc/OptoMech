"""Chunked clipping preserves the order of additions and the first clipped surface."""

import numpy as np
import pytest

from optomech._native import native


@pytest.mark.parametrize("prisms", [False, True])
def test_clipping_is_independent_of_chunk_size(prisms):
    rng = np.random.default_rng(477)
    n, surfaces = 1003, 17
    clipped = rng.random((n, surfaces)) < .15
    ent = rng.integers(0, 5, n)
    ghost = rng.integers(0, 3, n)
    power = 10. ** rng.uniform(-15., 0., n)
    geo = rng.integers(0, 3, n)
    best = rng.integers(-1, surfaces + 3, n)
    solid = rng.integers(-1, 4, (3, surfaces)) if prisms else np.full((1, 1), -1)

    def run(chunk):
        counts = np.zeros((5, surfaces), dtype=np.int64)
        weights = np.zeros_like(counts, dtype=float)
        first = np.full(n, -1, dtype=np.int32)
        first[::11] = 7
        kept = sum(native.clip_reduce(clipped[a:a+chunk], a, ent, ghost, power, geo, best, prisms, solid,
                                      counts, weights, first) for a in range(0, n, chunk))
        return counts, weights, first, kept

    for actual, expected in zip(run(93), run(n), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_invalid_clip_buffers():
    ids = np.zeros(2, dtype=np.int64)
    solid = np.full((1, 2), -1)
    counts = np.zeros_like(solid)
    args = [np.ones((2, 2), bool), 0, ids, ids, np.ones(2), ids, ids, True, solid,
            counts, np.zeros_like(counts, dtype=float), np.full(2, -1, np.int32)]
    for i, value in [(1, 1), (2, ids - 1), (5, ids + 1), (8, solid[:, :1]), (9, solid), (11, args[-1][:1])]:
        with pytest.raises(ValueError):
            native.clip_reduce(*args[:i], value, *args[i+1:])
