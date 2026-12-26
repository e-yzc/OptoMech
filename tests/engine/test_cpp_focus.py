"""Check C++ beamlet matching against the Numba implementation."""

import numpy as np
import pytest

from optomech.engine import kernels as K

native = pytest.importorskip("_optomech_native")


def _check(*args):
    expected = K.focus_neighbours(*args)
    actual = native.focus_neighbours(*args)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    return actual


def test_duplicates_missing_offsets_and_scene_isolation():
    # Two direct rows in the first scene share all four offsets, with two candidates for role one.
    # The other scene is missing role four. Ghost, nonfinite and different-path rows are separate.
    ent = np.array([0, 5, 1, 6, 0, 1, 2, 7, 3, 8, 4, 0, 5, 0, 0])
    t = np.ones(len(ent))
    t[-2:] = [np.inf, np.nan]
    path = np.full_like(ent, 42)
    path[11] = 43
    ghosts = np.zeros_like(ent)
    ghosts[12] = 1
    main, nbr, found = _check(t, np.zeros_like(ent), path, ent, np.repeat([0, 1], 5), np.tile(np.arange(5), 2), ghosts)
    np.testing.assert_array_equal(main, [0, 1, 4, 11])
    np.testing.assert_array_equal(found, [True, False, True, False])
    np.testing.assert_array_equal(nbr, [[2, 6, 8, 10], [3, 7, 9, -1], [2, 6, 8, 10], [-1] * 4])


@pytest.mark.parametrize("n", [0, 1, 10001])
def test_shuffled_beamlets(n):
    rng = np.random.default_rng(7)
    ent = rng.integers(0, 15, n)
    t = rng.random(n)
    t[::13] = np.inf
    launches = rng.integers(0, 21, n)
    path = rng.integers(0, 9, n)
    ghosts = rng.integers(0, 3, n)
    _check(t, launches, path, ent, np.repeat(np.arange(3), 5), np.tile(np.arange(5), 3), ghosts)


@pytest.mark.parametrize("entry,role", [(-1, 0), (1, 0), (0, 5), (0, -1)])
def test_invalid_entry_or_role(entry, role):
    z = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(1), z, z, np.array([entry]), z, np.array([role]), z)


def test_invalid_lengths_and_dtypes():
    z = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(2), z, z, z, z, z, z)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(1), z, z, z, z, z[:0], z)
    with pytest.raises(TypeError):
        native.focus_neighbours(np.ones(1), z.astype(np.int32), z, z, z, z, z)
