"""Compare the exact per-bounce totals and proposals, including children never launched."""

import numpy as np
import pytest

from optomech._native import native
from optomech.engine import kernels as K


def totals():
    # A single unit added to 2**54 rounds away. Four added together survive.
    return [*(np.zeros((2, 2), dtype=np.int64) for _ in range(4)),
            *(np.full((2, 2), float(2**54)) for _ in range(3)),
            np.zeros((2, 1), dtype=np.int64), np.zeros((2, 1)),
            np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)]


@pytest.mark.parametrize("ghosts", [True, False])
def test_tally(ghosts):
    actual = totals()
    for n in (0, 12, 8, 12):
        rows = np.arange(n)
        status = np.array([K.CONTINUES]*4 + [K.RING, K.FROM_BEHIND, K.DETECTED, K.MONITORED,
                                             K.BLOCKED, K.BLOCKED, K.ESCAPED, K.ESCAPED], dtype=np.int8)[:n]
        args = ((rows > 4).astype(np.int64) * (rows != 10),
                np.array([0]*4 + [1]*4 + [2, 2, -1, -1])[:n], np.ones(n), status,
                np.isin(rows, [6, 9]).astype(np.int64), ghosts, np.arange(2), rows == 5, rows == 1)
        escaped, seen, ghost_seen, stopped = native.tally(*args, *actual)
        if n:
            assert seen.tolist() == ([7] if ghosts else [6, 7])
            assert ghost_seen.tolist() == ([6] if ghosts else [])
            assert escaped.tolist() == ([10] if n == 12 else [])
            assert stopped == (2 - int(ghosts) if n == 12 else 0)
    assert actual[0][0, 0] == 12
    assert actual[5][0, 0] == 2**54 + 12


@pytest.mark.parametrize("phased", [True, False])
@pytest.mark.parametrize("n", [0, 8])
def test_offspring(n, phased):
    rows = np.arange(n)
    status = np.array([K.SPLIT, K.GHOST, K.SPLIT, K.MONITORED, K.DIFFRACTED,
                       K.CONTINUES, K.BLOCKED, K.ESCAPED], dtype=np.int8)[:n]
    drows = rows[4:5]
    flags = np.zeros((len(drows), K.NORD_MAX), dtype=np.int8)
    flags[:, [0, 2, -1]] = 1
    threshold = [np.nextafter(.5, 0), .5, np.nextafter(.5, 1)]
    weights = np.zeros(flags.shape)
    weights[:, [0, 2, -1]] = threshold
    args = (status, phased, np.array([1]*6 + [2, -1])[:n], rows + 10, 2, rows % 2, np.ones(n),
            np.full(2, .5), np.resize(threshold, n), rows + 20, drows, flags, weights,
            np.arange(flags.size).reshape(flags.shape))
    result = native.offspring(*args)
    if n:
        np.testing.assert_array_equal(result[-1], [False, False, True]*2)
        with pytest.raises(ValueError):
            native.offspring(*args[:10], np.array([n]), *args[11:])


def test_invalid_totals():
    row = np.zeros(1, dtype=np.int64)
    flag = np.zeros(1, dtype=bool)
    args = (row, row, np.ones(1), np.zeros(1, dtype=np.int8), row, False, np.arange(2), flag, flag)
    out = totals()
    with pytest.raises(ValueError):
        native.tally(*args, out[1], *out[1:])
    with pytest.raises(ValueError):
        native.tally(row, row + 3, *args[2:], *out)
    with pytest.raises(ValueError):
        native.tally(row - 1, *args[1:], *out)
