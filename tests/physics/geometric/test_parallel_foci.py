"""Per-ray focus counting with missing differential rays and uneven worker ranges."""

import numpy as np
import pytest

from optomech._native import native
from optomech.wave import count_foci


def test_parallel_foci(monkeypatch):
    # The transverse slopes give line foci at 2 and 4 mm. A segment ending
    # exactly on a focus has yet to cross it.
    n = 16387
    main = np.arange(n, dtype=np.int64)
    nbr = main[:, None] + n * np.arange(1, 5, dtype=np.int64)
    pos = np.zeros((5 * n, 3))
    direc = np.zeros_like(pos)
    direc[:, 2] = 1
    pos[nbr[:, 0], 0] = pos[nbr[:, 1], 1] = 1e-6
    direc[nbr[:, 0], 0] = -0.5e-6
    direc[nbr[:, 1], 1] = -0.25e-6
    t = np.zeros(5 * n)
    t[main] = main % 5 + 1
    found = main % 17 != 0
    nbr[~found] = -1
    expected = (t[main] > 2).astype(np.int64) + (t[main] > 4)
    expected[~found] = 0
    args = (pos, direc, t, main, nbr, found, np.zeros(5 * n), 1e-6, 1e-6, 1e-9)
    for workers in (1, 4):
        monkeypatch.setenv("OPTOMECH_NUM_THREADS", str(workers))
        out = np.full(n, -1, dtype=np.int64)
        count_foci(*args, out)
        np.testing.assert_array_equal(out, expected)
    with pytest.raises(ValueError, match="worker"):
        native.count_foci(*args, out, workers=0)
