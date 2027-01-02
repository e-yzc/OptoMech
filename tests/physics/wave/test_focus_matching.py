"""Compare beamlet offset matching to a direct lookup by scene, launch and optical path."""

import numpy as np
import pytest

from optomech._native import native


@pytest.mark.parametrize("stride", [1, 4096])
@pytest.mark.parametrize("duplicates", [False, True])
def test_shuffled_beamlet_branches(stride, duplicates):
    # Sparse IDs can share all low bucket bits. Each launch appears on two
    # paths in two scenes, with one role missing from some paths.
    rng = np.random.default_rng(47)
    rows = []
    for scene in range(2):
        for launch in range(67):
            for path in (7, 2**63 - 1):
                for role in range(5):
                    if role == 4 and path == 7 and launch % 3 == 0:
                        continue
                    row = (5 * scene + role, 2**40 + launch * stride, path)
                    rows.append(row)
                    if duplicates and role in (0, 2):
                        rows.append(row)
    rng.shuffle(rows)
    ent, ray_id, path = np.array(rows, dtype=np.int64).T.copy()
    geo = np.repeat(np.arange(2), 5)
    role = np.tile(np.arange(5), 2)
    order = np.zeros_like(ent)
    order[::17] = 1
    t = np.ones(len(rows))
    t[::19] = np.inf

    main = np.flatnonzero((role[ent] == 0) & (order == 0) & np.isfinite(t))
    first = {}
    for i, (e, rid, branch) in enumerate(rows):
        first.setdefault((geo[e], rid, branch, role[e]), i)
    expected = np.array([[first.get((geo[ent[i]], ray_id[i], path[i], r), -1) for r in range(1, 5)] for i in main])
    direct, offsets, complete = native.focus_neighbours(t, ray_id, path, ent, geo, role, order)
    np.testing.assert_array_equal(direct, main, strict=True)
    np.testing.assert_array_equal(offsets, expected, strict=True)
    np.testing.assert_array_equal(complete, (expected >= 0).all(axis=1), strict=True)


def test_offsets_without_direct_rays():
    zero = np.zeros(4, dtype=np.int64)
    direct, offsets, complete = native.focus_neighbours(
        np.ones(4), zero, zero, np.arange(4), zero, np.arange(1, 5), zero
    )
    assert direct.shape == complete.shape == (0,)
    assert offsets.shape == (0, 4)
