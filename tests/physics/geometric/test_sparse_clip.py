"""Exact clipping diagnostics with one bit per surface."""

import numpy as np
import pytest

from optomech import scene_from_dict
from optomech._native import native
from optomech.engine.batch import pack_batch


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("surfaces", [8, 40, 64, 65])
def test_mask_matches_dense_nearest(monkeypatch, indexed, surfaces):
    source = dict(name="s", type="collimated", position=[0, 0, 0], axis=[1, 0, 0], diameter=2, wavelength_nm=633, rays=1)
    elements = [
        dict(name=f"d{i}", type="detector", position=[i + 1, 0, 0], axis=[1, 0, 0], diameter=2)
        for i in range(surfaces)
    ]
    scene = scene_from_dict(dict(sources=[source], elements=elements))
    # A ray 1.5 mm off-axis clips every remaining aperture. Include a ray
    # starting just before the final detector so bit 63 alone can be set.
    n = 2053
    pos = np.zeros((n, 3))
    pos[:, 1] = 1.5
    pos[1::4, 0] = surfaces - 0.5
    pos[2::4, 1] = 0
    pos[3::4, 1] = 3
    direction = np.zeros_like(pos)
    direction[:, 0] = 1
    geo = np.zeros(n, dtype=np.int64)
    order = (np.arange(n) % 11 == 4).astype(np.int64)
    power = np.geomspace(1, 1e-14, n)

    def run(chunk):
        geometry = pack_batch([scene], {}, False, None, indexed, chunk, True)
        t, k, (counts, weights, first, kept) = geometry.nearest(pos, direction, geo, clip=(geo, order, power), E=1)
        return t, k, counts, weights, first, kept

    actual = run(8 * 1057)
    np.testing.assert_array_equal(actual[4][:5], [0, surfaces - 1, -1, -1, -1])
    monkeypatch.delattr(native, "nearest_mask")
    for observed, expected in zip(actual, run(n * surfaces), strict=True):
        np.testing.assert_array_equal(observed, expected)


def test_mask_prism_suppression_and_bounds():
    ids = np.zeros(1, dtype=np.int64)
    counts = np.zeros((1, 40), dtype=np.int64)
    weights = np.zeros_like(counts, dtype=float)
    first = np.full(1, -1, np.int32)
    solid = np.full_like(counts, -1)
    solid[0, :2] = 0

    def reduce_mask(bits):
        return native.clip_reduce_mask(
            np.array([bits], dtype=np.uint64), 0, ids, ids, np.ones(1), ids, ids, True, solid, counts, weights, first
        )

    assert reduce_mask((1 << 1) | (1 << 39)) == 1
    assert first[0] == 39
    assert weights[0, 39] == 1
    assert weights[0, 1] == 0
    with pytest.raises(ValueError, match="mask"):
        reduce_mask(1 << 40)
