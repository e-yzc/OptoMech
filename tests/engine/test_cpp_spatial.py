"""Beamlet neighbour and overlap candidates must preserve the exact Numba order."""

import numpy as np
import pytest

from optomech.engine import spatial

native = pytest.importorskip("_optomech_native")


@pytest.mark.parametrize("k", [1, 7, 130])
@pytest.mark.parametrize("mode", ["random", "ties", "line", "flat", "duplicate"])
def test_neighbours_match_numba(monkeypatch, k, mode):
    rng = np.random.default_rng(912)
    points = rng.normal(size=(119, 4))[:, ::2]
    if mode == "ties":
        points = np.rint(points * 4)
    if mode == "line":
        points[:, 1] = 0
    if mode == "flat":
        points[:, 0] *= 1e-12
    if mode == "duplicate":
        points[:] = 0
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    expected = spatial.nearest(points, k)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    np.testing.assert_array_equal(spatial.nearest(points, k), expected, strict=True)


@pytest.mark.parametrize("dim", [1, 2, 4, 6])
@pytest.mark.parametrize("radius", [0., 1., 20.])
def test_pairs_match_numba(monkeypatch, dim, radius):
    rng = np.random.default_rng(456)
    points = rng.integers(-2, 3, (211, dim))
    points[:, -1] *= 3
    points[1] = points[0]
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    expected = spatial.close_pairs(points, radius)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual = spatial.close_pairs(points, radius, max_pairs=len(expected))
    np.testing.assert_array_equal(actual, expected, strict=True)
    with pytest.raises(OverflowError, match=f"{len(expected)} close pairs"):
        spatial.close_pairs(points, radius, max_pairs=len(expected) - 1)


def test_spatial_checks_buffers():
    pts = np.zeros((4, 2))
    order = np.arange(4)
    out = np.zeros((4, 2), np.int64)
    with pytest.raises(ValueError):
        native.spatial_nearest(pts, 3, out)
    with pytest.raises(ValueError):
        native.spatial_nearest(pts, 2, pts.view(np.int64))
    with pytest.raises(TypeError):
        native.spatial_nearest(pts[::-1], 2, out)
    with pytest.raises(ValueError):
        native.spatial_sweep(pts, order, 1., out)  # six pairs, only four slots
    with pytest.raises(ValueError):
        native.spatial_sweep(pts, order - 1, 1., out)
    with pytest.raises(ValueError):
        native.spatial_sweep(pts, order, 1., pts.view(np.int64))
    pts[1, 1] = np.nan
    with pytest.raises(ValueError):
        native.spatial_nearest(pts, 2, out)
