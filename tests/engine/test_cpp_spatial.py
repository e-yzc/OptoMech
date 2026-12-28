"""The close-pair allocation cap and spatial buffer checks."""

import numpy as np
import pytest

from optomech._native import native
from optomech.engine import spatial


def test_pairs_enforce_the_cap_including_coincident_points():
    points = np.array([[1., 0.], [3., 1.], [1., 0.], [1., 0.]])
    pairs = spatial.close_pairs(points, 0., max_pairs=3)
    assert {tuple(sorted(pair)) for pair in pairs} == {(0, 2), (0, 3), (2, 3)}
    with pytest.raises(OverflowError, match="3 close pairs"):
        spatial.close_pairs(points, 0., max_pairs=2)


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
