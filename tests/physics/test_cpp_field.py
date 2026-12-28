"""Validate Gaussian field buffers before writing."""

import numpy as np
import pytest

from optomech._native import native


def test_cpp_field_checks_buffers():
    pts = np.zeros((3, 2))
    c = np.ones(3, complex)
    args = (pts, pts, np.zeros(3), np.zeros((3, 2, 2), complex), c, 1., pts, False)
    E = np.zeros((3, 1), complex)
    tail = (np.empty((0, 0, 2), complex), None, None, 0, 1)
    with pytest.raises(TypeError):
        native.field_sum(*args, E.real.copy(), *tail)
    with pytest.raises(TypeError):
        native.field_sum(*args, np.zeros((3, 2), complex)[:, :1], *tail)
    with pytest.raises(ValueError):
        native.field_sum(*args, c[:, None], *tail)
    with pytest.raises(ValueError):
        native.field_sum(*args, E[:2], *tail)
    with pytest.raises(ValueError):
        native.field_sum(*args, E, *tail[:-2], 1, 1)
    with pytest.raises(ValueError):
        native.field_sum(pts[:1], *args[1:], E, *tail)
