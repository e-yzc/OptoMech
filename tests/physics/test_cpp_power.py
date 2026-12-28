"""Gaussian overlap buffer layout and bounds."""

import numpy as np
import pytest

from optomech._native import native


def test_cpp_pair_buffers():
    q = np.zeros((3, 2))
    c = np.ones(3, complex)
    inputs = (q, q, np.tile(1j * np.eye(2), (3, 1, 1)), c, q.astype(complex), c, np.ones(3), np.ones(3), 1.)
    mask = np.ones(3, bool)
    args = dict(I=np.array([0]), J=np.array([1]), wide=np.array([2]), narrow=mask, of=mask,
                has_of=False, label=np.arange(3), m=3, support=np.zeros(3, np.int64), cut=25.,
                acc=np.zeros((2, 9), complex), pol=None, workers=1)
    native.pair_kernel(*inputs, **args)
    for invalid in [dict(I=np.array([-1])), dict(J=np.array([3])), dict(wide=np.array([4])),
                    dict(label=np.arange(1, 4)), dict(acc=np.zeros((2, 8), complex)), dict(support=np.arange(2)),
                    dict(m=0, acc=c[None, :]), dict(workers=0)]:
        with pytest.raises(ValueError):
            native.pair_kernel(*inputs, **(args | invalid))
    with pytest.raises(TypeError):
        native.pair_kernel(*inputs, **(args | dict(acc=np.zeros((2, 18), complex)[:, ::2])))
