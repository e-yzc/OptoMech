"""Gaussian overlap reductions against Numba, including the dense streaming fallback."""

import numpy as np
import pytest

from optomech.wave.beamlets import Beamlets
from optomech.wave.power import _pair_sum, _pair_terms

native = pytest.importorskip("_optomech_native")


def _beamlets(n, polarized):
    rng = np.random.default_rng(120)
    q = rng.normal(.42, .04, (n, 4))[:, ::2]
    p = rng.normal(.01, .001, (n, 2))
    opl = rng.uniform(1, 2, n)
    Q = np.tile([[.05 + .01j, .013 - .002j], [.013 - .002j, -.08 + .02j]], (n, 1, 1))
    if n:
        Q[0] *= .02  # One wide beamlet
        q[-1] += 10  # Far from the others
    c = rng.normal(size=n) + 1j * rng.normal(size=n)
    pol = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape) if polarized else None
    copies = np.arange(n) % 2 if polarized else None
    return Beamlets(q, p, opl, Q, c, 2 * np.pi / .000532, np.ones(n), pol=pol, copy=copies)


@pytest.mark.parametrize("polarized", [False, True])
@pytest.mark.parametrize("paths", [0, 3])
@pytest.mark.parametrize("mode", ["mixed", "dense", "masked", "empty"])
def test_cpp_pair_sum(monkeypatch, polarized, paths, mode):
    n = 0 if mode == "empty" else 160
    b = _beamlets(n, polarized)
    labels = np.arange(n) % paths if paths else np.arange(n)
    mask = support = None
    if mode == "masked":
        mask = np.arange(2 * n)[::2] % 5 == 0
        support = (np.arange(2 * n) % 7)[::2]
    if mode == "dense":
        monkeypatch.setattr("optomech.wave.power.PAIR_BUDGET", 512)
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    expected = _pair_sum(b, labels, paths, mask, support)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual = _pair_sum(b, labels, paths, mask, support)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    if mode == "mixed":
        # The order within each accumulator row must be independent of the thread count.
        monkeypatch.setattr("optomech.wave.power.nb.get_num_threads", lambda: 1)
        np.testing.assert_array_equal(_pair_sum(b, labels, paths, mask, support), actual)


def test_cpp_pair_buffers():
    b = _beamlets(3, False)
    inputs = (b.q.copy(), b.p, b.Q, b.c, *_pair_terms(b), np.ones(3), np.ones(3), b.k)
    mask = np.ones(3, bool)
    args = dict(I=np.array([0]), J=np.array([1]), wide=np.array([2]), narrow=mask, of=mask,
                has_of=False, label=np.arange(3), m=3, support=np.zeros(3, np.int64), cut=25.,
                acc=np.zeros((2, 9), complex), pol=None, workers=1)
    native.pair_kernel(*inputs, **args)
    for invalid in [dict(I=np.array([-1])), dict(J=np.array([3])), dict(wide=np.array([4])),
                    dict(label=np.arange(1, 4)), dict(acc=np.zeros((2, 8), complex)), dict(support=np.arange(2)),
                    dict(m=0, acc=b.c[None, :]), dict(workers=0)]:
        with pytest.raises(ValueError):
            native.pair_kernel(*inputs, **(args | invalid))
    with pytest.raises(TypeError):
        native.pair_kernel(*inputs, **(args | dict(acc=np.zeros((2, 18), complex)[:, ::2])))
