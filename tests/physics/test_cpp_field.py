"""Compare the compiled Gaussian superposition with the Numba reference on identical inputs."""

import numpy as np
import pytest

from optomech import wave

native = pytest.importorskip("_optomech_native")


@pytest.mark.parametrize("mode", ["scalar", "jones", "paired", "independent"])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("count", [0, 1, 521])
def test_cpp_matches_numba(monkeypatch, mode, grad, count):
    rng = np.random.default_rng(252)
    n = 17
    q = rng.normal(0, .1, (n, 4))[:, ::2]
    p = rng.normal(0, .02, (n, 2))
    opl = rng.uniform(100, 101, n)
    Q = np.tile([[.05 + .01j, .013 - .002j], [.013 - .002j, -.08 + .02j]], (n, 1, 1))
    c = rng.normal(size=n) + 1j * rng.normal(size=n)
    copies = None
    if mode in ("paired", "independent"):
        q, p, opl, Q, c = (np.repeat(x, 2, axis=0) for x in (q, p, opl, Q, c))
        copies = np.tile([0, 1], n)
        if mode == "independent":
            opl[1] += .0001
    pol = None if mode == "scalar" else rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)
    b = wave.Beamlets(q, p, opl, Q, c, 2 * np.pi / .000532, np.ones(len(q)), pol=pol, copy=copies)
    pts = rng.normal(0, .1, (count, 4))[:, ::2]
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    expected, deriv = wave.field(b, pts, grad)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual, gradient = wave.field(b, pts, grad)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    if grad:
        np.testing.assert_allclose(gradient, deriv, rtol=2e-14, atol=2e-13)
    else:
        assert gradient is None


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
