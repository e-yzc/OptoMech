"""Exercise every surface kind, diffraction slots and packed bounds at the binding."""

import numpy as np
import pytest

from optomech.engine import kernels as K
from optomech.wave.launch import PATH_MODULUS, PATH_MULTIPLIER

native = pytest.importorskip("_optomech_native")


def _inputs(n):
    s = len(K.KIND)
    sf = np.zeros((2, s, K.NF))
    si = np.zeros((2, s, K.NI), np.int64)
    sa = np.zeros((2, s, 4))
    nt = np.ones((2, s, 2, K.NTAB_COLS))
    ss = np.zeros((2, 8, 8))
    si[:, :, K.I_KIND] = np.arange(s)
    sf[:, :, K.R0:K.R0 + 9] = np.eye(3).ravel()
    sf[:, :, K.WY] = 1.
    sf[:, :, K.FOCAL] = 25.
    sf[:, :, K.POL_C:K.POL_X + 1] = [.6, .8, .000133]
    sf[:, :, K.PBS_TS:K.PBS_RP + 1] = [.02, .97, .98, .03]
    nt[:, :, :, K.NT_WL] = [.000532, .000633]
    nt[:, :, :, K.NT_REFL:K.NT_TRANS + 1] = [.4, .6]
    nt[:, K.KIND["refract"], :, 1:3] = [1.5, K.BARE]
    k = K.KIND["split"]
    si[1, k, K.I_SP] = 2
    nt[1, k, :, 1] = 1.5
    nt[1, k, :, K.NT_FILM] = 0.
    si[1, k, K.I_SPEC_OFFSET] = 2
    ss[1, ::2, 2:] = np.sqrt(.5)
    k = K.KIND["mirror"]
    si[1, k, K.I_NSPEC] = 2
    sf[1, k, K.SPEC:K.SPEC + 2] = [.25, 1.]
    ss[1, :2, :2] = [[.0005, .0007], [.65, .93]]
    k = K.KIND["filter"]
    si[1, k, K.I_PROF:K.I_NPROF + 1] = [K.PROFILE["table"], 2]
    sa[1, k] = [0., 1., .8, .3]
    for k in (K.KIND["phase"], K.KIND["phase_mirror"]):
        si[:, k, K.I_NORD] = 3
        sf[:, k, K.PH_M:K.PH_M + 3] = [0, 1, 4]
        si[:, k, K.I_NPHASE] = 2
        sa[:, k, 2] = 2 * np.pi / .0015
    k = K.KIND["phase_mirror"]
    si[1, k, K.I_BLAZE] = 1
    sf[1, k, K.BL_TAN:K.BL_P + 1] = [.1, .7, .9]
    k = K.KIND["phase"]
    si[1, k, K.I_BLAZE] = K.BRAGG
    si[1, k, K.I_NORD] = 2
    sf[1, k, K.BR_L:K.BR_N + 1] = [1., .8, 1.4]
    rng = np.random.default_rng(842)
    pos = rng.normal(size=(n, 3))
    dirs = np.tile([.28, 0., .96], (n, 1))
    dirs[::3] = [.8, 0., -.6]
    geo = rng.integers(0, 2, n)
    best_k = np.arange(n) % (s + 2) - 1  # includes a miss and a body
    e = np.tile([0., 0., 1., 0., 0., 0.], (n, 1))
    e[::5] = 0.  # untracked ray
    rays = (pos, dirs, geo, rng.random(n), best_k, np.ones(n), rng.random(n), rng.random(n),
            rng.integers(0, 2, n), rng.integers(0, PATH_MODULUS, n))
    return rays, (PATH_MULTIPLIER, PATH_MODULUS, sf, si, sa, nt), ss, e


def _outputs(n, pol):
    # Compare unwritten slots too (child, detector record or order not present).
    def vector(d):
        return np.full((n, d), -9.)

    outputs = (vector(3), vector(3), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, np.int64),
               np.zeros(n, np.int8), vector(3), np.full(n, -9.), np.full(n, -9, np.int64), vector(5),
               np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.int16))
    return outputs + ((vector(6), vector(6)) if pol else ())


def _compare(name, inputs, expected):
    actual = tuple(a.copy() for a in expected)
    with K.PARALLEL:
        getattr(K, name)(*inputs, *expected)
    getattr(native, name)(*inputs, *actual, 3)
    for a, b in zip(actual, expected):
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=2e-14, atol=2e-14)
        else:
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("pol", [False, True])
@pytest.mark.parametrize("n", [0, 5561])
def test_cpp_interactions(n, pol):
    rays, tables, ss, e = _inputs(n)
    args = (*rays, np.ones(n, bool), *tables, ss)
    _compare("interact_pol" if pol else "interact", args + ((e,) if pol else ()), _outputs(n, pol))
    rows = np.flatnonzero(np.isin(rays[4], [K.KIND["phase"], K.KIND["phase_mirror"]]))
    shape = (len(rows), K.NORD_MAX)
    outputs = (np.full(shape, -1, np.int8), np.full((*shape, 3), -9.), np.full(shape, -9.),
               np.full(shape, -9.), np.full(shape, -9, np.int64), np.full((*shape, 6), -9.))
    _compare("orders", (rows, *rays, *tables, e if pol else np.zeros((1, 6)), pol), outputs)


def test_cpp_interact_checks_buffers():
    n = 5
    rays, tables, ss, _ = _inputs(n)
    outputs = _outputs(n, False)
    args = (*rays, np.ones(n, bool), *tables, ss, *outputs, 1)
    for index, invalid in [(2, np.full(n, -1)), (8, np.full(n, 2)), (12, 0), (18, rays[0]),
                           (19, outputs[0]), (20, np.zeros(n - 1)), (32, 0)]:
        with pytest.raises(ValueError):
            native.interact(*args[:index], invalid, *args[index + 1:])
    with pytest.raises(TypeError):
        native.interact(*args[:18], np.zeros((n, 6))[:, ::2], *args[19:])
    si, nt = tables[3], tables[5]
    for col, count in [(K.I_NORD, 9), (K.I_NPHASE, 3), (K.I_NASPH, 5), (K.I_NSPEC, 9),
                       (K.I_SPEC_OFFSET, -1), (K.I_PROF, 4)]:
        si[0, 0, col] = count
        with pytest.raises(ValueError):
            native.interact(*args)
        si[0, 0, col] = 0
    nt[1, K.KIND["split"], 0, K.NT_FILM] = 1.
    with pytest.raises(ValueError):
        native.interact(*args)


def test_cpp_orders_reject_invalid_indices():
    rays, tables, _, e = _inputs(3)
    shape = (1, K.NORD_MAX)
    outputs = (np.zeros(shape, np.int8), np.zeros((*shape, 3)), np.zeros(shape),
               np.zeros(shape), np.zeros(shape, np.int64), np.zeros((*shape, 6)))
    for row in (-1, 0, 3):  # ray zero missed
        with pytest.raises(ValueError):
            native.orders(np.array([row]), *rays, *tables, e, True, *outputs, 1)
