"""Compare stable next-bounce assembly, ghost routing and diffraction fields to Numba."""

import numpy as np
import pytest

from optomech.engine import kernels as K

native = pytest.importorskip("_optomech_native")


def _inputs(pol, mode):
    rng = np.random.default_rng(317)
    n = 0 if mode == "empty" else 9
    keep = np.array([True, False, True, True, False, True, True, True, False][:n], bool)
    status = np.array([K.GHOST, K.ESCAPED, K.SPLIT, K.DIFFRACTED, K.BLOCKED, K.GHOST, K.GHOST, K.GHOST,
                       K.DETECTED][:n], np.int8)
    best = np.array([3, -1, 0, 3, 6, 2, 3, 1023, 1][:n], np.int64)
    gorder = np.array([0, 0, 0, 1, 2, 1, 2, 0, 0][:n], np.int64)
    if mode == "sparse":
        best[2] = 8000
    if mode in ("empty", "stopped"):
        keep[:] = False
        par = slot = src = np.empty(0, np.int64)
        rows = 0
    elif mode == "no_orders":
        par = np.array([0, 2, 5, 6, 7])
        slot, src = np.zeros_like(par), -np.ones_like(par)
        rows = 0
    else:
        # Include a tie across the two runs, so the ordinary split must stay first.
        par = np.array([0, 2, 5, 6, 7, 2, 3, 3, 3])
        slot = np.array([0, 0, 0, 0, 0, 0, 1, 4, 7])
        src = np.array([-1, -1, -1, -1, -1, 0, 9, 12, 15])
        rows = 2
    made = np.ones(len(par), bool)
    if mode == "filtered":
        made[1::2] = False
    if mode == "dropped":
        made[:] = False
    orders = (rows, K.NORD_MAX)
    f = n if pol else 0
    return dict(keep=keep, n_keep=int(keep.sum()), par=par, slot=slot, src=src, made=made,
                best_k=best, status=status, via_base=1024, pol=pol, E=5,
                new_pos=rng.normal(size=(n, 3)), new_dir=rng.normal(size=(n, 3)), new_power=rng.random(n),
                new_opl=rng.random(n), new_n=rng.random(n), new_path=rng.integers(0, 50, n), new_last=best.copy(),
                new_field=rng.random((f, 6)), wl=rng.random(n), wi=rng.integers(0, 4, n),
                n_med=rng.random(n), ray_id=np.arange(n), ent=rng.integers(0, 4, n), via=gorder * 3, gorder=gorder,
                pcopy=rng.integers(0, 2, f, dtype=np.int8), child_dir=rng.random((n, 3)), child_power=rng.random(n),
                child_path=rng.integers(0, 50, n), child_field=rng.normal(size=(f, 6)), odir=rng.random((*orders, 3)),
                opow=rng.random(orders), oopl=rng.random(orders), opath=rng.integers(0, 50, orders),
                ofield=rng.random((*orders, 6)))


@pytest.mark.parametrize("pol", [False, True])
@pytest.mark.parametrize("mode", ["empty", "stopped", "no_orders", "mixed", "filtered", "dropped", "sparse"])
def test_regroup_matches_numba(pol, mode):
    args = _inputs(pol, mode)
    expected = K.regroup(*args.values())
    actual = native.regroup(**args)
    assert len(expected) == len(actual) == 18
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b, strict=True)
        assert a.flags.c_contiguous
    made = args["made"]
    par = args["par"][made]
    order = np.lexsort((args["slot"][made], par, args["best_k"][par]))
    np.testing.assert_array_equal(actual[16], par[order])
    assert int(actual[15].sum()) == len(actual[0])


def test_regroup_validates_indices_and_layouts():
    args = _inputs(True, "mixed")
    for invalid in [dict(n_keep=1), dict(via_base=0), dict(E=0), dict(new_field=args["new_field"][:-1]),
                    dict(opath=args["opath"][:1]), dict(status=args["status"][:0])]:
        with pytest.raises(ValueError):
            native.regroup(**(args | invalid))
    for key, value in [("par", -1), ("par", 9), ("src", 16), ("slot", 8), ("ent", -1),
                       ("gorder", np.iinfo(np.int64).max), ("best_k", -1)]:
        invalid = args[key].copy()
        invalid[0] = value
        with pytest.raises(ValueError):
            native.regroup(**(args | {key: invalid}))
    with pytest.raises(TypeError):
        native.regroup(**(args | dict(new_pos=np.zeros((9, 6))[:, ::2])))
