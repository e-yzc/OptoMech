"""Segment history preserves the Numba column order, shapes and values."""

import numpy as np
import pytest

from optomech.engine import kernels as K

native = pytest.importorskip("_optomech_native")


def _inputs(n=513, *, pol=True, clipping=True, compact=False, chief=False, report=False):
    rng = np.random.default_rng(1312)
    ent = rng.integers(0, 3, n)
    ray_id = rng.integers(0, 64, n)
    best_k = rng.integers(-1, 6, n)
    best_t = rng.uniform(1., 50., n)
    best_t[best_k < 0] = np.inf
    new_pos = rng.normal(size=(n, 3))
    new_pos[(best_k < 0) | (best_k >= 3)] = np.nan
    return dict(ent=ent, ray_id=ray_id, wl=rng.choice([532., 635., 780.], n), gorder=rng.integers(0, 3, n),
                pos=rng.normal(size=(n, 3)), dirs=rng.normal(size=(n, 3)), best_t=best_t, best_k=best_k,
                new_pos=new_pos, status=rng.integers(0, 13, n, dtype=np.int8), opl=rng.normal(size=n),
                n_med=rng.uniform(1., 2., n), power=rng.random(n),
                first_clip=rng.integers(-1, 3, n if clipping else 0, dtype=np.int32), clipping=clipping,
                S=3, efield=rng.normal(size=(n if pol else 0, 6)), pol=pol, recorded=np.array([True, False, True]),
                chief=chief, chief_keys=np.array([0, 1, 1 << 32, (2 << 32) + 6, (2 << 32) + 14]),
                escape_length=113.7, bounce=8, report=report, compact=compact)


def _check(args):
    reference = K.segments(**args)
    actual = native.segments(**args)
    for j, (a, b) in enumerate(zip(actual, reference, strict=True)):
        np.testing.assert_array_equal(a, b, strict=True, err_msg=f"column {j}")
    return actual


@pytest.mark.parametrize("pol,clipping", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("mode", ["full", "chief", "compact", "report"])
def test_segments_match_numba(mode, pol, clipping):
    args = _inputs(pol=pol, clipping=clipping, chief=mode == "chief", report=mode == "report", compact=mode == "compact")
    cols = _check(args)
    assert len(cols[0]) > 0
    assert (len(cols[0]) > len(cols[9])) == (mode == "compact")
    if pol:
        assert cols[14].view(np.complex128).shape == (len(cols[9]), 3)
    if mode == "report":
        assert not cols[8].any()


@pytest.mark.parametrize("case", ["empty", "no_chiefs", "unrecorded", "all_ghosts"])
def test_empty_columns(case):
    args = _inputs(0 if case == "empty" else 15, compact=True)
    if case == "no_chiefs":
        args.update(chief=True, chief_keys=np.empty(0, dtype=np.int64))
    elif case == "unrecorded":
        args["recorded"][:] = False
    elif case == "all_ghosts":
        args["gorder"][:] = 1
    cols = _check(args)
    assert cols[9].size == 0
    assert cols[14].shape == (0, 6)


def test_stable_history_order_and_owned_buffers():
    args = _inputs(12, compact=True)
    args["ent"][:] = 0
    args["ray_id"] = np.arange(12)
    args["gorder"] = np.tile([1, 0], 6)
    args["best_k"] = np.tile([1, -1, 4], 4)
    args["new_pos"][:] = 0.
    args["best_t"][:] = 1.
    cols = _check(args)
    np.testing.assert_array_equal(cols[3], [5, 11, 1, 7, 3, 9, 2, 8, 4, 10, 0, 6])
    np.testing.assert_array_equal(cols[9][:4], [K.BLOCKED, K.BLOCKED, K.ESCAPED, K.ESCAPED])
    ghost_rays = cols[3][6:]
    del cols
    args["ray_id"][:] = -1
    np.testing.assert_array_equal(ghost_rays, [2, 8, 4, 10, 0, 6])


def test_reject_bad_segments():
    args = _inputs(8, chief=True)
    for key, bad in [
        ("ent", np.full(8, -1)), ("ent", np.full(8, 3)), ("first_clip", args["first_clip"][:0]),
        ("efield", args["efield"][:0]), ("pos", np.empty((8, 4))), ("status", np.zeros(8, dtype=np.int64)),
        ("power", np.ones(16)[::2]), ("chief_keys", np.array([1, 0])), ("S", -1),
    ]:
        with pytest.raises((TypeError, ValueError)):
            native.segments(**{**args, key: bad})
