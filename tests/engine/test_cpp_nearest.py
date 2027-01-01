"""Nearest-object parity across padded scenes, spatial indexes, clipping and monitor ties."""

from pathlib import Path

import numpy as np
import pytest

from optomech import mechanics
from optomech._native import native
from optomech.engine import kernels as K
from optomech.scene import load_scene

EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.fixture(scope="module")
def packed():
    scenes = [load_scene(EXAMPLES / f"{name}.yaml") for name in ("shaped_apertures", "prism_pair", "fiber_to_fiber")]
    geometry = []
    for g, scene in enumerate(scenes):
        surfaces = list(scene.traced_surfaces)
        if g == 0:
            surfaces.append(surfaces[0])  # coincident monitor at the same distance, higher index
            vertices = ((5, 3, 0), (9, 3, 0), (9, 3, 4), (5, 7, 0), (9, 7, 0), (9, 7, 4))
            faces = ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0))
            scene.extra_blockers.append(mechanics.convex_blocker("wedge", vertices, faces))
        geometry.append(K.pack_geometry(surfaces, mechanics.blockers(scene)))
    index = [K.pack_index(p[0], p[4], min_objects=1) for p in geometry]
    return {
        "n_surfaces": np.array([len(p[0]) for p in geometry]),
        "n_bodies": np.array([len(p[4]) for p in geometry]),
        "n_nodes": np.array([len(p[0]) for p in index]),
        **{name: K.stack([p[i] for p in geometry]) for i, name in enumerate(("SF", "SI", "SA", "SP", "BF"))},
        **{name: K.stack([p[i] for p in index]) for i, name in enumerate(("XF", "XI", "XO"))},
    }


def _inputs(packed, n, cull=True, monitors=True, clip=True):
    rng = np.random.default_rng(211)
    geo = np.arange(n) // 13 % 3
    pos = np.zeros((n, 3))
    pos[:, 2] = np.where(geo == 0, 0, 75)
    pos[:, 1:] += rng.normal(0, 8, size=(n, 2))
    pos[::7, 0] = 35  # past the first monitor or inside the optical train
    pos[::11, 2] -= 50  # post and hardware hits
    pos[:1] = 0
    dirs = rng.normal(0, .02, size=(n, 3))
    dirs[:, 0] = 1
    dirs[::5, 1:] = 0
    dirs[1::9, 0] = -1
    pos[1:2], dirs[1:2] = (0, 5, 1), (1, 0, 0)  # wedge face z = x - 5
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    s, b = packed["SF"].shape[1], packed["BF"].shape[1]
    workers = 3
    return dict(**packed, pos=pos, dirs=dirs, geo=geo, eps=1.e-7, cull=cull, scratch=np.empty((workers, s)),
                best_t=np.empty(n), best_k=np.empty(n, dtype=np.int64), clipped=np.ones((n, s), dtype=bool),
                hit_scratch=np.empty((workers, s + b if monitors else 0)),
                coincident=np.full(n + 3 if monitors else 0, -2, dtype=np.int32),
                gorder=(np.arange(n) % 7 == 2).astype(np.int64) if clip else np.empty(0, dtype=np.int64))


@pytest.mark.parametrize("n,cull,monitors,clip", [
    (0, True, False, False), (1, True, True, True), (75, False, True, True),
    (1023, True, False, False), (2051, True, True, True), (1075, False, False, True),
])
def test_nearest_is_independent_of_worker_count(packed, n, cull, monitors, clip):
    args = _inputs(packed, n, cull, monitors, clip)
    if not clip:
        args["n_bodies"] = np.zeros_like(args["n_bodies"])  # index still lists all bodies
    elif n > 1000:
        args["n_nodes"] = args["n_nodes"].copy()
        args["n_nodes"][2] = 0  # mix indexed searches with the direct loop within a run
    reference = {name: value.copy() if isinstance(value, np.ndarray) else value for name, value in args.items()}
    native.nearest(**reference, workers=1)
    if monitors:
        assert reference["coincident"][0] == packed["n_surfaces"][0] - 1
    if n > 1000 and clip:
        assert reference["best_k"][1] >= packed["SF"].shape[1]
        assert reference["best_t"][1] == pytest.approx(6.)
        assert np.any(reference["clipped"][args["gorder"] == 0])
    native.nearest(**args, workers=3)
    for name in ("best_k", "best_t", "coincident", "clipped"):
        np.testing.assert_array_equal(args[name], reference[name], strict=True, err_msg=name)


def test_no_objects(packed):
    args = _inputs(packed, 3, monitors=False)
    for name in ("SF", "SI", "SA", "SP", "BF", "XF", "XI", "XO", "clipped"):
        args[name] = args[name][:, :0]
    for name in ("n_surfaces", "n_bodies", "n_nodes"):
        args[name] = np.zeros_like(args[name])
    native.nearest(**args, workers=1)
    np.testing.assert_array_equal(args["best_k"], -1)
    np.testing.assert_array_equal(args["best_t"], np.inf)


@pytest.mark.parametrize("name,index,value", [
    ("geo", 0, -1), ("n_bodies", 1, -1), ("n_surfaces", 0, 100000), ("n_nodes", 0, 100000),
    ("XI", (0, 0, K.X_SKIP), 0), ("XI", (0, 0, K.X_COUNT), -1), ("XI", (0, 0, K.X_FIRST), -1),
    ("XO", (0, 0), -1), ("SI", (0, 0, K.I_NASPH), 100000), ("SI", (0, 0, K.I_NPOLY), -1),
    ("BF", (1, 0, K.B_FRONT), np.nan), ("BF", (0, 0, K.NB), 100000),
])
def test_invalid_packed_indices(packed, name, index, value):
    args = _inputs(packed, 4)
    args[name] = args[name].copy()
    args[name][index] = value
    with pytest.raises(ValueError):
        native.nearest(**args, workers=1)


def test_reject_unsafe_buffers(packed):
    args = _inputs(packed, 4)
    for key, value in [("best_k", args["geo"]), ("best_t", np.empty(4, dtype=np.float32)),
                       ("best_t", np.empty(8)[::2]), ("scratch", np.empty((1, 0))),
                       ("hit_scratch", np.empty((1, 1))), ("coincident", np.empty(1, dtype=np.int32)),
                       ("clipped", np.empty((3, 1), dtype=bool)), ("pos", np.empty((3, 3)))]:
        with pytest.raises((TypeError, ValueError)):
            native.nearest(**{**args, key: value}, workers=1)
    with pytest.raises(ValueError):
        native.nearest(**args, workers=args["scratch"].shape[0] + 1)


def test_index_refits_after_surfaces_cross_and_keeps_previous_arrays():
    from types import SimpleNamespace

    from optomech.engine.packing import _Posed

    sf = np.zeros((7, K.NF)).view(_Posed)
    sf.nominal = SimpleNamespace(cache={})
    sf[:, K.O] = np.arange(len(sf)) * 10
    sf[:, K.BR2] = 1
    bf = np.empty((0, K.NB))
    first = K.pack_index(sf, bf, min_objects=1, leaf=2)
    original = tuple(a.copy() for a in first)
    sf[:, K.O] = sf[::-1, K.O] + 100
    xf, xi, xo = K.pack_index(sf, bf, min_objects=1, leaf=2)
    for a, b in zip(first, original):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(xi, original[1])
    np.testing.assert_array_equal(xo, original[2])
    for box, node in zip(xf, xi):
        start, count = node[K.X_FIRST], node[K.X_COUNT]
        if count:
            x = sf[xo[start:start + count], K.O]
            assert box[K.X_LO] < x.min() - 1 and box[K.X_HI] > x.max() + 1
    fresh = K.pack_index(np.asarray(sf), bf, min_objects=1, leaf=2)
    np.testing.assert_array_equal(xf[0], fresh[0][0])


def test_index_bounds_rotated_cylinder_and_falls_back_for_unbounded_objects():
    sf = np.empty((0, K.NF))
    bf = np.zeros((1, K.NB))
    bf[0, K.B_AX:K.B_AX + 9] = [0, 1, 0, 0, 0, 1, 1, 0, 0]
    bf[0, K.B_H:K.B_H + 3] = [2, 0, 5]
    bf[0, K.B_ROUND] = 1
    bf[0, K.B_BR2] = 33
    xf, _, _ = K.pack_index(sf, bf, min_objects=1)
    np.testing.assert_allclose(xf[0], [-5, -2, -2, 5, 2, 2], atol=2e-6)
    bf[0, K.B_BR2] = np.inf
    assert all(len(a) == 0 for a in K.pack_index(sf, bf, min_objects=1))
    with pytest.raises(ValueError, match="spatial index"):
        K.pack_index(sf, bf, min_objects=1, leaf=0)


def test_index_keeps_both_radial_extents_of_a_short_lens_cell():
    bf = np.zeros((1, K.NB))
    bf[0, K.B_AX:K.B_AX + 9] = np.eye(3).ravel()
    bf[0, K.B_H:K.B_H + 3] = [1, 8, 8]
    bf[0, K.B_ROUND] = 2  # local x is the bore axis
    bf[0, K.B_BR2] = 129
    bounds, _, _ = K.pack_index(np.empty((0, K.NF)), bf, min_objects=1)
    np.testing.assert_allclose(bounds[0], [-1, -8, -8, 1, 8, 8], atol=2e-6)
