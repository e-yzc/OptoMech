"""Deterministic inputs and preallocated outputs for production kernels and prototype libraries."""

import ctypes as ct
from functools import partial
from pathlib import Path

import numpy as np


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def turn(n=262144):
    rng = np.random.default_rng(191)
    a = unit(rng.normal(size=(n, 3)))
    b = unit(rng.normal(size=(n, 3)))
    v = unit(np.cross(a, rng.normal(size=(n, 3))))
    count = rng.integers(0, 8, n)
    status = rng.choice([0, 12, 5], n, p=[0.8, 0.1, 0.1])
    hit = rng.integers(-1, 33, n)
    tir = (rng.random(n) < 0.05).astype(np.uint8)
    si = np.zeros((32, 15), np.int64)
    si[:, 0] = np.tile([0, 1, 10, 3], 8)
    # Degenerate reflection and parallel projection exercise both fallbacks.
    a[0] = b[0]
    tir[:2] = [1, 0]
    hit[1] = -1
    v[1] = b[1] = [1, 0, 0]
    return (v, a, b, count, status, hit, tir, si), (np.empty_like(count), np.empty_like(v))


def nearest(n=65536):
    from optomech.engine import kernels as K

    rng = np.random.default_rng(719)
    sf = np.zeros((64, K.NF))
    sf[:, :2] = rng.uniform(-36, 36, (64, 2))
    sf[:, 2] = rng.uniform(5, 150, 64)
    sf[:, 3:12] = np.eye(3).ravel()
    sf[:, K.APRAD] = rng.uniform(2, 8, 64)
    sf[:, K.BR2] = (2 * sf[:, K.APRAD]) ** 2
    sf[:, K.AP_COS] = sf[:, K.WY] = sf[:, K.K1] = 1
    sf[:2, :3] = [0, 0, 2]  # exact tie
    sf[1] = sf[0]
    boxes, tree, order = K.pack_index(sf, np.empty((0, K.NB)))
    assert len(tree)
    pos = np.zeros((n, 3))
    pos[:, :2] = rng.uniform(-40, 40, (n, 2))
    pos = pos[np.argsort(pos[:, 0])]
    dirs = unit(np.column_stack((rng.normal(0, 0.08, (n, 2)), np.ones(n))))
    pos[:3] = 0
    dirs[:3] = [[0, 0, 1], [0, 0, -1], [1, 0, 0]]
    return (pos, dirs, sf, boxes, tree, order, np.inf), (np.empty(n), np.empty(n, np.int64))


def field(n=128**2):
    rng = np.random.default_rng(92)
    axis = np.linspace(-0.4, 0.4, int(np.sqrt(n)))
    pts = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    m = 256
    q = rng.normal(0, 0.12, (m, 2))
    p = rng.normal(0, 0.003, (m, 2))
    opl = rng.uniform(-0.01, 0.01, m)
    mat = np.zeros((m, 2, 2), np.complex128)
    mat[:, 0, 0] = rng.normal(0, 0.01, m) + 0.003j
    mat[:, 1, 1] = rng.normal(0, 0.01, m) + 0.006j
    mat[:, 1, 0] = mat[:, 0, 1] = 0.001 + 0.0005j
    c = (rng.normal(size=m) + 1j * rng.normal(size=m)) / m
    return (pts, q, p, opl, mat, c, 2 * np.pi / 0.000633), (np.empty((n, 1), complex), np.empty((n, 1, 2), complex))


def fibre():
    from optomech import load_scene, trace, wave
    from optomech.wave.field import _grid

    scene = load_scene(Path(__file__).resolve().parents[2] / "examples/fiber_to_fiber.yaml")
    (beam,) = wave.groups(trace(scene, device="cpu").detector_hits["fiber_out"])
    assert beam.pol is None
    pts, _ = _grid(*wave.moments(beam).window, 128)
    arrays = tuple(np.ascontiguousarray(x) for x in (pts, beam.q, beam.p, beam.opl, beam.Q, beam.c))
    return (*arrays, float(beam.k)), (np.empty((len(pts), 1), complex), np.empty((len(pts), 1, 2), complex))


def production(name, args, out):
    import numba as nb

    from optomech.engine import kernels as K
    from optomech.wave.field import _field_sum

    n = len(out[0])
    geo = np.zeros(n, np.int64)
    if name == "turn":
        v, a, b, count, status, hit, tir, si = args
        return partial(K.turn, count, v, a, b, status, hit, geo, tir, si[None], *out)
    if name == "field":
        pts, q, p, opl, mat, c, k = args
        return partial(_field_sum, q, p, opl, mat, c, k, pts, True, *out, None, None)
    pos, dirs, sf, boxes, tree, order, _ = args
    s = len(sf)
    si = np.zeros((1, s, K.NI), np.int64)
    si[:, :, K.I_KIND] = K.KIND["mirror"]
    si[:, :, K.I_SHAPE] = -1
    workers = nb.config.NUMBA_NUM_THREADS
    return partial(
        K.nearest,
        pos,
        dirs,
        geo,
        np.array([s]),
        np.array([0]),
        1e-9,
        True,
        sf[None],
        si,
        np.empty((1, s, 1)),
        np.empty((1, s, 1, 2)),
        np.empty((1, 0, K.NB)),
        boxes[None],
        tree[None],
        order[None],
        np.array([len(tree)]),
        np.empty((workers, s)),
        *out,
        np.empty((0, 0), np.bool_),
        np.empty((workers, 0)),
        np.empty(0, np.int64),
        np.empty(0, np.int64),
    )


def call(fn, params):
    if fn(*params) != 1:
        raise RuntimeError(f"{fn.__name__} failed or trapped")


def native(lib, name, args, out, workers, pool):
    # One shared implementation of scheduling and Python-to-native calls. CDLL releases the GIL.
    fn = getattr(lib, "om_" + name)
    varying = {"nearest": 2, "turn": 7, "field": 1}[name]
    n = len(out[0])
    assert n % (32 * workers) == 0
    chunks = []
    for start in range(0, n, n // workers):
        rows = slice(start, start + n // workers)
        params = []
        for i, arr in enumerate(args + out):
            if isinstance(arr, float):
                params.append(ct.c_double(arr))
                continue
            if i < varying or i >= len(args):
                arr = arr[rows]
            assert arr.flags.c_contiguous and arr.flags.aligned
            params.extend(
                [
                    arr.ctypes.data_as(ct.c_void_p),
                    ct.c_size_t(arr.nbytes // (8 if arr.dtype.kind == "c" else arr.itemsize)),
                ]
            )
        chunks.append(params)
    fn.argtypes = [type(x) for x in chunks[0]]
    fn.restype = ct.c_int32
    if workers == 1:
        return partial(call, fn, chunks[0])

    def dispatch():
        futures = [pool.submit(call, fn, params) for params in chunks]
        for future in futures:
            future.result()

    return dispatch
