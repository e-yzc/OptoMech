"""Native trace flux summaries and finite probes must preserve Numba accumulation order."""

from pathlib import Path

import numpy as np
import pytest

from optomech import load_scene, trace
from optomech.engine import kernels as K
from optomech.engine import trace_power as P

native = pytest.importorskip("_optomech_native")


def _flux(n=600):
    rng = np.random.default_rng(513)
    roles = np.array([0, 0, 1])
    starts = np.array([[0, 10, 20], [0, 15, np.iinfo(np.int64).max], [0, 0, 0]])
    geometry = np.array([0, 1, 0])
    normal = rng.normal(size=(2, 5, 3))
    entry = rng.integers(0, 3, n)
    ray = rng.integers(0, 30, n)
    order = rng.integers(0, 3, n)
    status = rng.choice(np.array([K.ESCAPED, K.ABSORBED, K.DETECTED, K.CONTINUES, K.BLOCKED], dtype=np.int8), n)
    surface = rng.integers(0, 5, n)
    surface[status == K.BLOCKED] = 5
    surface[status == K.ESCAPED] = -1
    last = rng.integers(-1, 5, n)
    power = rng.random(n)
    direction = rng.normal(size=(n, 3))
    keep = status == K.CONTINUES
    new = rng.random(n)
    parent = np.repeat(np.flatnonzero(keep), 2)
    child_power = rng.random(len(parent)) * .05
    child_order = rng.integers(0, 3, len(parent))
    made = rng.random(len(parent)) > .4
    new[::7] = power[::7] * (1 - 1e-13)
    child_power[parent % 7 == 0] = 0
    return (starts, roles, geometry, normal, entry, ray, order, status, surface, last, power, direction,
            keep, new, parent, child_power, child_order, made)


@pytest.mark.parametrize("n", [0, 1, 600, 10123])
def test_exact_flux(n):
    args = _flux(n)
    expected = np.zeros((3, 3, 3, 7, P._FLUX_COUNT))
    actual = expected.copy()
    unresolved = tuple(args[i] for i in (0, 1, 4, 5, 6, 9, 10))
    for _ in range(2):
        P._flux_bounce(*args, expected)
        native.flux_bounce(*args, actual)
        np.testing.assert_array_equal(actual, expected, strict=True)
        if n > 1000:
            assert np.all(actual.sum(axis=(0, 1, 2, 3))[P._ABS_FORWARD:] != 0)
        P._flux_unresolved(*unresolved, expected)
        native.flux_unresolved(*unresolved, actual)
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_planes_boundary_sides_and_horizon():
    # Start on the plane, stop on it, escape beyond it, miss the extent, or arrive from the back.
    table = np.array([[0., 0., 0., 1., 0., 0., 1., 2., side] for side in (0, 1, -1)])
    pos = np.array([[0., 0., 0.], [-2., 1., 0.], [-3., 2., 0.], [-1., 3., 0.], [1., 0., 0.],
                    [-1.e-9, 0., 0.], [-3., 0., 0.], [-1., 0., 0.]])
    n = len(pos)
    direction = np.tile([1., 0., 0.], (n, 1))
    direction[4, 0] = -1
    entry = np.zeros(n, dtype=np.int64)
    entry[-1] = 1
    hit = np.array([0, 0, -1, -1, 1, 0, 0, 0])
    args = (table, np.array([[0], [0]]), np.array([0, 1]), entry, np.arange(n), np.zeros_like(entry),
            np.arange(1., n + 1), pos, direction, hit, np.full(n, 2.), 4.)
    expected = np.zeros((2, 1, 3, 1, 2))
    actual = expected.copy()
    P._tally_planes(*args, expected)
    native.tally_planes(*args, actual)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[0, 0, :, 0], [[7, 3], [2, 8], [5, 5]])
    assert not actual[1].any()


def test_power_dispatch(monkeypatch):
    # Three sources, integer probe arguments, strided surface normals and unresolved ghost paths.
    scene = load_scene(Path(__file__).parents[2] / "examples" / "achromat.yaml")
    probes = (P.PlaneProbe((10, 0, 0), (1, 0, 0), 5, 10, 1),)
    options = dict(ghost_order=1, record_power="summary", power_planes=probes, max_bounces=2)
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    expected = trace(scene, **options)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    for name in ("_flux_bounce", "_flux_unresolved", "_tally_planes"):
        monkeypatch.setattr(P, name, lambda *args: pytest.fail("unexpected Numba fallback"))
    actual = trace(scene, **options)
    np.testing.assert_array_equal(actual.plane_power, expected.plane_power, strict=True)
    assert actual.power_events.keys() == expected.power_events.keys()
    for key, column in expected.power_events.items():
        np.testing.assert_array_equal(actual.power_events[key], column, strict=True)


def test_flux_rejects_out_of_range_and_unsafe_buffers():
    args = list(_flux())
    out = np.zeros((3, 3, 3, 7, P._FLUX_COUNT))
    for i, value in [(4, -1), (5, -1), (6, 3), (8, 9), (14, len(args[4])), (2, 2)]:
        bad = args.copy()
        bad[i] = np.full_like(args[i], value)
        with pytest.raises(ValueError):
            native.flux_bounce(*bad, out)
    with pytest.raises(TypeError):
        native.flux_bounce(*args, out.astype(np.float32))
    with pytest.raises(ValueError):
        native.flux_bounce(*args[:-1], args[-1][:-1], out)
    args[10] = out.ravel()[:len(args[4])]
    with pytest.raises(ValueError):
        native.flux_bounce(*args, out)
