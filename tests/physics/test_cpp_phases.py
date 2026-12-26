"""Branch continuity and line foci in both wave phase implementations."""

import numpy as np
import pytest

from optomech.wave import phases

native = pytest.importorskip("_optomech_native")


def test_branch_walk(monkeypatch):
    # Two chains separated by a zero-amplitude beamlet. The brightest root
    # in each keeps its sign, including where adjacent phases differ by pi/2.
    c = np.array([1j, -2j, 0, -1, 2, 1j], dtype=complex)
    start = np.array([0, 1, 3, 5, 7, 9, 10])
    nbr = np.array([1, 0, 2, 1, 3, 2, 4, 3, 5, 4])
    order = np.argsort(-abs(c), kind="stable")
    for mode in ("numba", "cpp"):
        monkeypatch.setenv("OPTOMECH_BACKEND", mode)
        signs = phases._flood_signs(start, nbr, c, order)
        np.testing.assert_array_equal(signs, np.array([-1, 1, 1, -1, 1, 1], dtype=np.int8), strict=True)


@pytest.mark.parametrize("n", [0, 1000])
def test_branch_order(monkeypatch, n):
    # Cycles give multiple routes to each ray. The first one visited wins.
    rng = np.random.default_rng(5)
    c = rng.normal(size=n) + 1j * rng.normal(size=n)
    c[::7] = 0
    start = np.arange(n + 1) * 5
    nbr = rng.integers(max(1, n), size=n * 5)
    order = np.argsort(-abs(c), kind="stable")
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    reference = phases._flood_signs(start, nbr, c, order)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    np.testing.assert_array_equal(phases._flood_signs(start, nbr, c, order), reference, strict=True)


def test_branch_csr_validation():
    c = np.ones(2, dtype=complex)
    order = np.arange(2)
    out = np.empty(2, dtype=np.int8)
    for offsets, neighbours, roots in [([0, 2, 1], [1], order), ([0, 1, 1], [2], order), ([0, 1, 1], [1], [0, -1])]:
        with pytest.raises(ValueError):
            native.flood_signs(np.array(offsets), np.array(neighbours), c, np.array(roots), out)
    with pytest.raises(ValueError, match="disjoint"):
        native.flood_signs(np.array([0, 1, 1]), np.array([1]), c, order, c.view(np.int8)[:2])


def _rays(n):
    main = np.arange(0, n * 5, 5)
    nbr = main[:, None] + np.arange(1, 5)
    return (np.zeros((5*n, 3)), np.zeros((5*n, 3)), np.zeros(5*n), main, nbr,
            np.ones(n, dtype=bool), np.zeros(5*n))


def _counts(monkeypatch, args):
    def run(mode):
        monkeypatch.setenv("OPTOMECH_BACKEND", mode)
        out = np.full(len(args[3]), -1)
        phases.count_foci(*args, 1e-6, 1e-6, 1e-9, out)
        return out

    result = run("cpp")
    np.testing.assert_array_equal(result, run("numba"))
    return result


def test_line_foci(monkeypatch):
    # Parallel z rays with transverse derivatives -1/2 and -1/4 have
    # line foci at 2 and 4 mm. The ray must pass the focus to count it.
    args = _rays(7)
    pos, direction, t, main, nbr, found, _ = args
    t[main] = [1, 2, 3, 4, 5, 5, 5]
    pos[nbr[:, 0], 0] = pos[nbr[:, 1], 1] = 1e-6
    direction[:, 2] = 1
    direction[nbr[:, 0], 0] = -0.5e-6
    direction[nbr[:, 1], 1] = -0.25e-6
    found[-2], nbr[-2] = False, -1
    pos[nbr[-1]] = 0  # singular initial transfer
    np.testing.assert_array_equal(_counts(monkeypatch, args), [0, 0, 1, 1, 2, 0, 0])


def test_oblique_foci(monkeypatch):
    rng = np.random.default_rng(24)
    args = _rays(500)
    pos, direction, t, main, nbr, _, curv = args
    pos[nbr] = rng.normal(scale=1e-6, size=(len(main), 4, 3))
    direction[main] = rng.normal(size=(len(main), 3))
    direction[nbr] = direction[main, None] + rng.normal(scale=1e-6, size=(len(main), 4, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    curv[main] = rng.normal(size=len(main))
    t[main] = rng.uniform(1, 50, size=len(main))
    assert set(_counts(monkeypatch, args)) == {0, 1, 2}


def test_focus_validation():
    args = _rays(1)
    out = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError, match="disjoint"):
        native.count_foci(*args, 1., 1., 1e-9, args[3])
    with pytest.raises(ValueError, match="dimensions"):
        native.count_foci(*args, 1., 1., 1e-9, out[:0])
    args[4][0, 0] = -1
    with pytest.raises(ValueError, match="neighbouring"):
        native.count_foci(*args, 1., 1., 1e-9, out)
