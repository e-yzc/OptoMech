"""Match neighbouring launches across continuous optical path seams."""

from __future__ import annotations

import math

import numpy as np

from .launch import (
    COPY_SEED,
    PATH_MODULUS,
    PATH_MULTIPLIER,
    RAY_STRIDE,
    Launch,
    _found,
    beamlet_start,
)
from .matrices import _F, _inverse_each


def _other_path(ray: np.ndarray, path: np.ndarray, want: np.ndarray, own: np.ndarray, of_ray: np.ndarray,
                of_path: np.ndarray) -> np.ndarray:
    """For each pair t (want[t]: a ray id; own[t]: a row of (ray, path)), the one row of (of_ray, of_path) where ray
    want[t] arrives by a path that ray[own[t]] does not take here, or -1 where there is none or more than one. Such a
    row is the neighbour across a seam between two paths (a whole-wave phase step), if it is continuous with
    the ray (attach and _arrivals check that)."""
    out = np.full(want.shape[0], -1, dtype=np.int64)
    if not want.size or not of_ray.size:
        return out
    o_other = np.argsort(of_ray, kind="stable")
    s_other = of_ray[o_other]
    lo, hi = np.searchsorted(s_other, want, "left"), np.searchsorted(s_other, want, "right")
    o_mine = np.argsort(ray, kind="stable")
    s_mine = ray[o_mine]
    mlo = np.searchsorted(s_mine, ray[own], "left")
    mhi = np.searchsorted(s_mine, ray[own], "right")
    one = (hi - lo == 1) & (mhi - mlo == 1)  # the usual case: each arrives here once
    c = o_other[np.minimum(lo, s_other.size - 1)]
    out[one] = np.where(of_path[c[one]] != path[own[one]], c[one], -1)
    for t in np.nonzero(~one & (hi > lo))[0].tolist():  # light split on the way: several paths of either ray
        mine = set(path[o_mine[mlo[t]:mhi[t]]].tolist())
        cand = [r for r in o_other[lo[t]:hi[t]].tolist() if int(of_path[r]) not in mine]
        if len(cand) == 1:
            out[t] = cand[0]
    return out


# A launch neighbour that arrives by another path (across a seam) is taken as the same light where the ray's first-
# order map puts it within this share of their launch distance, both measured in the phase space of the beamlet
# (_arrivals); light folded onto itself or bent another way lands many beamlet widths off, and the seam is a cut.
SEAM = 0.5
# ... and where its optical path is the one the ray's predicts (the point characteristic, from their positions and
# directions in the two planes) to this phase, rad, modulo 2 pi: a step in phase across the edge (a plate over half
# the beam) diffracts as an edge does, and is a cut.
SEAM_PHASE = 1e-4
# ... and where the share of its launch power that arrives is the ray's to within this fraction of the larger: an edge
# that stops nothing passes all of both, while a split, a coating over part of the beam or another arm of an
# interferometer that lands in its place (the return beside a splitter that the beam overfills: 0.47 against 0.22)
# passes another share, and is a cut.
SEAM_POWER = 0.05


def _power_match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether two shares of launch power arriving are the same to SEAM_POWER of the larger."""
    return np.abs(a - b) <= SEAM_POWER * np.maximum(np.abs(a), np.abs(b))


def _kinked(L: Launch, local: np.ndarray, J: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Rays that sit on a kink of the optics, where the ray map has no derivative (an axicon's apex: the neighbour
    traces a DIFFERENTIAL away leave on the other side of the cone): the first-order map J would turn the direction
    of one of its launch neighbours that arrives by the same path by more than a direction cosine can change (1),
    which smooth optics do only with a focal length shorter than the spacing of the rays. Such a ray gets no
    beamlet, as one at a caustic does, and its power counts as having none."""
    if L.neighbours.shape[1] == 0:
        return np.zeros(local.shape[0], dtype=np.bool_)
    launch = np.concatenate([L.pos[:, :2], L.dir[:, :2]], 1, dtype=_F)
    result = np.empty(len(local), dtype=np.bool_)
    with np.errstate(invalid="ignore", over="ignore"):
        for a in range(0, len(local), 4096):
            sl = slice(a, a + 4096)
            ids = local[sl]
            turn = np.einsum("mij,mkj->mki", J[sl, 2:, :], launch[L.neighbours[ids]] - launch[ids][:, None])
            result[sl] = (found[sl] & ~(np.abs(turn) <= 1).all(-1)).any(-1)
    return result


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _arrivals(L: Launch, local: np.ndarray, keys: np.ndarray, first: int, state: np.ndarray, J: np.ndarray,
              width: float, wpath: np.ndarray, turned: np.ndarray | None = None, copy: np.ndarray | None = None,
              passed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_found, with the seams between paths: a launch neighbour that does not arrive by the ray's path but by one
    other (that the ray does not take here) is found too where it arrives as the ray's first-order map J puts it: an
    edge of a whole-wave phase plate split the beam into two paths, and the light is continuous across it.
    How far it lands from there, carried back to the launch plane by J^-1, is measured in the phase space of the
    ray's launch beamlet of this width (its Wigner ellipse, as _spread_error), against the neighbours' own distance
    there, and must be within SEAM of it. A fold or a bend at the edge (half a beam turned onto the other: a Lloyd's
    mirror) lands it tens of beamlet widths off in direction. Its optical path from the launch plane (wpath, of each
    row) must also be the ray's, carried by the point characteristic dW = p.dq (here) - p.dq (at launch), to
    SEAM_PHASE modulo a wave, and where the reflections are counted (turned: each row's reflections and splitter
    reflections, from attach's turns), their numbers the ray's: a reflection turns the phase. copy: each row's copy
    of an unpolarized ray in a polarized scene (pol_copy), where there are two: a neighbour is looked for across a
    seam in its own copy only (the other copy's hit of the same ray is another light, on another path key). passed:
    each row's share of its launch power that arrives, where known; across a seam it must be the ray's to SEAM_POWER
    (another arm of an interferometer can land where the ray's map puts it, in phase, by the same reflections, but
    not with the same share of power). Returns found (m, NEIGHBOURS), the row of each, and which were found across a
    seam."""
    found, j = _found(L, local, keys, first)
    seam = np.zeros_like(found)
    mi, mk = np.nonzero(~found)
    if not mi.size:
        return found, j, seam
    ray = local + first
    path = keys - ray * RAY_STRIDE
    nb = L.neighbours[local[mi], mk].astype(np.int64, copy=False)
    if copy is None:
        c = _other_path(ray, path, nb + first, mi, ray, path)
    else:  # each copy apart: ids 2 ray + copy
        ident = ray * 2 + copy
        c = _other_path(ident, path, (nb + first) * 2 + copy[mi], mi, ident, path)
    go = c >= 0
    if go.any():
        mi, mk, nb, c = mi[go], mk[go], nb[go], c[go]
        launch = np.concatenate([L.pos[:, :2], L.dir[:, :2]], 1, dtype=_F)
        ds = launch[nb] - launch[local[mi]]
        r = state[c] - state[mi] - np.einsum("mij,mj->mi", J[mi], ds)
        inv, invertible = _inverse_each(J[mi])
        e = np.einsum("mij,mj->mi", inv, r)
        Q0 = beamlet_start(L, 0.0, local[mi], width)[1]
        k = 2 * math.pi / L.wavelength_mm
        R, I = Q0.real, Q0.imag
        Iinv = np.linalg.inv(I)

        def size(x):  # a launch phase-space step in units of the beamlet's extent there
            dx, v = x[:, :2], x[:, 2:] - np.einsum("mij,mj->mi", R, x[:, :2])
            return np.sqrt(2 * k * (np.einsum("mi,mij,mj->m", dx, I, dx) + np.einsum("mi,mij,mj->m", v, Iinv, v)))

        q0, p0 = launch[:, :2], launch[:, 2:]
        here, there = local[mi], nb
        dW = 0.5 * ((state[mi, 2:] + state[c, 2:]) * (state[c, :2] - state[mi, :2])).sum(-1) \
            - 0.5 * ((p0[here] + p0[there]) * (q0[there] - q0[here])).sum(-1)
        phase = k * (wpath[c] - wpath[mi] - dW)
        phase = np.abs(phase - 2 * math.pi * np.round(phase / (2 * math.pi)))
        near = invertible & np.isfinite(e).all(-1) & (size(e) <= SEAM * size(ds)) & (phase <= SEAM_PHASE)
        if turned is not None:
            near &= (turned[c] == turned[mi]).all(-1)
        if passed is not None:
            near &= _power_match(passed[c], passed[mi])
        seam[mi[near], mk[near]] = True
        j[mi[near], mk[near]] = c[near]
    return found | seam, j, seam


def _join_pieces(piece: np.ndarray, joins: set[tuple[int, int]]) -> np.ndarray:
    """Name each seam-connected component of one source by its smallest path key."""
    root: dict[int, int] = {}

    def find(x: int) -> int:
        while root.get(x, x) != x:
            x = root[x]
        return x

    for a, b in joins:
        ra, rb = find(a), find(b)
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    keys, inverse = np.unique(piece, return_inverse=True)
    return np.array([find(x) for x in keys.tolist()], dtype=np.int64)[inverse]


# Path keys are taken modulo PATH_MODULUS, each step multiplying by PATH_MULTIPLIER; the copy of a ray seeds its key,
# so the two copies of one path differ by COPY_SEED PATH_MULTIPLIER^s for s steps. These are the differences up to
# 1023 steps.
_SEED_STEPS = {COPY_SEED * pow(PATH_MULTIPLIER, s, PATH_MODULUS) % PATH_MODULUS: s for s in range(1024)}


def _copy_free_paths(ray: np.ndarray, path: np.ndarray, copy: np.ndarray) -> np.ndarray:
    """Each hit's path key without its copy (trace._polarize_launch: the copy seeds the key): the key of copy 0 by the
    same path, found as the key of a copy-0 hit of the same ray that differs from it by COPY_SEED PATH_MULTIPLIER^s. A path that
    no copy-0 ray takes (a polarizer stopped copy 0 there) keeps its key."""
    key = path.astype(np.int64)
    out = key.copy()
    one = copy == 1
    if not one.any():
        return out
    zero = np.nonzero(~one)[0]
    zkey = ray[zero].astype(np.int64) * PATH_MODULUS + key[zero]
    zkey = np.unique(zkey)
    zray = zkey // PATH_MODULUS
    for u in np.unique(key[one]).tolist():
        at = np.nonzero(one & (key == u))[0]
        for r in np.unique(ray[at][:16]).tolist():
            lo, hi = np.searchsorted(zray, [r, r + 1])
            hit = [int(k) % PATH_MODULUS for k in zkey[lo:hi].tolist()
                   if (u - int(k) % PATH_MODULUS) % PATH_MODULUS in _SEED_STEPS]
            if hit:
                out[at] = hit[0]
                break
    return out


def _seam_maps(L: Launch, hits: dict, check: np.ndarray, first: int, J: np.ndarray, sure: np.ndarray,
               across: np.ndarray) -> np.ndarray:
    """Whether the transfer matrices of the hits `check`, some of whose columns came from a neighbour trace that
    arrived by another path (across), are the light's own: each such column within SEAM of the same column at the
    nearest launch neighbour that has a whole J of its own here (sure), by the ray's path or another. A seam that
    adds a whole wave of phase leaves the map continuous; an edge that folds or bends the light does not, and
    the ray keeps no beamlet."""
    out = np.zeros(check.size, dtype=np.bool_)
    ref = np.nonzero(sure)[0]
    if not ref.size:
        return out
    order = np.argsort(hits["ray"][ref], kind="stable")
    rays = hits["ray"][ref][order]
    for t, i in enumerate(check.tolist()):
        for nbr in L.neighbours[int(hits["ray"][i]) - first].tolist():
            lo, hi = np.searchsorted(rays, [nbr + first, nbr + first + 1])
            if hi > lo:
                Jr = J[ref[order[lo]]]
                cols = np.nonzero(across[i])[0]
                d = np.linalg.norm(J[i][:, cols] - Jr[:, cols], axis=0)
                out[t] = bool(np.all(d <= SEAM * np.linalg.norm(Jr[:, cols], axis=0)))
                break
    return out
