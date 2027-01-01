"""Carry phase, focus and path decisions through ray splitting and reflections."""

from __future__ import annotations

import numpy as np

from .. import wave as wavemod
from .._native import native, workers
from . import kernels as K

# Focus counting (_foci): the regularising imaginary part of the beamlet curvature, per mm (it only keeps the 2 x 2
# complex matrices invertible where a segment starts at a caustic; any small positive value counts the same foci).
_FOCUS_EPS = 1e-9


def _foci(pos, direc, t, ray_id, path, ent, ent_geo, ent_role, curv, eps, gorder) -> np.ndarray:
    """How many line foci each ray of a traced field crosses on its segment from pos along direc to the next object
    (at distance t), (n,) int (0 for rays of the neighbour traces, of no wave source, or whose four neighbours are
    not on the same path).

    The ray's transfer from its launch (from its four neighbour traces, offset in launch x, y and direction x, y, as
    wave.attach takes it at a detector), taken across the ray at the segment's start: positions X and directions Y
    by launch position and direction. Along the segment X(s) = X + s Y (a straight line). A beamlet's A + B Q0 has the
    real part A' = A + c B (c the launch's wavefront curvature, curv; Q0's imaginary part is the beamlet's width), whose
    eigenvalues vanish at the ray's foci: each such zero turns that eigenvalue's phase by pi. So the count is the
    number of eigenvalues mu of (A' + i e B)^-1 (C' + i e D) with 1 + t mu past the imaginary axis (Re < 0): a factor
    of det(A' + s C') = det A' (1 + s mu1)(1 + s mu2) that changes sign within the segment. wave.attach takes the
    branch of each beamlet's sqrt det from it (_focus_signs)."""
    n = pos.shape[0]
    out = np.zeros(n, dtype=np.int64)
    main, nbr, found = native.focus_neighbours(t, ray_id, path, ent, ent_geo, ent_role, gorder)
    if main.size:
        crossed = np.zeros(main.size, dtype=np.int64)
        wavemod.count_foci(pos, direc, t, main, nbr, found, curv, float(eps[0]), float(eps[1]), _FOCUS_EPS, crossed)
        out[main] = crossed
    return out


def detector_jones(field: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Rotate each transverse field to the detector plane along the shortest turn of its ray to the nearer
    normal (+z forward, -z backward). Both inputs are in detector coordinates. This is the xy part of that
    rotation for field perpendicular to direction. Unlike dropping z, it preserves lengths and orthogonality."""
    return native.detector_jones(np.ascontiguousarray(field, dtype=np.complex128),
                                 np.ascontiguousarray(direction, dtype=np.float64))


# Ghost rays carry the surfaces of their first two reflections, packed in VIA_BITS bits each (index + 1; 0: none, or
# a surface past 1022).
VIA_BITS = 10


def unpack_via(via) -> np.ndarray:
    """(n, 2) surface indices of the first two reflections from packed via values (-1: none)."""
    via = np.asarray(via, dtype=np.int64)
    m = (1 << VIA_BITS) - 1
    return np.stack([(via & m) - 1, ((via >> VIA_BITS) & m) - 1], 1)


def _carry(v: np.ndarray, d_in: np.ndarray, d_out: np.ndarray, reflected) -> np.ndarray:
    """Unit vectors v (n, 3), square to rays of direction d_in, carried to their new direction d_out: mirrored in the
    plane of reflection where the ray reflected (its normal is along d_out - d_in), else made square to d_out (exact
    for a ray that goes on undeviated, close to parallel transport where it refracts)."""

    v, d_in, d_out = (np.require(a, dtype=np.float64, requirements=["C", "A"]) for a in (v, d_in, d_out))
    out = np.empty_like(v)
    reflected = np.asarray(reflected, dtype=np.bool_)
    if not reflected.ndim:
        reflected = np.full(v.shape[0], bool(reflected))
    native.carry(v, d_in, d_out, np.ascontiguousarray(reflected), out, workers())
    return out


def _turns(n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI, SF):
    """What a bounce does to the rays' reflection counts and carried launch axes (where a field is traced): the
    counts and axes after it (a mirror that let the ray go on, or total internal reflection, reflected it), and a
    function giving the carried axis in the local x and y of the detector or monitor each ray of a mask met."""

    count, out = np.empty_like(n_refl), np.empty_like(carried)
    native.turn(n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI, count, out, workers())

    def local(mask):  # local = world @ R: x and y are the first two columns of R
        R = SF[geo[mask], best_k[mask], K.R0:K.R0 + 9]
        v = carried[mask]
        return np.stack([v[:, 0] * R[:, 0] + v[:, 1] * R[:, 3] + v[:, 2] * R[:, 6],
                         v[:, 0] * R[:, 1] + v[:, 1] * R[:, 4] + v[:, 2] * R[:, 7]], -1)

    return count, out, local


def child_decisions(ent_geo: np.ndarray, ent_role: np.ndarray):
    # Whether a child is made is decided once per ray, in the entry traced as such, and carried to its neighbour
    # traces by ray id and path key (as wave.attach matches them): a share near min_child_power, met at slightly
    # other angles by the neighbours, then gives every beamlet its four neighbours. decided[g]: the keys of scene g's
    # children decided so far (ray * PATH_MODULUS + child path), sorted, and whether each was made.
    decided: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pending: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_made = True

    def agree(ent, ray_id, made, kids, child_path):
        """made (per child: kids its parent rows, child_path its path keys) with each neighbour trace's child made as
        its ray's own was, where that ray made or dropped a child of the same path; a child its ray never met keeps its
        own decision."""
        nonlocal all_made
        e = ent[kids]
        key = ray_id[kids] * wavemod.PATH_MODULUS + child_path
        own, nb = ent_role[e] == 0, ent_role[e] > 0
        for g in np.unique(ent_geo[e[own]]).tolist():
            mine = own & (ent_geo[e] == g)
            pending.setdefault(g, []).append((key[mine], made[mine]))
        # No child can disagree while every decision is positive. Retain unsorted
        # batches for later, including bounces where only ghosts had children.
        all_made = all_made and bool(made.all())
        if all_made or not nb.any():
            return made
        made = made.copy()
        for g in np.unique(ent_geo[e[nb]]).tolist():
            if g in pending:
                batches = pending.pop(g)
                if g in decided:
                    batches.insert(0, decided[g])
                k0, m0 = (np.concatenate(col) for col in zip(*batches, strict=True))
                order = np.argsort(k0, kind="stable")
                decided[g] = (k0[order], m0[order])
            if g not in decided:
                continue
            theirs = np.nonzero(nb & (ent_geo[e] == g))[0]
            ks, ms = decided[g]
            at = np.minimum(np.searchsorted(ks, key[theirs]), ks.size - 1)
            found = ks[at] == key[theirs]
            made[theirs[found]] = ms[at[found]]
        return made

    return agree
