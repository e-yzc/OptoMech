"""attach: each hit's beamlet at a detector from the neighbour traces (its transfer matrix, width, amplitude and
phase), the launch neighbours that arrive across a seam between paths (_arrivals, _seam_maps), the beam pieces
those seams join, and the edges where the beam was cut."""

from __future__ import annotations

import math

import numpy as np

from .._native import native
from .beamlets import launch_support
from .launch import (
    COPY_SEED,
    OVERLAP,
    PATH_MODULUS,
    PATH_MULTIPLIER,
    RAY_STRIDE,
    Launch,
    _beamlet_spec,
    _found,
    beamlet_start,
    beamlet_widths,
    field_keys,
    footprint,
)
from .matrices import _C, _F, _inverse_each
from .phases import _branch_signs, _focus_signs, _reflection_phase
from .power import kept_shares, launch_shares

# Reuse small residual tensors across width trials. Larger replay pupils
# regenerate tiles so retained scratch stays within the per-hit allowance.
_REPLAY_RESIDUAL_BYTES = 8 * 2**20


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


def _expansion_residuals(L: Launch, local: np.ndarray, keys: np.ndarray, state: np.ndarray, J: np.ndarray,
                         first: int, arrived: tuple[np.ndarray, np.ndarray] | None = None, *, tiled=False):
    """How far each beamlet's ray map departs from its first order: for each of the ray's NEIGHBOURS launch
    neighbours that reaches the detector by the same path, where the neighbour arrives (position and direction
    cosines in the detector plane) less where the ray's transfer matrix J puts it, carried back to the launch plane
    by J^-1 and divided by the square of the neighbours' distance in the launch samples: the second-order part of
    the map, per unit squared footprint, in launch coordinates (m, NEIGHBOURS, 4). Zero for a neighbour that is
    missing here or took another path. arrived: _arrivals' found and rows, where known (a neighbour across a seam
    counts as found)."""
    found, j = _found(L, local, keys, first) if arrived is None else arrived
    launch = np.concatenate([L.pos[:, :2], L.dir[:, :2]], 1)
    sample = np.asarray(L.sample, dtype=_F)
    # Tile rows only, keeping the global neighbour index. The native width
    # search may replay a tile when a trial fails the tilt threshold.
    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def tile(a, stop):
        sl = slice(a, stop)
        ids = local[sl]
        nb = L.neighbours[ids]
        ds = launch[nb] - launch[ids][:, None]
        dd = state[j[sl]] - state[sl, None]
        r = dd - np.einsum("mij,mkj->mki", J[sl], ds)
        inv, invertible = _inverse_each(J[sl])
        e = np.einsum("mij,mkj->mki", inv, r)
        d2 = ((sample[nb] - sample[ids][:, None]) ** 2).sum(-1)
        good = found[sl] & invertible[:, None] & (d2 > 0) & np.isfinite(e).all(-1)
        return np.where(good[..., None], e / np.maximum(d2, 1e-300)[..., None], 0.0)

    if tiled:
        # Width trials visit tiles in ascending order. Cache a fixed prefix
        # rather than evicting each tile just before the next trial needs it.
        cached: dict[tuple[int, int], np.ndarray] = {}
        # Spend at most the 40 bytes per hit freed by compact arrival
        # indices and streamed scores on large pupils.
        remaining = min(_REPLAY_RESIDUAL_BYTES, max(2 * 2**20, 40 * len(local)))

        def replay(a, stop):
            nonlocal remaining
            key = (a, stop)
            if key in cached:
                return cached[key]
            data = tile(a, stop)
            if data.nbytes <= remaining:
                cached[key] = data
                remaining -= data.nbytes
            return data

        return replay
    if len(local) <= 4096:
        return tile(0, len(local))
    result = np.empty((*found.shape, 4), dtype=_F)
    for a in range(0, len(local), 4096):
        result[a:a+4096] = tile(a, a+4096)
    return result


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _spread_error(unit: np.ndarray, Q0: np.ndarray, k: float, reach: float) -> np.ndarray:
    """Each beamlet's spread error, rad: the phase its first-order expansion misses at its edge where the optics
    bend the rays it stands for unevenly (aberration within the beamlet). The second-order part of the ray map at
    the beamlet's reach (unit * reach^2, from _expansion_residuals) is measured against the beamlet's own extent
    in phase space at launch (its Wigner ellipse, from Q0 = R + iI: positions to (2 k I)^-1/2, directions about
    R x to (I / 2 k)^1/2); a direction error that grows as the square of the distance adds a third of that, in
    radians of phase, at the edge. The largest over the neighbours."""
    return native.beamlet_spread(unit, Q0, k, reach)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def differential_maps(hits, neighbours, eps, key, branch, state):
    """Match each launch tree's differential rays before releasing its neighbours."""
    n = len(key)
    J = np.zeros((n, 4, 4), dtype=_F)
    ok = np.ones(n, dtype=np.bool_)
    # At a phase plate edge the offset ray can take another optical path. Accept its column
    # of J only if the launch neighbours agree (_seam_maps). Track these columns in across.
    across = np.zeros((n, 4), dtype=np.bool_)
    for role, other in enumerate(neighbours):
        if other is None:
            ok[:] = False
            break
        okey = field_keys(other, other["ray"])
        if okey.size == 0:
            ok[:] = False
            break
        order = np.argsort(okey, kind="stable")
        okey = okey[order]
        at = np.minimum(np.searchsorted(okey, key), okey.size - 1)
        same = okey[at] == key
        j = order[at]
        miss = np.nonzero(~same)[0]
        if miss.size:
            ident = hits["ray"] * 2 + hits.get("pol_copy", 0)
            other_ident = other["ray"] * 2 + other.get("pol_copy", 0)
            c = _other_path(ident, branch, ident[miss], miss, other_ident, other.get("optical_path", other["path"]))
            got = c >= 0
            # the light's own only where it carries the ray's power, to SEAM_POWER (the offset ray's launch power is
            # the ray's to the offset): another path that lands there is not (_arrivals)
            got[got] = _power_match(np.asarray(other["power"])[c[got]], np.asarray(hits["power"])[miss[got]])
            j[miss[got]] = c[got]
            across[miss[got], role] = True
        ok &= same | across[:, role]
        ostate = np.stack([other["x"][j], other["y"][j], other["dir"][j, 0], other["dir"][j, 1]], -1)
        J[:, :, role] = (ostate - state) / (eps[0] if role < 2 else eps[1])
    return J, ok, across


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def attach(hits: dict, launches: dict, sources: list, firsts: dict, launch_power: np.ndarray,
           launch_opl: np.ndarray, neighbours: list[dict | None], eps: tuple[float, float],
           turns: dict | None = None) -> None:
    """Add each hit's beamlet to a detector's hits: beam_c (complex amplitude, without the path phase), beam_Q
    (complex curvature in the detector plane), beam_source (index of its source; -1 for a ray of a source whose
    field is not traced, -2 for a ray with no beamlet: its neighbours took another path, or its transfer matrix is
    degenerate, which beam_singular marks, or it sits on a kink of the optics, which beam_kinked marks, a key
    present only where some ray does), beam_owner (index of its wave source whether or not it has a beamlet,
    -1 otherwise), beam_flat (whether the source is a flat top rather than a Gaussian beam), beam_spread (the
    beamlet's spread error, rad: _spread_error), beam_rays_per_radian (see below), beam_J (each ray's transfer
    matrix from the launch plane: d(x, y, direction x, direction y here) / d(the same at launch)) and, where the
    beam was cut on its way here (some ray's launch neighbours do not arrive by its path), beam_share (each beamlet's
    share of the field that was not cut: edge_power; 0 where the beam was not cut), beam_edge (the rays whose
    neighbours do not arrive) and beam_edge_rays (the source's rays where its beamlets here are the narrowest the
    rays allow, 0 otherwise: see analysis.rays_needed); and, only where some source's beam was cut, beam_kept (each
    beamlet's share of the launch field of its own piece of the beam alone, times its share of its launch power that
    arrives, as beam_share: kept_shares, edge_power); and, only where some source has a linewidth, beam_coherence_mm
    (its source's coherence length, inf for a coherent source) and beam_lorentzian (its line shape): Beamlets.coherence.

    The beamlets of a source at a detector all have one width, chosen from beamlet_widths: the one whose larger
    power-weighted error, spread (too wide where the optics bend the rays unevenly) or tilt (too wide and tilted
    where they are summed), is the smaller.

    neighbours: the hits at this detector of the four rays offset in x, y, direction x and direction y.

    turns: the hits' reflections (trace.TraceResult.reflections: their counts, and the launch x axis carried to the
    detector), which give each beamlet the phase of its reflections (_reflection_phase). Without them a reflection
    adds no phase, and an odd number of them adds the i of sqrt_det of a reflection."""
    n = hits["x"].shape[0]
    beam_c = np.zeros(n, dtype=_C)
    beam_Q = np.zeros((n, 2, 2), dtype=_C)
    beam_source = np.full(n, -1, dtype=np.int64)
    beam_flat = np.zeros(n, dtype=np.bool_)
    beam_singular = np.zeros(n, dtype=np.bool_)  # no beamlet: its transfer matrix is degenerate
    beam_owner = np.full(n, -1, dtype=np.int64)  # index of the wave source, beamlet or not
    beam_spread = np.zeros(n, dtype=_F)
    beam_rays_per_radian = np.zeros(n, dtype=_F)
    beam_share = np.zeros(n, dtype=_F)
    beam_edge = np.zeros(n, dtype=np.bool_)
    beam_edge_rays = np.zeros(n, dtype=_F)
    beam_kinked = np.zeros(n, dtype=np.bool_)  # no beamlet: its ray sits on a kink of the optics (_kinked)
    hits.update(beam_c=beam_c, beam_Q=beam_Q, beam_source=beam_source, beam_flat=beam_flat, beam_singular=beam_singular,
                beam_owner=beam_owner, beam_spread=beam_spread, beam_rays_per_radian=beam_rays_per_radian,
                beam_share=beam_share, beam_edge=beam_edge, beam_edge_rays=beam_edge_rays)
    key = field_keys(hits, hits["ray"])
    branch = hits.get("optical_path", hits["path"])
    state = np.stack([hits["x"], hits["y"], hits["dir"][:, 0], hits["dir"][:, 1]], -1)
    replay = "_maps" in hits
    if replay:
        J, ok, across = hits.pop("_maps"), hits.pop("_valid"), hits.pop("_across")
    else:
        J, ok, across = differential_maps(hits, neighbours, eps, key, branch, state)
    hits["beam_J"] = J
    if "jones" in hits:
        jones = np.asarray(hits["jones"], dtype=_C)
        norm = np.sqrt((np.abs(jones) ** 2).sum(-1))
        hits["beam_pol"] = np.divide(jones, norm[:, None], where=norm[:, None] > 0, out=np.zeros_like(jones))
    piece = branch.astype(np.int64)
    hits["beam_piece"] = piece
    cuts: list[tuple] = []  # the sources whose beam was cut on its way here: (L, width, rows, launch index, passed)
    for index, src in enumerate(sources):
        L = launches.get(src.name)
        if L is None:
            continue
        first = firsts[src.name]
        mine = (hits["ray"] >= first) & (hits["ray"] < first + src.rays)
        # An automatic polarization retrace can leave a different source on this detector scalar.
        polar = "jones" in hits and hits["jones"][mine].any()
        if polar and "optical_path" not in hits:
            piece[mine] = _copy_free_paths(hits["ray"][mine], hits["path"][mine], hits["pol_copy"][mine])
        beam_source[mine] = -2
        beam_owner[mine] = index
        beam_flat[mine] = L.w == 0 and L.kind == "position"
        if getattr(src, "linewidth_mhz", None):  # finite temporal coherence (Beamlets.coherence): keys only then
            if "beam_coherence_mm" not in hits:
                hits["beam_coherence_mm"] = np.full(n, math.inf, dtype=_F)
                hits["beam_lorentzian"] = np.zeros(n, dtype=np.bool_)
            hits["beam_coherence_mm"][mine] = src.coherence_length_mm
            hits["beam_lorentzian"][mine] = src.line_shape == "lorentzian"
        check = np.nonzero(ok & mine & across.any(-1))[0]
        if check.size:
            ok[check] = _seam_maps(L, hits, check, first, J, ok & ~across.any(-1), across)
        rows = ok & mine
        if not rows.any():
            continue
        selection = slice(None) if rows.all() else rows
        ids = hits["ray"][selection]
        w = hits["power"][selection]
        weights = w if float(w.sum()) > 0 else np.ones_like(w)
        path = float((weights * (hits["opl"][selection] - launch_opl[ids])).sum() / weights.sum())
        local = ids - first
        maps = J[selection]
        p = hits["dir"][selection][:, :2]
        weights = weights / weights.sum()
        _, widths = beamlet_widths(L, max(path, 0.0))
        found, j, seam = _arrivals(L, local, key[selection], first, state[selection], maps,
                                   min(widths, key=lambda x: footprint(L, x)), hits["opl"][selection] - launch_opl[ids],
                                   None if turns is None else np.stack([turns["reflections"][rows],
                                                                        turns["splitter_reflections"][rows]], -1),
                                   hits["pol_copy"][rows].astype(np.int64) if polar else None, w / launch_power[ids])
        if polar and seam.any():
            # A partial waveplate can change a Jones vector (including its phase) without
            # changing the ray, optical path or power. Both copies share a piece, so an
            # unchanged fast-axis copy cannot join a seam the slow-axis copy resolves.
            left, slot = np.nonzero(seam)
            right = j[left, slot]
            pol = hits["beam_pol"][rows]
            changed = np.linalg.norm(pol[left] - pol[right], axis=1) > SEAM_PHASE
            if changed.any():
                a, b = piece[rows][left], piece[rows][right]
                pair = np.minimum(a, b) * PATH_MODULUS + np.maximum(a, b)
                cut = np.isin(pair, pair[changed])
                found[left[cut], slot[cut]] = seam[left[cut], slot[cut]] = False
        residual_bytes = found.size * 4 * np.dtype(_F).itemsize
        unit = _expansion_residuals(L, local, key[selection], state[selection], maps, first,
                                    (found, j), tiled=replay and residual_bytes > _REPLAY_RESIDUAL_BYTES)
        # From the narrowest footprint up: the first whose tilt error is within TILT_TARGET, else the one whose larger
        # error is the smallest. A narrower beamlet resolves the optics better (aberrations, and the edge of an
        # aperture that cuts the beam), so it is taken whenever the plane it is summed in allows.
        kinked = _kinked(L, local, maps, found)
        choices = sorted(widths, key=lambda x: footprint(L, x))
        width, amp, Q, factor, regular, spread, Q0 = native.beamlet_select(
            _beamlet_spec(L), L.z_waist, L.sample[local], L.area[local], weights, p, maps, unit, kinked, choices)
        del unit
        Q = Q.reshape(-1, 2, 2)
        Q0 = Q0.reshape(-1, 2, 2)
        # A complete single-source pupil can own the native curvature
        # output directly. Partial pupils still need the zero-filled rows.
        if isinstance(selection, slice):
            hits["beam_Q"] = beam_Q = Q
        else:
            beam_Q[rows] = Q
        c = amp * factor * np.sqrt(w / launch_power[ids])
        del amp, factor, Q
        if turns is not None:
            # Reuse the launch curvature allocation for the turn matrix.
            M = Q0
            for a in range(0, len(Q0), 4096):
                sl = slice(a, a+4096)
                M[sl] = maps[sl, :2, :2] + maps[sl, :2, 2:] @ Q0[sl]
            c = _reflection_phase(c, M, regular, turns["reflections"][selection],
                                  turns["splitter_reflections"][selection], turns["frame"][selection], fixed=not polar,
                                  extra=turns["splitter_phase"][selection] if "splitter_phase" in turns else None)
            if "foci" in turns:
                c = c * _focus_signs(L, width, M, regular, turns["reflections"][selection],
                                     turns["frame"][selection], turns["foci"][selection])
            del M
        del Q0, maps
        beam_c[rows] = c * _branch_signs(L, local, key[rows], first, c, (found, j))
        beam_spread[rows] = spread
        # The spread error goes as the footprint cubed, and the narrowest footprint the rays allow as their spacing,
        # so as rays^-3/2 once the beamlets are as narrow as they can be: this source would need
        # beam_rays_per_radian * error^(-2/3) rays for a spread error of `error` rad.
        error = float((weights * spread).sum())
        beam_rays_per_radian[mine] = src.rays * (OVERLAP * L.spacing / footprint(L, width)) ** 2 * error ** (2 / 3)
        # A degenerate transfer matrix (a caustic between the ray and its neighbours) gives no beamlet.
        at = np.nonzero(rows)[0]
        beam_source[at] = np.where(regular, index, -2)
        beam_singular[at[~regular & ~kinked]] = True
        beam_kinked[at[kinked]] = True
        # The beam cut on the way here (an aperture, an edge): rays whose launch neighbours do not arrive by their path,
        # nor across a seam (_arrivals). Their beamlets are whole Gaussians, so the cut is blurred over a beamlet's
        # width and the field loses the power of the sharp edge (edge_power). Each beamlet's share of the field that
        # was not cut, from the launch plane, is what that power is measured against.
        if seam.any():
            # Path keys repeat across sources. Even the same plate can be continuous at one
            # wavelength and a phase step at another, so only relabel this source's hits.
            rp = piece[at]
            left, right = np.nonzero(seam)[0], j[seam]
            piece[mine] = _join_pieces(piece[mine], set(zip(rp[left].tolist(), rp[right].tolist())))
        edge = ~found.all(-1)
        if edge.any():
            passed = w / launch_power[ids]
            beam_share[at] = launch_shares(L, width, local) * passed
            beam_edge[at] = edge
            cuts.append((L, width, at[regular], local[regular], passed[regular]))
            # That power goes as the beamlet width, and so as rays^-1/2 where the beamlets are the narrowest the rays
            # allow; wider ones (held so by their tilt error) do not narrow with more rays.
            if min(footprint(L, x) for x in widths) == footprint(L, width):
                beam_edge_rays[mine] = src.rays
    if len(launches) < len(sources):
        # A geometric source launches no differentials. Unmatched lookup
        # slots can point into a neighbouring wave source, never its own map.
        J[beam_owner < 0] = 0.
    if beam_kinked.any():
        hits["beam_kinked"] = beam_kinked
    if cuts:  # what each beamlet holds of the launch field of its own piece of the cut beam (edge_power)
        beam_kept = np.zeros(n, dtype=_F)
        hits["beam_kept"] = beam_kept
        for cut_launch, cut_width, cut_rows, cut_local, cut_passed in cuts:
            # Split every arm on the same launch boundaries as the integrated path products.
            part = launch_support(cut_local, piece[cut_rows])
            if "pol_copy" in hits:  # scalar sources have a single copy, zero
                part = part * 2 + hits["pol_copy"][cut_rows].astype(np.int64)
            order = np.argsort(part, kind="stable")
            for m in np.split(order, np.flatnonzero(np.diff(part[order])) + 1):
                beam_kept[cut_rows[m]] = kept_shares(cut_launch, cut_width, cut_local[m]) * cut_passed[m]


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
