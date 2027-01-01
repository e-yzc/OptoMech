"""attach: each hit's beamlet at a detector from the neighbour traces (its transfer matrix, width, amplitude and
phase), the launch neighbours that arrive across a seam between paths (_arrivals, _seam_maps), the beam pieces
those seams join, and the edges where the beam was cut."""

from __future__ import annotations

import math

import numpy as np

from .._native import native
from .beamlets import launch_support
from .launch import (
    OVERLAP,
    PATH_MODULUS,
    Launch,
    _beamlet_spec,
    _found,
    beamlet_widths,
    field_keys,
    footprint,
)
from .matrices import _C, _F, _inverse_each
from .phases import _branch_signs, _focus_signs, _reflection_phase
from .power import kept_shares, launch_shares
from .seams import _SEED_STEPS as _SEED_STEPS
from .seams import SEAM as SEAM
from .seams import SEAM_PHASE as SEAM_PHASE
from .seams import SEAM_POWER as SEAM_POWER
from .seams import _arrivals, _copy_free_paths, _join_pieces, _kinked, _other_path, _power_match, _seam_maps

# Reuse small residual tensors across width trials. Larger replay pupils
# regenerate tiles so retained scratch stays within the per-hit allowance.
_REPLAY_RESIDUAL_BYTES = 8 * 2**20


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
