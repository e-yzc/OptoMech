"""Coupled bounce loop for monitor, prism, phase, ghost and wave traces."""

from __future__ import annotations

import numpy as np

from .. import wave as wavemod
from .._native import native
from . import kernels as K
from .batch import EPS, Geometry, TraceOptions
from .path_state import VIA_BITS, _carry, _foci, _turns, child_decisions
from .ray_launch import Launch
from .recording import Recording, limit_notes


def bounces(geometry: Geometry, batch: Launch, log: Recording, options: TraceOptions, stream, replay):
    """Advance live rays in native kernels, retaining requested event columns."""
    G, S = len(geometry.surfaces), geometry.S
    SF, SI, SA, SS = geometry.SF, geometry.SI, geometry.SA, geometry.SS
    threads, nearest, monitors = geometry.threads, geometry.nearest, geometry.monitors
    E, ent_role, ent_geo = batch.E, batch.ent_role, batch.ent_geo
    counting, polarized, phasing = batch.counting, batch.polarized, batch.phasing
    ghosting, gmax = batch.ghosting, batch.gmax
    count, weight, power_events = log.count, log.weight, log.power_events
    pol_track, compact = log.pol_track, log.compact
    record_segments, record_paths = options.record_segments, options.record_paths
    max_rays, max_bounces = options.max_rays, options.max_bounces
    assert batch.initial is not None
    pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, field_columns, wave_columns = batch.initial
    batch.initial = None  # release replaced columns as soon as a bounce regroups the rays
    if polarized:
        efield, pcopy = field_columns
    if counting:
        n_refl, n_split, carried, n_foci, curv, n_phase = wave_columns
    del field_columns, wave_columns
    if pol_track:
        visited = np.zeros(pos.shape[0], dtype=np.int64)
    if log.plane_tallies is not None:
        from .trace_power import tally_planes
    note_budget, note_max_rays = limit_notes(log.notes, batch.budget, max_rays)
    agree = child_decisions(ent_geo, ent_role) if options.agree_children and bool((ent_role > 0).any()) else None
    ghost_used = np.zeros(E, dtype=np.int64)
    # Keep the full path for matching beamlet neighbours. For wavefronts, subtract the part
    # of its rolling hash due to polarization copies and passive monitors (path_bias).
    multiplier, modulus = wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS
    two_steps = multiplier**2 % modulus
    path_bias = path.copy() if monitors else None
    gorder = np.zeros(pos.shape[0], dtype=np.int64)  # each ray's ghost order: its Fresnel reflections
    via = np.zeros(pos.shape[0], dtype=np.int64)  # and the surfaces of its first two reflections
    last = np.full(pos.shape[0], -1, dtype=np.int64)  # the surface each ray met last (-1: none yet)

    def by_entry(key_e, key_k, w=None, width=S):
        return np.bincount(key_e * width + key_k, weights=w, minlength=E * width).reshape(E, width)

    # record_segments="report": the segments analysis.summarize reads, of the light itself: the chief rays' (and what
    # splits from them), those a body stops (where its rays stop) and those that end on a graded filter (the beam
    # there).
    if record_segments == "report":
        profiled = np.zeros((G, max(S, 1)), dtype=np.bool_)
        for g, surfs in enumerate(geometry.surfaces):
            for k, sf_ in enumerate(surfs):
                profiled[g, k] = sf_.profile is not None

    def reported(e, rid, surf, order):
        """Which of these segments (entry, ray id, surface at the end, ghost order) record_segments="report" keeps."""
        on = (surf >= 0) & profiled[ent_geo[e], np.clip(surf, 0, max(S, 1) - 1)]
        return (order == 0) & (np.isin(e * (1 << 32) + rid, log.chief_keys) | (surf == -2) | on)

    parent = np.full(len(pos), -1, dtype=np.int64) if record_paths else None
    next_parent: np.ndarray | None = None
    next_id = 0

    def link(rows, rejected):
        """Assign IDs in the same order as the segment columns and retain the preceding event of each ray."""
        nonlocal next_id
        assert parent is not None and next_parent is not None
        n = len(parent) if rows is None else len(rows)
        ids = np.arange(next_id, next_id + n, dtype=np.int64)
        next_id += n
        if rows is None:
            next_parent[:] = ids
            log.link_columns.append((ids, parent, path, rejected))
        else:
            next_parent[rows] = ids
            log.link_columns.append((ids, parent[rows], path[rows], rejected[rows]))

    def chief_stops(stopped):
        """The chief rays among the rows of mask `stopped` (rays of the light itself a body stopped), by entry, body,
        then ray order: added to chief_of."""
        idx = np.nonzero(stopped)[0]
        is_chief = np.isin(ent[idx] * (1 << 32) + ray_id[idx], log.chief_keys)
        idx = idx[is_chief]
        for i in idx[np.lexsort((idx, best_k[idx], ent[idx]))]:  # by entry, body, then ray order
            log.chief_of[ent[i]].setdefault(int(best_k[i] - S), []).append(
                log.chief_key[int(ent[i]) * (1 << 32) + int(ray_id[i])])

    def ghost_chunk(r):
        """The detector hits of the ghost rays in r (a mask or rows)."""
        log.ghost_chunks.append((ent[r], best_k[r], rec[r], new_opl[r], power[r], ray_id[r], wl[r], new_path[r],
                             gorder[r], via[r]) + ((efield[r], pcopy[r]) if polarized else ()))

    def seen_chunk(r, turns):
        """The detector hits of the light itself in r (a mask or rows), with what a traced field needs (turns: the
        bounce's _turns, None where no field is traced)."""
        log.seen_chunks.append((ent[r], best_k[r], rec[r], new_opl[r], power[r], ray_id[r], wl[r], new_path[r])
                           + (((path[r] - path_bias[r]) % modulus,) if path_bias is not None else ())
                           + ((n_refl[r], n_split[r], turns(r)) if counting else ())
                           + ((n_foci[r],) if counting else ())
                           + ((n_phase[r],) if counting and phasing else ())
                           + ((efield[r], pcopy[r]) if polarized else ()))

    no_field, no_copy = np.zeros((0, 6)), np.zeros(0, dtype=np.int8)  # placeholders where nothing is polarized
    no_clip = np.zeros(0, dtype=np.int32)  # each row's first clipped surface, where no ray was clipped
    every_recorded = bool(batch.recorded.all())  # no neighbour traces, and segments asked for
    no_orders = (np.zeros(0, dtype=np.int64), np.zeros((0, K.NORD_MAX), dtype=np.int8),
                 np.zeros((0, K.NORD_MAX, 3)), np.zeros((0, K.NORD_MAX)), np.zeros((0, K.NORD_MAX)),
                 np.zeros((0, K.NORD_MAX), dtype=np.int64), np.zeros((0, K.NORD_MAX, 6)))
    alive: np.ndarray | None = None  # the rays that go on (a mask), where some trace stopped or ghosts were dropped

    for bounce in range(max_bounces + 1):
        if replay is not None:
            replay.check(bounce, ent, max_rays)
        elif stream:
            # The coupled driver serves monitors, prisms and phase surfaces.
            # Enforce the same whole-launch limits before dropping any rows.
            stream.budget.record(bounce, len(pos), int(np.count_nonzero(gorder)) if ghosting else 0, max_rays, batch.budget)
        if ghosting:  # the ghost budget: each entry's ghost rays this bounce, the first ones up to what is left
            gh = gorder > 0
            if alive is not None:
                gh &= alive
            if gh.any():
                now = np.bincount(ent[gh], minlength=E)
                past = ghost_used + now > batch.budget
                if past.any():
                    alive = np.ones(gh.size, dtype=np.bool_) if alive is None else alive
                    for e in np.nonzero(past)[0].tolist():
                        rows = np.nonzero(gh & (ent == e))[0]
                        dropped = rows[batch.budget - int(ghost_used[e]):]
                        alive[dropped] = False
                        if power_events is not None:
                            power_events.unresolved(ent[dropped], ray_id[dropped], wl[dropped], gorder[dropped],
                                                    last[dropped], power[dropped], pos[dropped], direc[dropped])
                        if gmax[e]:  # said once
                            note_budget(e)
                        gmax[e] = 0
                ghost_used = np.minimum(ghost_used + now, batch.budget)
        if alive is not None:
            pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, gorder, via, last = (
                x[alive] for x in (pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, gorder, via, last))
            if counting:
                n_refl, n_split, carried = n_refl[alive], n_split[alive], carried[alive]
                n_foci, curv = n_foci[alive], curv[alive]
                if phasing:
                    n_phase = n_phase[alive]
            if polarized:
                efield, pcopy = efield[alive], pcopy[alive]
            if path_bias is not None:
                path_bias = path_bias[alive]
            if pol_track:
                visited = visited[alive]
            if parent is not None:
                parent = parent[alive]
            alive = None
        n = pos.shape[0]
        if n == 0:
            break
        if bounce == max_bounces:
            log.at_limit += np.bincount(ent, minlength=E)
            if power_events is not None:
                power_events.unresolved(ent, ray_id, wl, gorder, last, power, pos, direc)
            break
        if record_paths:
            next_parent = np.full(n, -1, dtype=np.int64)
        geo = ent_geo[ent]
        best_t, best_k, (n_clip, w_clip, first_clip, n_clip_events) = nearest(pos, direc, geo,
                                                                             clip=(ent, gorder, power), E=E)
        if log.plane_tallies is not None:
            tally_planes(log.plane_table, log.plane_starts, ent_role, ent, ray_id, gorder, power, pos, direc,
                         best_k, best_t, options.escape_length, log.plane_tallies)
        if counting:  # the line foci each ray of a traced field crosses on its way to what it meets
            n_foci = n_foci + _foci(pos, direc, best_t, ray_id, path, ent, ent_geo, ent_role, curv,
                                    wavemod.DIFFERENTIAL, gorder)
        # Counts, powers and chief stops are of the light itself: ghost rays (prim False) leave them alone.
        prim = gorder == 0 if ghosting and bool((gorder > 0).any()) else None
        # Of the light itself (a ghost's segments keep no clipping): each row's first surface passed just outside of
        # (-1: none), for its segment.
        clipping = bool(n_clip_events)
        if clipping:
            count["clipped"] += n_clip
            weight["clipped"] += w_clip
        else:
            first_clip = no_clip
        if geometry.holes:  # the light itself through an annulus' hole: its segment crosses the vertex plane inside the hole
            reach = np.where(best_k >= 0, best_t, np.inf)
            if monitors:
                probe = (best_k >= 0) & (best_k < S)
                probe[probe] = SI[geo[probe], best_k[probe], K.I_KIND] == K.KIND["monitor"]
            for g, k, orig, fr, b in geometry.holes:
                m = (geo == g) & (ent_role[ent] == 0) & (best_k != k)
                if prim is not None:
                    m &= prim
                idx = np.nonzero(m)[0]
                if not idx.size:
                    continue
                rel, d = pos[idx] - orig, direc[idx]
                dz = d @ fr[2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = -(rel @ fr[2]) / dz
                reached = t < reach[idx]
                if monitors:
                    # The outgoing segment skips its first eps. Count that interval
                    # on arrival at a passive monitor, including the plane itself.
                    at_probe = probe[idx]
                    reached[at_probe] = t[at_probe] - reach[idx[at_probe]] <= EPS
                cross = (dz != 0) & (t > EPS) & reached
                idx, rel, d, t = idx[cross], rel[cross], d[cross], t[cross]
                at = rel + t[:, None] * d
                inside = (at @ fr[0]) ** 2 + (at @ fr[1]) ** 2 < b * b
                if inside.any():
                    count["through"][:, k] += np.bincount(ent[idx[inside]], minlength=E)
                    weight["through"][:, k] += np.bincount(ent[idx[inside]], power[idx[inside]], minlength=E)

        new_pos, new_dir = np.empty_like(pos), np.empty_like(direc)
        new_n, new_power, new_opl = np.empty_like(n_med), np.empty_like(power), np.empty_like(opl)
        new_path, status = np.empty_like(path), np.empty(n, dtype=np.int8)
        child_dir, child_power, child_path = np.empty_like(direc), np.empty_like(power), np.empty_like(path)
        rec = np.empty((n, 5))
        wrong, tir = np.empty(n, dtype=np.bool_), np.empty(n, dtype=np.bool_)
        lost = np.empty(n, dtype=np.int16)  # a bit per evanescent order of a phase surface (up to NORD_MAX)
        ghost = gorder < gmax[ent] if ghosting else np.zeros(n, dtype=np.bool_)
        incident = (pos, direc, geo, best_t, best_k, n_med, power, opl, wi, path, ghost,
                    wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS, SF, SI, SA, batch.NTAB, SS)
        outgoing = (new_pos, new_dir, new_n, new_power, new_opl, new_path, status, child_dir,
                    child_power, child_path, rec, wrong, tir, lost)
        if polarized:
            new_field, child_field = np.empty_like(efield), np.empty_like(efield)
            native.interact_pol(*incident, efield.view(np.float64), *outgoing,
                                new_field.view(np.float64), child_field.view(np.float64), threads)
        else:
            native.interact(*incident, *outgoing, threads)
        del incident, outgoing  # release references before regrouping a large batch
        out_rows, seen_rows, ghost_rows, n_stop = native.tally(
            ent, best_k, power, status, gorder, prim is not None, ent_role, wrong, tir,
            count["hits"], count["wrong"], count["stopped"], count["behind"], weight["stopped"], weight["hit"],
            weight["behind"], log.body_rays, log.body_power, log.escaped, log.tirs)
        if n_stop and log.chief_keys.size:
            chief_stops((best_k >= S) if prim is None else (best_k >= S) & prim)
        if out_rows.size:
            log.escape_chunks.append((ent[out_rows], ray_id[out_rows], last[out_rows], power[out_rows]))
        if pol_track:  # light meeting a polarizer for the first time along its ray, and what of it passes
            hit = (best_k >= 0) & (best_k < S)
            b = geometry.pbit[geo, np.clip(best_k, 0, S - 1)]
            met = hit & (b >= 0) if prim is None else hit & (b >= 0) & prim
            if met.any():
                idx = np.nonzero(met)[0]
                idx = idx[((visited[idx] >> b[idx]) & 1) == 0]
                passed = np.where(status[idx] == K.CONTINUES, new_power[idx], 0.0)
                weight["pol_met"] += by_entry(ent[idx], best_k[idx], power[idx])
                weight["pol_passed"] += by_entry(ent[idx], best_k[idx], passed)
                visited[idx] |= np.left_shift(1, b[idx])
        # Phase surfaces: the orders a ray does not go on in, for the rays with one that propagates (DIFFRACTED) or
        # one that does not (lost): children (flag 1) and evanescent orders (flag 2, of the light itself).
        drows = np.zeros(0, dtype=np.int64)
        if geometry.phased:
            drows = np.nonzero((status == K.DIFFRACTED) | (lost != 0))[0].astype(np.int64, copy=False)
        if drows.size:
            m = drows.size
            oflag = np.empty((m, K.NORD_MAX), dtype=np.int8)
            odir, ofield = np.empty((m, K.NORD_MAX, 3)), np.empty((m, K.NORD_MAX, 6))
            opow, oopl = np.empty((m, K.NORD_MAX)), np.empty((m, K.NORD_MAX))
            opath = np.empty((m, K.NORD_MAX), dtype=np.int64)
            native.orders(drows, pos, direc, geo, best_t, best_k, n_med, power, opl, wi, path,
                          wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS, SF, SI, SA, batch.NTAB,
                          efield.view(np.float64) if polarized else np.zeros((1, 6)), polarized,
                          oflag, odir, opow, oopl, opath, ofield, threads)
            gone = oflag == 2
            if prim is not None:
                gone &= prim[drows][:, None]
            if gone.any():
                r, j = np.nonzero(gone)
                i = drows[r]
                log.evanescent.append((ent[i], best_k[i], j, wl[i], opow[r, j]))
        if counting:
            next_refl, next_carried, turns = _turns(n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI, SF)
        if (record_segments is True and every_recorded and (not compact or prim is None)
                and bool(best_k.min() >= 0) and bool(best_k.max() < S)):
            # every ray met a surface and every one is kept: the arrays as they are, no copy (a dense trace)
            log.segs.append((ent, pos, new_pos, ray_id, best_k, wl, np.full(n, bounce), np.full(n, -1), gorder,
                         status, opl, n_med, power, first_clip if clipping else np.full(n, -1, dtype=np.int32))
                        + ((efield,) if polarized else ()))
            if record_paths:
                link(None, wrong)
        elif record_segments:
            cols = native.segments(
                ent, ray_id, wl, gorder, pos, direc, best_t, best_k, new_pos, status, opl, n_med,
                power, first_clip, clipping, S, efield.view(np.float64) if polarized else no_field,
                polarized, batch.recorded, record_segments == "chief", log.chief_keys, float(options.escape_length),
                bounce, record_segments == "report", compact)
            if compact and cols[0].size > cols[9].size:
                # The direct rays have full history. Ghosts need only the drawing columns.
                direct = cols[9].size
                log.ghost_segs.append(tuple(c[direct:] for c in cols[:9]))
                cols = tuple(c[:direct] for c in cols[:9]) + cols[9:]
            if record_segments == "report" and cols[0].size:
                want = reported(cols[0], cols[3], cols[4], cols[8])
                cols = tuple(c[want] for c in cols[:14]) + ((cols[14][want] if polarized else cols[14]),)
            if cols[0].size:
                log.segs.append(cols[:14] + ((cols[14].view(np.complex128),) if polarized else ()))
                if record_paths:
                    keep_segment = batch.recorded[ent]
                    # Same stable region order as native.segments.
                    rows = np.concatenate(tuple(np.flatnonzero(keep_segment & condition)
                                                for condition in (best_k >= S, best_k < 0,
                                                                  (best_k >= 0) & (best_k < S))))
                    link(rows, wrong)
        if ghost_rows.size:
            ghost_chunk(ghost_rows)
        if seen_rows.size:
            seen_chunk(seen_rows, turns if counting else None)
            if replay is not None:
                log.seen_chunks[-1] += replay.crossing(seen_rows, bounce, log.seen_chunks[-1])

        # The children: a split's or a ghost's (one per ray, from interact), then a phase surface's further orders
        # (from orders): each with its parent row, direction, power, optical path, path key, status and order slot.
        # Children too weak to trace (of no power, by default) are not made.
        o = (drows, oflag, odir, opow, oopl, opath, ofield) if drows.size else no_orders
        keep, n_keep, new_last, par, c_slot, c_src, c_path, made = native.offspring(
            status, geometry.phased, best_k, last, S, ent, power, batch.cmin, child_power, child_path, o[0], o[1], o[3], o[5])
        if agree is not None and par.size:
            made = agree(ent, ray_id, made, par, c_path)
        if power_events is not None:
            primary = c_src < 0
            proposed = np.empty(par.size, dtype=np.float64)
            proposed[primary] = child_power[par[primary]]
            proposed[~primary] = o[3].reshape(-1)[c_src[~primary]]
            power_events.bounce(ent, ray_id, wl, gorder, status, best_k, last, power, new_pos, direc,
                                keep, new_power, par, proposed, gorder[par]+(primary & (status[par] == K.GHOST)), made)
        settled = n_keep == n and not made.any()
        if path_bias is not None:
            # Each real surface appends a digit in base multiplier. At a monitor, cancel the
            # entire change in path so the optical key is unchanged. A non-first diffraction
            # order appends a second digit, even on the main ray if order slot 0 was evanescent.
            next_bias = path_bias * multiplier % modulus
            passive = status == K.MONITORED
            next_bias[passive] = (path_bias[passive] + new_path[passive] - path[passive]) % modulus
            if drows.size:
                later = drows[(lost[drows] & 1) != 0]
                next_bias[later] = path_bias[later] * two_steps % modulus
        if settled:  # nothing left the beam and nothing split: the new state as it is
            if record_paths:
                parent = next_parent
            if path_bias is not None:
                path_bias = next_bias
            pos, direc, power, opl, n_med, path = new_pos, new_dir, new_power, new_opl, new_n, new_path
            last = new_last
            if counting:
                n_refl, carried = next_refl, next_carried
            if polarized:
                efield = new_field
        else:
            # the rays kept, then the children in surface order, in their parents' order, then by order slot
            state = native.regroup(
                keep, n_keep, par, c_slot, c_src, made, best_k, status, 1 << VIA_BITS, polarized, E,
                new_pos, new_dir, new_power, new_opl, new_n, new_path, new_last,
                new_field.view(np.float64) if polarized else no_field, wl, wi, n_med, ray_id, ent, via, gorder,
                pcopy if polarized else no_copy, child_dir, child_power, child_path,
                child_field.view(np.float64) if polarized else no_field, o[2], o[3], o[4], o[5], o[6])
            par, c_status, c_dir = state[16], state[17], state[1][n_keep:]
            if replay is not None:
                replay.regroup(bounce, keep, par, best_k)
            if next_parent is not None:
                parent = np.concatenate([next_parent[keep], next_parent[par]])
            if path_bias is not None:
                # Every secondary ray carries the surface digit and its distinct branch digit.
                path_bias = np.concatenate([next_bias[keep], path_bias[par] * two_steps % modulus])
            if counting:  # a child (of a split, or a ghost) is a reflection, of a splitter for a split's; an order
                # of a phase surface where that surface reflects
                bounced = (c_status != K.DIFFRACTED) | (SI[geo[par], best_k[par], K.I_KIND] == K.KIND["phase_mirror"])
                n_refl = np.concatenate([next_refl[keep], n_refl[par] + bounced])
                n_split = np.concatenate([n_split[keep], n_split[par] + (c_status == K.SPLIT)])
                n_foci = np.concatenate([n_foci[keep], n_foci[par]])
                curv = np.concatenate([curv[keep], curv[par]])
                if phasing:
                    assert batch.split_extra is not None
                    n_phase = np.concatenate([n_phase[keep], n_phase[par] + np.where(
                        c_status == K.SPLIT, batch.split_extra[geo[par], np.clip(best_k[par], 0, S - 1)], 0.0)])
                carried = np.concatenate([next_carried[keep], _carry(carried[par], direc[par], c_dir, bounced)])
            if pol_track:
                visited = np.concatenate([visited[keep], visited[par]])
            (pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, via, gorder, last, field_, copy_,
             per_entry) = state[:16]
            if polarized:
                efield, pcopy = field_.view(np.complex128), copy_
            over = per_entry > max_rays
            if over.any():  # ghost rays go first (the last ones past the limit); a trace whose light alone passes
                # the limit stops here. Either way the rays are dropped at the top of the next bounce.
                gh = gorder > 0
                light = np.bincount(ent[~gh], minlength=E) if ghosting else per_entry
                alive = np.ones(ent.size, dtype=np.bool_)
                for e in np.nonzero(over)[0].tolist():
                    if light[e] > max_rays:
                        log.notes[e].append(f"stopped: ray count exceeded max_rays={max_rays} after beam splitting")
                        dropped = np.nonzero(ent == e)[0]
                        alive[dropped] = False
                        if power_events is not None:  # the power of every ray let go is accounted, as a ghost's
                            power_events.unresolved(ent[dropped], ray_id[dropped], wl[dropped], gorder[dropped],
                                                    last[dropped], power[dropped], pos[dropped], direc[dropped])
                        continue
                    rows = np.nonzero(gh & (ent == e))[0]
                    dropped = rows[max_rays - int(light[e]):]
                    alive[dropped] = False
                    if power_events is not None:
                        power_events.unresolved(ent[dropped], ray_id[dropped], wl[dropped], gorder[dropped],
                                                last[dropped], power[dropped], pos[dropped], direc[dropped])
                    if not any(note.startswith("ghost rays dropped:") for note in log.notes[e]):  # said once
                        note_max_rays(e, int(light[e]), dropped.size)
                    gmax[e] = 0  # no more ghost children in this trace
