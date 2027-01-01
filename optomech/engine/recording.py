"""Allocate and populate per-entry counters, path histories and detector buffers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._native import native
from . import kernels as K
from .batch import Geometry, TraceOptions
from .ray_launch import Launch
from .trace_power import PowerEvents, PowerSummary


@dataclass(slots=True)
class Recording:
    """One set of counters and column buffers shared by native and coupled transport."""

    count: dict
    weight: dict
    chief_key: dict
    chief_of: list
    notes: list
    segs: list
    ghost_segs: list
    escape_chunks: list
    seen_chunks: list
    ghost_chunks: list
    evanescent: list
    link_columns: list
    body_rays: np.ndarray
    body_power: np.ndarray
    chief_keys: np.ndarray
    escaped: np.ndarray
    tirs: np.ndarray
    at_limit: np.ndarray
    pol_track: bool
    compact: bool
    power_events: PowerEvents | PowerSummary | None
    plane_tallies: np.ndarray | None
    plane_starts: np.ndarray | None
    plane_table: np.ndarray | None
    history: tuple | None
    ghost_history: tuple | None


def begin_recording(geometry: Geometry, batch: Launch, options: TraceOptions, power_planes) -> Recording:
    S, B, E = geometry.S, geometry.B, batch.E
    entries, chiefs, orders = batch.entries, batch.chiefs, batch.orders
    ent_geo, ent_role, monitor_only = batch.ent_geo, batch.ent_role, batch.monitor_only
    record_power, record_segments, record_paths = options.record_power, options.record_segments, options.record_paths
    SF, pbit, polarized, ghosting = geometry.SF, geometry.pbit, batch.polarized, batch.ghosting
    count = {f: np.zeros((E, S), dtype=np.int64) for f in
             ("hits", "clipped", "wrong", "stopped", "behind", "through")}
    weight = {f: np.zeros((E, S)) for f in ("clipped", "stopped", "hit", "behind", "through")}
    body_rays, body_power = np.zeros((E, max(B, 1)), dtype=np.int64), np.zeros((E, max(B, 1)))
    chief_of: list[dict[int, list[str]]] = [{} for _ in range(E)]
    chief_key = {e * (1 << 32) + rid: name for e in range(E) if entries[e][1] == 0 for name, rid in chiefs[e].items()}
    chief_keys = np.array(sorted(chief_key), dtype=np.int64)
    escaped, tirs, at_limit = np.zeros(E, dtype=np.int64), np.zeros(E, dtype=np.int64), np.zeros(E, dtype=np.int64)
    notes: list[list[str]] = [[] for _ in range(E)]
    for g, name in monitor_only:
        notes[g].append(f"Only monitors intersect the axis of Gaussian source '{name}'. The last monitor sets the "
                        "launch distance. Adding a distant monitor can change upstream ray power. Place a fixed "
                        "detector beyond the monitors to keep the launch distance constant.")
    segs: list[tuple] = []
    escape_chunks: list[tuple] = []  # the light itself leaving the scene: entry, ray, last surface met, power
    seen_chunks: list[tuple] = []
    ghost_chunks: list[tuple] = []  # the detector hits of ghost rays, as seen_chunks with the ghost order

    evanescent: list[tuple] = []
    pol_track = polarized and bool((pbit >= 0).any())
    if pol_track:
        weight["pol_met"], weight["pol_passed"] = np.zeros((E, S)), np.zeros((E, S))

    power_starts: np.ndarray | None = None
    if power_planes or record_power == "summary":
        max_sources = max(len(c) for c in chiefs)
        power_starts = np.full((E, max_sources), np.iinfo(np.int64).max, dtype=np.int64)
        for e, (_, role) in enumerate(entries):
            if role == 0:
                power_starts[e, :len(chiefs[e])] = tuple(chiefs[e].values())

    if record_power:
        power_events: PowerEvents | PowerSummary | None
        if record_power == "summary":
            assert power_starts is not None
            normals = SF[:, :, K.R0+2:K.R0+9:3]
            power_events = PowerSummary(ent_role, power_starts, ent_geo, normals, S+B, max(orders)+1)
        else:
            power_events = PowerEvents(ent_role)
    else:
        power_events = None
    plane_table = plane_starts = None
    plane_tallies = None
    if power_planes:
        plane_table = np.asarray([(*p.origin_mm, *p.normal, p.radius_mm, p.extent_mm, p.direction) for p in power_planes])
        assert power_starts is not None
        plane_starts = power_starts
        plane_tallies = np.zeros((E, max_sources, len(power_planes), max(orders)+1, 2), dtype=np.float64)
    link_columns: list[tuple] = []
    compact = ghosting and not record_paths and not record_power and record_segments is True
    ghost_segs: list[tuple] = []
    history = ghost_history = None
    return Recording(count, weight, chief_key, chief_of, notes, segs, ghost_segs, escape_chunks, seen_chunks,
                     ghost_chunks, evanescent, link_columns, body_rays, body_power, chief_keys, escaped, tirs,
                     at_limit, pol_track, compact, power_events, plane_tallies, plane_starts, plane_table, history,
                     ghost_history)


def limit_notes(notes, budget, max_rays):
    def note_budget(e):
        notes[e].append(
            f"ghost rays stopped after {budget:,} ray-bounces: the ghosts here are incomplete, "
            "the light itself is not. Set fresnel: {ghost_order: 1} or children: {min_power: "
            "0.01} to trace fewer ghosts in full")

    def note_max_rays(e, primary, dropped):
        total = max_rays + dropped
        notes[e].append(
            f"ghost rays dropped: {primary:,} rays of light and {total - primary:,} ghost rays passed "
            f"max_rays={max_rays:,}; {dropped:,} ghost rays were dropped and no more were made. "
            "The ghosts here are incomplete, the light itself is not. Raise max_rays (above "
            f"{total:,} at least) to trace them in full")

    return note_budget, note_max_rays


def native_transport(geometry: Geometry, batch: Launch, log: Recording, options: TraceOptions,
                     follows, stream, power_planes) -> bool:
    """Return whether the standalone kernel handled the entire batch."""
    G = len(geometry.surfaces)
    assert batch.initial is not None
    pos, direc, wl, wi, power, opl, n_med, ray_id, path, _, field_columns, _ = batch.initial
    # Single-scene traces can run all bounces in the standalone transport core.
    # The batch driver still owns coupled rays, monitor ties, special clipping
    # rules and the optional event histories. Choose once before any bounce.
    # The batch driver writes large histories directly into column buffers.
    # Above about 128k estimated segments, staging each bounce costs more than it saves.
    large_history = options.record_segments is True and power.size * geometry.SI.shape[1] > 131072
    geometric = (G == batch.E == 1 and not (large_history or batch.has_axis or geometry.monitors or geometry.phased or geometry.holes or
                                     options.record_paths or options.record_power or power_planes or follows)
                 and not geometry.has_prisms and options.max_bounces >= 0 and not (geometry.SI[0, :, K.I_SP] > 1).any())
    if geometric:
        if batch.polarized:
            efield, pcopy = field_columns
        else:
            no_field, no_copy = np.zeros((0, 6)), np.zeros(0, dtype=np.int8)
        note_budget, note_max_rays = limit_notes(log.notes, batch.budget, options.max_rays)
        recording = {False: 0, "chief": 1, "report": 2, True: 3}[options.record_segments]
        packet = native.transport(pos, direc, power, n_med, opl, wl, wi, log.chief_keys,
                                  geometry.SF[0], geometry.SI[0], geometry.SA[0], geometry.SP[0], geometry.BF[0], batch.NTAB[0], geometry.SS[0], geometry.XF[0], geometry.XI[0], geometry.XO[0],
                                  options.max_bounces, options.max_rays, batch.cmin[0], options.escape_length, recording, geometry.threads, options.cull,
                                  batch.orders[0], batch.budget, ray_id, path, efield.view(np.float64) if batch.polarized else no_field,
                                  pcopy if batch.polarized else no_copy, budget_state=stream.budget if stream else None)
        for key, values in zip(("hits", "wrong", "stopped", "behind", "clipped"), packet["counts"], strict=True):
            log.count[key][0] = values
        for key, values in zip(("hit", "stopped", "behind", "clipped"), packet["weights"], strict=True):
            log.weight[key][0] = values
        log.body_rays[0, :geometry.B], log.body_power[0, :geometry.B] = packet["bodies"]
        for j, rid in zip(*packet["chief_stops"], strict=True):
            log.chief_of[0].setdefault(int(j), []).append(log.chief_key[int(rid)])
        log.escaped[0] = packet["escapes"][0].size
        if log.escaped[0]:
            log.escape_chunks.append((np.zeros_like(packet["escapes"][0]), *packet["escapes"]))
        for name, hit_packets in (("hits", log.seen_chunks), ("ghost_hits", log.ghost_chunks)):
            if name in packet:
                cols = packet[name]
                values = (np.zeros_like(cols[0]), *cols)
                if batch.polarized:
                    values = (*values[:-2], cols[-2].view(np.complex128), cols[-1])
                hit_packets.append(values)
        if log.pol_track:
            log.weight["pol_met"][0], log.weight["pol_passed"][0] = packet["polarizers"]
        if batch.ghosting:
            if packet["ghost_budget_exceeded"]:
                note_budget(0)
            primary, dropped = packet["ghost_limits"]
            if dropped:
                note_max_rays(0, primary, dropped)
        if "segments" in packet:
            cols = packet["segments"]
            log.history = cols[:12] + ((cols[12].view(np.complex128),) if batch.polarized else ())
        log.ghost_history = packet.get("ghost_segments")
        log.tirs[0], log.at_limit[0] = packet["tirs"], packet["at_limit"]
        if packet["ray_limit"]:
            log.notes[0].append(f"stopped: ray count exceeded max_rays={options.max_rays} after beam splitting")
    return geometric
