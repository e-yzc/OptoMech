"""Reassemble native and coupled histories, crossings and beamlets into per-scene results."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import mechanics
from .. import wave as wavemod
from .._native import native
from ..scene import Scene
from ..wave.masked import PupilHits, focal_pupil
from . import kernels as K
from .batch import Geometry, TraceOptions
from .path_state import detector_jones, unpack_via
from .ray_launch import Launch
from .recording import Recording


@dataclass
class TraceResult:
    device: str
    dtype: str
    rays_launched: int
    chief_ray_ids: dict[str, int]
    # One row per straight piece of a ray. surface is the index hit, -1 if it escaped, or -2 if a
    # hardware body stopped it; seg_blocker then indexes `blockers`.
    seg_start: np.ndarray
    seg_end: np.ndarray
    seg_ray: np.ndarray
    seg_surface: np.ndarray
    seg_wavelength_nm: np.ndarray
    seg_bounce: np.ndarray
    seg_blocker: np.ndarray
    # Per detector: local x, y, local direction, opl, power, ray id, wavelength.
    detector_hits: dict[str, dict[str, np.ndarray]]
    surface_hits: list[int]
    surface_clipped: list[int]
    surface_wrong_medium: list[int]
    surface_stopped: list[int] = field(default_factory=list)  # rays absorbed by the ring around an aperture
    surface_from_behind: list[int] = field(default_factory=list)  # rays reaching a detector's back, absorbed unrecorded
    # The power those rays carry, per surface: what passed outside its aperture, what its housing ring stopped,
    # what reached it (for a lens edge, what it stopped) and what reached a detector from behind.
    clipped_power: list[float] = field(default_factory=list)
    stopped_power: list[float] = field(default_factory=list)
    hit_power: list[float] = field(default_factory=list)
    from_behind_power: list[float] = field(default_factory=list)
    # Per surface with an annulus aperture (an iris, a mirror with a hole), the rays of the light itself that passed
    # through its hole (crossed its vertex plane within the hole radius on their way to what they met next) and their
    # power; 0 for every other surface. Light that passes out and back counts each time.
    surface_through: list[int] = field(default_factory=list)
    through_power: list[float] = field(default_factory=list)
    escaped: int = 0
    # The power of the light itself (order 0: child rays of splits and diffraction orders included, ghost rays not)
    # that left the scene without meeting anything more: what ends on no detector, block, absorbing surface or
    # hardware. escaped_light: the same by source and by the element the light last met (None: it met nothing), most
    # power first: [{"source", "element", "rays", "power"}].
    escaped_power: float = 0.0
    escaped_light: list[dict] = field(default_factory=list)
    total_internal_reflections: int = 0
    stopped_at_bounce_limit: int = 0
    # Hardware that stops rays: one entry per body, with the rays and power it took.
    blockers: list[dict] = field(default_factory=list)
    blocking: bool = True
    notes: list[str] = field(default_factory=list)
    # Ghost rays (light reflected at refracting surfaces, traced up to ghost_order reflections): kept apart from the
    # light above, which every count, power, hit and segment above is. ghost_hits: per detector, what detector_hits
    # holds, plus "order" (the ray's reflections); ghost_segments: start, end, ray, surface, wavelength_nm, order.
    ghost_order: int = 0
    ghost_hits: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    ghost_segments: dict[str, np.ndarray] = field(default_factory=dict)
    # Where a wave source's field is traced: per detector, row for row with detector_hits, each ray's reflections
    # ("reflections": mirrors, the reflected child of a split, total internal reflections; "splitter_reflections":
    # those of a split among them) and "frame" (n, 2): its source's launch-plane x axis carried along the ray (reflected
    # where it reflects, kept square to it where it refracts), in the detector's local x and y. wave.attach takes the
    # field's phase from them; "splitter_phase" too (rad: what its splitter reflections add beyond i), only where some
    # splitter's phase_deg is not 90. Empty for a trace without a traced field.
    reflections: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    # Diffraction orders of phase surfaces (gratings, phase plates) that do not propagate, of the light itself: one
    # entry per surface (index into traced_surfaces), order and wavelength, with the rays that met the surface there
    # and the power that order would have carried. A ray goes on in the first traced order that propagates, and stops
    # (status EVANESCENT) where none does.
    evanescent: list[dict] = field(default_factory=list)
    # Per segment, row for row with seg_start (empty where segments are not recorded): seg_status, what happened at
    # its end (a kernels status: CONTINUES, ESCAPED, BLOCKED, RING, EDGE_STOP, DETECTED, ...); seg_opl, the optical
    # path the ray carried at its start (mm, as a detector would record it: the travel along the segment adds
    # seg_index times its length, and a surface's own addition, an ideal lens or a phase surface, shows as the step
    # to the next segment's seg_opl); seg_index, the index of the medium it crosses; seg_power, the power it
    # carries; seg_clipped, the first surface (traced_surfaces) whose aperture it passed just outside of, -1 for
    # none (what surface_clipped counts). seg_field: where polarization is traced, E (n, 3) complex in world
    # coordinates (unit vector times amplitude phase, zero for scalar sources in a mixed trace), else empty.
    # Per polarizer (index into traced_surfaces) of a polarized scene: the power of the light that met it for the first
    # time along its ray ("met": the forward light; light coming back through it has met it before) and the power of
    # that light it passed ("passed"). Empty where the scene has no polarizer.
    polarizer_light: list[dict] = field(default_factory=list)
    seg_status: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    seg_opl: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seg_index: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seg_power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seg_clipped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    seg_field: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.complex128))
    # A scene that names no polarization but where a wave source reaches a detector along two or more paths (an
    # interferometer) is traced as unpolarized light (trace_many): per such source, the
    # detectors where its paths meet. Empty otherwise.
    unpolarized_interference: dict[str, list[str]] = field(default_factory=dict)
    # Each ray's power at launch, by ray id (before a polarized scene's copies): what wave.paraxial takes a cut beam's
    # passed share from.
    launch_power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Opt-in event columns of the launched rays and their children, including
    # terminal ghost flux and positive flux dropped by a tracing limit.
    power_events: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    # Per source, plane, ghost order, accepted or rejected crossing power.
    plane_power: np.ndarray | None = field(default=None, repr=False)
    # At least one finite-difference trace was cut short by a tracing limit. Its missing beamlets may be
    # numerical losses even where the measured rays themselves all reached the detector.
    wave_neighbour_limited: bool = False
    # Actual launch count including neighbours, polarization copies, paraxial chiefs and automatic retraces.
    # rays_launched above counts the distinct ray IDs of the scene, shared by copies and neighbours.
    rays_traced: int = 0
    # Optional exact ancestry, including links from a ghost to its primary parent. IDs are local to this trace
    # invocation and shared with ghost_segments['id']. A parent of -1 denotes a launch.
    segment_recording: bool | str = True
    # Bounded replay retains representative trees for this source and detector,
    # with the count of forward arrivals from all launch windows.
    route_census: tuple[str, str, int] | None = None
    segment_links: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


def _monitor_rows(hits, direction):
    z = hits["dir"][:, 2]
    return z > 0 if direction == "forward" else z < 0


def paths_meet(scene: Scene, detector_hits: dict[str, dict]) -> dict[str, list[str]]:
    """Detectors reached by multiple illuminated optical paths of one wave source. Use the same ray data in
    geometric and field runs. Ignore passive monitors along a path, ghosts and zero-power branches. Beamlet
    analysis may later join pieces of a beam at a continuous seam, e.g. a whole-wave phase step."""
    out: dict[str, list[str]] = {}
    if not any(src.wave for src in scene.sources):
        return out
    ends = np.cumsum([src.rays for src in scene.sources])
    for name, hits in detector_hits.items():
        path = hits.get("optical_path", hits["path"])
        if path.size < 2 or (path == path[0]).all():
            continue
        owner = np.searchsorted(ends, hits["ray"], side="right")
        for index in native.interfering_sources(owner, path, hits["power"], len(scene.sources)):
            if scene.sources[index].wave:
                out.setdefault(scene.sources[index].name, []).append(name)
    return out


def _grouped_sums(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> list[tuple[tuple[int, int], int, float]]:
    """The pairs (a, b) that occur, in order, each with how many rows have it and the sum of their w."""
    return native.grouped_sums(a, b, w)


def collect(scenes: list[Scene], geometry: Geometry, batch: Launch, log: Recording, options: TraceOptions,
            follows, block, launch_counts, replay, selective, interference) -> list[TraceResult]:
    # Split what was gathered by entry, keeping each entry's own order.
    def columns(chunks):
        return list(chunks[0]) if len(chunks) == 1 else [np.concatenate(col) for col in zip(*chunks, strict=True)]

    def grouped(key):
        """A stable order of the rows by key, and where each key's rows start in it; slices where already in order."""
        if key.size < 2 or bool((key[1:] >= key[:-1]).all()):
            return None, key
        order = np.argsort(key, kind="stable")
        return order, key[order]

    def pick(order, a, b):
        return slice(a, b) if order is None else order[a:b]

    seg_by: list[list[np.ndarray] | None] = [None] * batch.E
    if log.history is not None:
        seg_by[0] = list(log.history)
    ghost_seg_by: list[list[np.ndarray] | None] = [None] * batch.E
    link_names = ("id", "parent", "path", "wrong_medium")
    if log.ghost_history is not None:
        ghost_seg_by[0] = list(log.ghost_history)
    if log.segs or log.ghost_segs:
        # A column at a time, each bounce's pieces let go once joined (and the ghosts' split off a column at a time):
        # the segments are held about once, not two or three times over.
        by_col: list = [list(col) for col in zip(*log.segs, strict=True)]
        log.segs.clear()
        ghost_by_col: list = [list(col) for col in zip(*log.ghost_segs, strict=True)]
        log.ghost_segs.clear()
        seg_cols: list[np.ndarray] = []
        gcols: list[np.ndarray] = []
        for ci in range(max(len(by_col), len(ghost_by_col))):
            # Join both views of each shared column together to release its backing storage.
            for chunks, dest in ((by_col, seg_cols), (ghost_by_col, gcols)):
                if ci < len(chunks):
                    col, chunks[ci] = chunks[ci], None
                    dest.append(col[0] if len(col) == 1 else np.concatenate(col))
                    del col
        if options.record_paths:
            seg_cols.extend(columns(log.link_columns))
            log.link_columns.clear()
        if not log.compact and (ghostly := seg_cols[8] > 0).any():
            # Gather only published ghost columns. A full drawing can carry a million
            # ghosts but never uses their OPL, field or clipping history.
            selected = list(range(9))
            if options.record_power:
                selected.append(12)
            if options.record_paths:
                selected.extend((9, 11, 13, *range(len(seg_cols) - 4, len(seg_cols))))
                if not options.record_power:
                    selected.append(12)
            ghosts, primary = np.flatnonzero(ghostly), np.flatnonzero(~ghostly)
            gathered = {}
            for ci, column in enumerate(seg_cols):
                if ci in selected:
                    gathered[ci] = column.take(ghosts, axis=0)
                seg_cols[ci] = column.take(primary, axis=0)
            gcols = [gathered[ci] for ci in selected]
            del ghosts, primary, gathered, column
        if gcols:
            order, ordered = grouped(gcols[0])
            bounds = np.searchsorted(ordered, np.arange(batch.E + 1))
            for e in range(batch.E):
                sel = pick(order, bounds[e], bounds[e + 1])
                if bounds[e + 1] > bounds[e]:
                    ghost_seg_by[e] = [c[sel] for c in gcols[1:]]
        if seg_cols:
            order, ordered = grouped(seg_cols[0])
            bounds = np.searchsorted(ordered, np.arange(batch.E + 1))
            for e in range(batch.E):
                sel = pick(order, bounds[e], bounds[e + 1])
                seg_by[e] = [c[sel] for c in seg_cols[1:8] + seg_cols[9:]]

    def hits_of(chunks: list[tuple], extra: tuple[str, ...] = ()) -> list[dict]:
        """Detector hits gathered per bounce, by entry and detector, in their order; `extra` names the columns past
        the eighth ("via" is unpacked)."""
        out: list[dict] = [{} for _ in range(batch.E)]
        if not chunks:
            return out
        cols = columns(chunks)
        order, ordered = grouped(cols[0] * geometry.S + cols[1])
        uniq, first = np.unique(ordered, return_index=True)
        for u, a, b in zip(uniq, first, [*first[1:], ordered.size]):
            e, k = divmod(int(u), geometry.S)
            sel = pick(order, a, b)
            r = cols[2][sel]
            surface = geometry.surfaces[batch.entries[e][0]][k]
            # Select crossings before attaching any wave, ghost or polarization columns.
            # The raw surface counts and ray paths still include every physical crossing.
            if surface.monitor_direction != "both":
                keep_hit = r[:, 4] > 0 if surface.monitor_direction == "forward" else r[:, 4] < 0
                if not keep_hit.any():
                    continue
                sel = a + np.flatnonzero(keep_hit) if order is None else order[a:b][keep_hit]
                r = r[keep_hit]
            h = out[e][surface.name] = {
                "x": r[:, 0].copy(), "y": r[:, 1].copy(),
                "dir": r[:, 2:5].copy(), "opl": cols[3][sel].copy(),
                "power": cols[4][sel].copy(), "ray": cols[5][sel].copy(),
                "wavelength_nm": cols[6][sel].copy(), "path": cols[7][sel].copy()}
            for i, name in enumerate(extra[:len(cols) - 8], 8):
                if replay is not None and e and name not in ("optical_path", "pol_copy"):
                    continue
                if name == "optical_path" and not geometry.has_monitor[batch.ent_geo[e]]:
                    continue
                if name == "via":
                    h[name] = unpack_via(cols[i][sel])
                elif name == "jones":
                    R = geometry.SF[batch.ent_geo[e], k, K.R0:K.R0 + 9].reshape(3, 3)
                    h[name] = detector_jones(cols[i][sel] @ R, h["dir"])
                else:
                    h[name] = cols[i][sel].copy()
        return out

    turned: tuple[str, ...] = ("reflections", "splitter_reflections", "frame", "foci")
    if batch.counting and batch.phasing:
        turned += ("splitter_phase",)
    polar = ("jones", "pol_copy") if batch.polarized else ()
    optical = ("optical_path",) if geometry.monitors else ()
    hits_by = hits_of(log.seen_chunks, optical + (turned if batch.counting else ()) + polar +
                      (("_group", "_bounce") if replay is not None else ()))
    ghost_hits_by = hits_of(log.ghost_chunks, ("order", "via") + polar)
    log.seen_chunks.clear()
    log.ghost_chunks.clear()
    if replay is not None:
        # If even the first launch range already requires a Jones retrace,
        # retain the path census but skip its unused scalar transfer maps.
        if replay.window.first == 0 and interference and not batch.polarized:
            replay.retry = bool(paths_meet(scenes[0], hits_by[0]))
        if replay.physical and not replay.retry:
            replay.witnesses(seg_by[0], log.at_limit[0])
        if not replay.collect(hits_by, batch.launch_state, log.count, log.weight, log.body_rays, log.body_power, log.tirs, log.at_limit, log.escaped,
                              log.chief_of, log.escape_chunks, log.evanescent):
            return []
        if replay.physical:
            seg_by[0] = replay.route_columns()
    lost_by: list[list[dict]] = [[] for _ in range(batch.E)]
    if log.evanescent:
        lost_cols = columns(log.evanescent)
        keys = np.stack(lost_cols[:4], 1)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        rays, lost_power = np.bincount(inverse, minlength=len(uniq)), np.bincount(inverse, lost_cols[4], len(uniq))
        for (e, k, j, w), r, pw in zip(uniq.tolist(), rays.tolist(), lost_power.tolist()):
            e, k = int(e), int(k)
            lost_by[e].append({"surface": k, "order": float(geometry.SF[batch.ent_geo[e], k, K.PH_M + int(j)]),
                               "wavelength_nm": float(w), "rays": int(r), "power": float(pw)})

    # Automatic polarization depends on the crossings recorded by the scene, just as for
    # irradiance. Narrow a beam request only afterwards, before assigning its beamlets.
    meets = [paths_meet(sc, hits_by[g]) if interference and not batch.pol_scene[g] else {}
             for g, sc in enumerate(scenes)]
    if geometry.monitors:
        for e, (g, _) in enumerate(batch.entries):
            for surface in geometry.surfaces[g]:
                direction = surface.monitor_selection
                if direction is None:
                    continue
                for packet in (hits_by[e], ghost_hits_by[e]):
                    hits = packet.get(surface.name)
                    if hits is None:
                        continue
                    keep_hit = _monitor_rows(hits, direction)
                    if keep_hit.any():
                        packet[surface.name] = {key: v[keep_hit] for key, v in hits.items()}
                    else:
                        del packet[surface.name]
    if batch.polarized:  # the field's keys only where the scene is polarized
        for e, (g, _) in enumerate(batch.entries):
            for hits in (*hits_by[e].values(), *ghost_hits_by[e].values()):
                if not batch.pol_scene[g] or (selective and not hits["jones"].any()):
                    hits.pop("jones", None)
                    hits.pop("pol_copy", None)
    # The reflections are kept beside the hits (TraceResult.reflections), not among them.
    # Counting is decided for the whole batch; a scene keeps the block only as it would traced alone: where its own
    # field is traced, with splitter_phase only where its own splitters have one.
    def own_turns(e: int, hits: dict) -> dict:
        popped = {name: {k: h.pop(k) for k in turned} for name, h in hits.items()} if batch.counting else {}
        g = batch.entries[e][0]
        if not (batch.launches[g] and batch.waves[g]):
            return {}
        if batch.phasing and batch.split_extra is not None and not batch.split_extra[g].any():
            for block in popped.values():
                block.pop("splitter_phase", None)
        return popped

    turns_by = [own_turns(e, hits) for e, hits in enumerate(hits_by)]

    # The light that left each scene, by source and by the element it last met.
    escaped_by: list[tuple[float, list[dict]]] = [(0.0, []) for _ in range(batch.E)]
    if log.escape_chunks:
        ecols = columns(log.escape_chunks)
        for e in np.unique(ecols[0]).tolist():
            g = batch.entries[e][0]
            sel = ecols[0] == e
            ids, lasts, pw = ecols[1][sel], ecols[2][sel], ecols[3][sel]
            starts = np.array([batch.chiefs[e][s.name] for s in scenes[g].sources], dtype=np.int64)
            src = np.searchsorted(starts, ids, side="right") - 1
            light = [{"source": scenes[g].sources[si].name, "element": geometry.surfaces[g][k].element if k >= 0 else None,
                      "rays": r_, "power": p_} for (si, k), r_, p_ in _grouped_sums(src, lasts, pw)]
            light.sort(key=lambda r: -r["power"])
            escaped_by[e] = (float(pw.sum()), light)

    events = log.power_events.split(batch.E) if log.power_events is not None else None
    results: list[TraceResult] = []
    for g, sc in enumerate(scenes):
        e, ns = g, int(geometry.n_surf[g])  # entry g is scene g as such
        res = TraceResult(
            device="cpu", dtype="float64",
            rays_launched=sum(s.rays for s in sc.sources), chief_ray_ids=batch.chiefs[e],
            # The segments are set below, in both branches.
            seg_start=None, seg_end=None, seg_ray=None, seg_surface=None, seg_wavelength_nm=None, seg_bounce=None,  # type: ignore[arg-type]
            seg_blocker=None, blocking=block, detector_hits=hits_by[e],  # type: ignore[arg-type]
            surface_hits=log.count["hits"][e, :ns].tolist(), surface_clipped=log.count["clipped"][e, :ns].tolist(),
            surface_wrong_medium=log.count["wrong"][e, :ns].tolist(), surface_stopped=log.count["stopped"][e, :ns].tolist(),
            surface_from_behind=log.count["behind"][e, :ns].tolist(), clipped_power=log.weight["clipped"][e, :ns].tolist(),
            stopped_power=log.weight["stopped"][e, :ns].tolist(), hit_power=log.weight["hit"][e, :ns].tolist(),
            from_behind_power=log.weight["behind"][e, :ns].tolist(), escaped=int(log.escaped[e]),
            surface_through=log.count["through"][e, :ns].tolist(), through_power=log.weight["through"][e, :ns].tolist(),
            escaped_power=escaped_by[e][0], escaped_light=escaped_by[e][1],
            total_internal_reflections=int(log.tirs[e]), stopped_at_bounce_limit=int(log.at_limit[e]), notes=log.notes[e],
            ghost_order=batch.orders[g], ghost_hits=ghost_hits_by[e], reflections=turns_by[e], evanescent=lost_by[e],
            unpolarized_interference=meets[g], rays_traced=launch_counts[g], segment_recording=options.record_segments,
        )
        if events is not None:
            res.power_events = events[e]
            if res.power_events:
                targets = res.power_events["surface"]
                targets[targets >= geometry.S] -= geometry.S-ns
        if log.plane_tallies is not None:
            res.plane_power = np.ascontiguousarray(log.plane_tallies[e, :len(sc.sources), :, :batch.orders[g]+1])
        if log.pol_track:
            res.polarizer_light = [{"surface": k, "met": float(log.weight["pol_met"][e, k]),
                                    "passed": float(log.weight["pol_passed"][e, k])}
                                   for k in np.nonzero(geometry.pbit[g] >= 0)[0].tolist()]
        ghost_seg = ghost_seg_by[e]
        if ghost_seg is not None:
            names: tuple[str, ...] = ("start", "end", "ray", "surface", "wavelength_nm", "bounce", "blocker", "order")
            if options.record_power:
                names += ("power",)
            if options.record_paths:
                names += ("status", "index", "clipped", *link_names)
                if not options.record_power:
                    names += ("power",)
            res.ghost_segments = dict(zip(names, (np.ascontiguousarray(x) for x in ghost_seg), strict=True))
        res.blockers = [{"element": b.owner, "role": b.role, "part": b.part, **({"piece": b.piece} if b.piece else {}),
                         "what": mechanics.describe(b),
                         "rays": int(log.body_rays[e, j]), "power": float(log.body_power[e, j]),
                         "chief_ray_of": log.chief_of[e].get(j, [])} for j, b in enumerate(geometry.bodies[g])]
        seg = seg_by[e]
        if replay is not None and replay.physical:
            res.segment_recording = "routes"
            res.route_census = (replay.physical["source"], replay.physical["detector"], replay.arrivals)
        if options.record_paths:
            res.segment_links = dict(zip(link_names, (np.ascontiguousarray(c) for c in seg[-4:]) if seg is not None
                                         else (np.empty(0, dtype=np.int64) for _ in link_names), strict=True))
        if seg is None:
            res.seg_start, res.seg_end = np.zeros((0, 3)), np.zeros((0, 3))
            res.seg_ray, res.seg_surface = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
            res.seg_wavelength_nm, res.seg_bounce = np.zeros(0), np.zeros(0, dtype=np.int64)
            res.seg_blocker = np.zeros(0, dtype=np.int64)
        else:
            (res.seg_start, res.seg_end, res.seg_ray, res.seg_surface, res.seg_wavelength_nm, res.seg_bounce,
             res.seg_blocker, res.seg_status, res.seg_opl, res.seg_index, res.seg_power, res.seg_clipped) = (
                np.ascontiguousarray(x) for x in seg[:12])
            if batch.pol_scene[g]:
                res.seg_field = np.ascontiguousarray(seg[12])
        for el in sc.elements:
            hits = res.detector_hits.get(el.name)
            if hits is not None and el.mode_field is not None:  # the fibre's mode at each hit's wavelength
                hits["mode_radius_mm"] = el.mode_field.diameter_mm(hits["wavelength_nm"]) / 2
        # trace_many replaces this scalar result with its polarization retrace. Keep the
        # path crossings and launch accounting, but only build beamlets for retained results.
        replaced = bool(meets[g]) and g not in follows and not selective
        if batch.launches[g] and batch.waves[g] and not replaced:
            roles = [i for i, (gg, role) in enumerate(batch.entries) if gg == g and role]
            limits: dict[str, list[str]] = {}
            for entry, offset in zip(roles, ("position x", "position y", "direction x", "direction y"), strict=True):
                if log.at_limit[entry]:
                    limits.setdefault(f"max_bounces={options.max_bounces}", []).append(offset)
                for note in log.notes[entry]:  # neighbour traces carry no ghosts, so only a ray limit can stop them
                    limits.setdefault(note.removeprefix("stopped: "), []).append(offset)
            res.wave_neighbour_limited = bool(limits)
            for cause, offsets in limits.items():
                res.notes.append(f"Incomplete wave neighbour tracing ({', '.join(offsets)}): {cause}. "
                                 "The field may be missing beamlets. Raise the tracing limit.")
            launch_power, launch_opl = batch.launch_state[g]
            for name, hits in res.detector_hits.items():
                wavemod.attach(hits, batch.launches[g], sc.sources, batch.chiefs[e], launch_power, launch_opl,
                               [hits_by[r].get(name) for r in roles], wavemod.DIFFERENTIAL, turns_by[e].get(name))
                pupil = focal_pupil(sc, name)
                if pupil is not None and not any(body["power"] > 0 for body in res.blockers):
                    res.detector_hits[name] = PupilHits(hits, pupil)
        res.launch_power = batch.launch_state[g][0]
        results.append(res)
    return results
