"""Construct launch rows, polarization copies and wave neighbours for a batch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .. import wave as wavemod
from .._native import native
from ..parts import materials
from ..scene import GHOST_ORDER_MAX, Scene, SceneError
from ..scene.aiming import UnreachableAim, resolve_aim
from . import kernels as K
from .batch import Geometry


def _aim_directions(scene, src, starts):
    aim = resolve_aim(scene, src, starts)
    if not aim.valid.all():
        bad = np.flatnonzero(~aim.valid)
        raise UnreachableAim(f"source '{src.name}': pupil aim has unreachable geometry for {len(bad)} "
                             f"ray(s), starting at launch row {bad[0] + 1}")
    return aim.directions


@dataclass(frozen=True)
class _LaunchWindow:
    first: int
    stop: int
    totals: dict[str, float]
    aimed: dict[str, np.ndarray]


def _launch_batches(scene: Scene, batch_size: int):
    """Retain scene-wide IDs and normalize each source once, before dividing its pupil."""
    if batch_size < 1 or any(s.wave for s in scene.sources):
        raise SceneError("batched launch requires a positive batch size and geometric sources")
    for window in _launch_windows(scene, batch_size):
        yield _launch(scene, {}, window=window)


def _launch_windows(scene: Scene, batch_size: int):
    """Shared normalization and aimed directions for geometric and mixed replay."""
    totals, aimed = {}, {}
    for src in scene.sources:
        if src.given is None:
            continue
        if isinstance(src.given, np.ndarray):
            totals[src.name] = src.given[:src.rays, 6].sum(dtype=np.float64)
        else:
            totals[src.name] = np.fromiter((r[6] for r in src.given), dtype=float, count=src.rays).sum()
        if src.aim is not None:
            # A user solver may depend on the full grid and must only run once.
            rows = np.asarray(src.given[:src.rays], dtype=float)
            aimed[src.name] = _aim_directions(scene, src, src.position + rows[:, :3] @ src.frame)
    total = sum(s.rays for s in scene.sources)
    for first in range(0, total, batch_size):
        yield _LaunchWindow(first, min(first + batch_size, total), totals, aimed)


def _launch(scene: Scene, launches: dict, role: int = 0, eps: tuple[float, float] = (0.0, 0.0),
            *, window: _LaunchWindow | None = None):
    """The rays of every source. role 1-4 launches only the wave sources' rays, each offset by eps in launch-plane
    x, y, direction x or direction y: the neighbours that give each ray's transfer matrix."""
    pos, direc, wl, power, ray_id, opl, chief = [], [], [], [], [], [], {}
    offset = 0
    for src in scene.sources:
        n = src.rays
        chief[src.name] = offset
        offset += n
        if role and src.name not in launches:
            continue
        first = 0
        if window is not None:
            first = max(0, window.first - chief[src.name])
            n = min(n, window.stop - chief[src.name]) - first
            if n <= 0:
                continue
        frame = np.array(src.frame, dtype=np.float64)  # rows: the source's axes in world coordinates
        origin = np.array(src.position, dtype=np.float64)
        start = np.zeros(n)
        weight = np.full(n, 1 / src.rays)
        if src.name in launches:
            L = launches[src.name]
            lp, ld = L.pos[first:first + n].copy(), L.dir[first:first + n].copy()
            if role in (1, 2):
                lp[:, role - 1] += eps[0]
            elif role in (3, 4):
                ld[:, role - 3] += eps[1]
                ld[:, 2] = np.sqrt(1 - (ld[:, :2] ** 2).sum(-1))
            pos.append(origin + lp @ frame)
            direc.append(ld @ frame)
            start = np.array(L.opl0[first:first + n], dtype=np.float64)
            weight = np.array(L.weight[first:first + n], dtype=np.float64)
        elif src.given is not None:  # a 'rays' source: its own rays (the first n of them), in its frame
            rows = np.asarray(src.given[first:first + n], dtype=np.float64)
            starts = origin + rows[:, :3] @ frame
            pos.append(starts)
            if src.aim is None:
                direc.append(rows[:, 3:6] @ frame)
            else:
                direc.append(_aim_directions(scene, src, starts) if window is None
                             else window.aimed[src.name][first:first + n])
            weight = rows[:, 6] / (rows[:, 6].sum() if window is None else window.totals[src.name])
        else:
            point = src.type != "collimated"
            p, d = native.pupil_columns(src.position, src.frame, point,
                                        src.half_angle_deg if point else src.diameter,
                                        first, first + n, src.rays, src.preview_pupil)
            pos.append(p)
            direc.append(d)
        wl.append(np.full(n, float(src.wavelength_nm)))
        power.append(src.power * weight)
        begin = chief[src.name] + first
        ray_id.append(np.arange(begin, begin + n, dtype=np.int64))
        opl.append(start)
    if not pos and role and window is not None:
        # This launch range only intersects geometric sources.
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0, dtype=np.int64), np.empty(0), chief
    cat = np.concatenate
    return cat(pos), cat(direc), cat(wl), cat(power), cat(ray_id), cat(opl), chief


def min_child_power_of(scene: Scene, value: float | None = None) -> float:
    """The share of its parent's power a child ray must exceed to be traced (trace's `min_child_power`): `value`
    where given, else the scene's `children: {min_power}`, else 0."""
    x = scene.min_child_power if value is None else value
    if x is None:
        return 0.0
    if not 0 <= x < 1:
        raise SceneError(f"min_child_power must be from 0 to below 1 (a share of the parent ray's power), not {x}")
    return float(x)


def _copies(src, polarized: bool, selective: bool) -> int:
    """Automatic retraces mark only the sources whose paths met. Explicit polarization applies scene-wide."""
    return 2 if polarized and (not selective or src.polarization_given) and _jones(src) is None else 1


def _launch_count(scene: Scene, polarized: bool, neighbours: bool = False, selective: bool = False) -> int:
    """Count polarization copies as _polarize_launch does, optionally including the four wave neighbour traces."""
    return sum(s.rays * _copies(s, polarized, selective) * (5 if neighbours and s.wave else 1)
               for s in scene.sources)


def _jones(source):
    """A source's Jones vector (Ex, Ey) along its local x and y, or None for unpolarized light (Source.polarization)."""
    return source.polarization


def _polarize_launch(sources, rays: list[np.ndarray], selective: bool = False, *, offset: int = 0) -> list[np.ndarray]:
    """The launched rays of these sources (pos, direc, wl, power, ray_id, opl, in launch order, as _launch gives them)
    with each ray's field E (n, 3) complex and its copy index (n,) int8 added. A polarized source's E is its Jones
    vector along its local x and y, both made square to the ray. An LP01 launch rotates both axes by the
    shortest rotation from z to the ray, reversing detector_jones. Other sources use the projected basis
    (for a ray off the source axis: x projected across it,
    y = d x x). A ray within 1e-6 rad of local x or -x, where x has no direction across it, takes its basis
    from local y instead: y projected across the ray, x = y x d (a ray along +x: x' = -z, y' = y). The two are the same
    for a ray leaving x or -x towards the axis +z without a local y component (a fan in the x-z plane); elsewhere the
    switch turns the basis about the ray by the ray's azimuth about x, as the projected basis itself turns there with
    that azimuth, and only within 1e-6 rad of x. An unpolarized source is launched twice, E along x (copy 0) and
    along y (copy 1), each copy with half the power: two incoherent copies of the same rays, the second after the
    first."""
    pos, direc, wl, power, ray_id, opl = rays
    out: list[list[np.ndarray]] = [[] for _ in range(8)]
    at = -offset
    for src in sources:
        sl = slice(max(0, at), max(0, at + src.rays))
        at += src.rays
        d = direc[sl]
        if not len(d):
            continue
        if selective and not src.polarization_given:
            # Zero field is the kernels' scalar ray, as in a batch mixing scalar and polarized scenes.
            for i, a in enumerate(rays):
                out[i].append(a[sl])
            out[6].append(np.zeros((len(d), 3), dtype=np.complex128))
            out[7].append(np.zeros(len(d), dtype=np.int8))
            continue
        e1, e2 = native.launch_basis(np.ascontiguousarray(d, dtype=np.float64), src.frame, src.reciprocal_basis)
        jones = _jones(src)
        if jones is None:
            copies = [(e1.astype(np.complex128), power[sl] * 0.5, 0), (e2.astype(np.complex128), power[sl] * 0.5, 1)]
        else:
            copies = [(complex(jones[0]) * e1 + complex(jones[1]) * e2, power[sl], 0)]
        for field_, pw, c in copies:
            for i, a in enumerate((pos[sl], d, wl[sl], pw, ray_id[sl], opl[sl], field_,
                                   np.full(len(d), c, dtype=np.int8))):
                out[i].append(a)
    return [np.concatenate(x) for x in out]


def _launch_medium(sources, chiefs, ids):
    starts = np.array([chiefs[s.name] for s in sources], dtype=np.int64)
    indices = np.array([1.0 if s.medium is None else
                        float(materials.refractive_index(s.medium, s.wavelength_nm / 1000)) for s in sources])
    return indices[np.searchsorted(starts, ids, side="right") - 1]


class InitialRays(NamedTuple):
    """Live columns consumed by the first bounce, in entry and launch order."""

    pos: np.ndarray
    direc: np.ndarray
    wl: np.ndarray
    wi: np.ndarray
    power: np.ndarray
    opl: np.ndarray
    n_med: np.ndarray
    ray_id: np.ndarray
    path: np.ndarray
    ent: np.ndarray
    field_columns: tuple
    wave_columns: tuple


@dataclass(slots=True)
class Launch:
    """Per-entry bookkeeping retained for gathering results after transport."""

    waves: list
    launches: list
    entries: list
    chiefs: list
    orders: list
    pol_scene: list
    monitor_only: list
    launch_state: dict
    E: int
    budget: int
    polarized: bool
    counting: bool
    phasing: bool
    ghosting: bool
    has_axis: bool
    gmax: np.ndarray
    cmin: np.ndarray
    ent_geo: np.ndarray
    ent_role: np.ndarray
    recorded: np.ndarray
    NTAB: np.ndarray
    split_extra: np.ndarray | None
    initial: InitialRays | None


def launch_batch(scenes: list[Scene], geometry: Geometry, follows, pol_scene, wave, selective,
                 ghost_order, budget, min_child_power, record_segments, launch_counts, stream, launch, replay) -> Launch:
    G = len(scenes)
    S, SI, nearest = geometry.S, geometry.SI, geometry.nearest
    surfaces = geometry.surfaces
    # Wave sources start where their beam meets the first surface: one ray down each axis, all scenes at once. A
    # monitor (a plane that measures and passes the light as it is) is not that surface: the ray goes on through it,
    # if no optic follows, the last monitor sets the launch distance. Warn about that exception.
    monitor_only: list[tuple[int, str]] = []
    waves = [any(s.wave for s in sc.sources) if wave is None else wave for sc in scenes]
    axis = [(g, s) for g, sc in enumerate(scenes) for s in sc.sources if s.wave]
    launches: list[dict] = [{} for _ in scenes]
    if replay is not None and replay.launches is not None:
        launches, monitor_only = replay.launches
    elif axis:
        a_pos = np.array([s.position for _, s in axis], dtype=float)
        a_dir = np.array([s.frame[2] for _, s in axis], dtype=float)
        a_geo = np.array([g for g, _ in axis], dtype=np.int64)
        t, k, _ = nearest(a_pos, a_dir, a_geo, bodies_too=False)
        on = (k >= 0) & (k < S)
        through = np.zeros(t.size, dtype=np.bool_)
        through[on] = SI[a_geo[on], k[on], K.I_KIND] == K.KIND["monitor"]
        step = t.copy()  # from the last monitor passed to the surface found behind it; t is the whole way so far
        for _ in range(S):
            if not through.any():
                break
            rows = np.nonzero(through)[0]
            a_pos[rows] += step[rows, None] * a_dir[rows]
            t2, k2, _ = nearest(a_pos[rows], a_dir[rows], a_geo[rows], bodies_too=False)
            on = (k2 >= 0) & (k2 < S)
            for row in rows[~on]:
                g, src = axis[row]
                if src.type == "gaussian":
                    monitor_only.append((g, src.name))
            step[rows[on]] = t2[on]
            t[rows[on]] += t2[on]  # nothing behind the last monitor: the beam starts there, where it is measured
            through[rows] = False
            through[rows[on]] = SI[a_geo[rows[on]], k2[on], K.I_KIND] == K.KIND["monitor"]
        for (g, s), ti in zip(axis, t):
            launches[g][s.name] = wavemod.launch(s, float(ti))

        if replay is not None:
            replay.launches = launches, monitor_only

    entries = [(g, 0) for g in range(G)]
    entries += [(g, role) for g in range(G) if launches[g] and waves[g] for role in (1, 2, 3, 4)]
    E = len(entries)
    # The Fresnel reflections a ray of each entry may take and still be traced: none in the neighbour traces, whose
    # rays only follow the light of the trace itself.
    if not 0 <= int(ghost_order) <= GHOST_ORDER_MAX:
        raise SceneError(f"ghost_order must be 0 to {GHOST_ORDER_MAX}, not {ghost_order}")
    orders = [0 if g in follows else int(ghost_order) for g in range(G)]
    gmax = np.array([orders[g] if role == 0 else 0 for g, role in entries], dtype=np.int64)
    ghosting = bool(gmax.any())
    # Each entry's ghost ray-bounces so far, against the budget: past it, no more ghost children (gmax 0) and the
    # ghost rays beyond the budget are dropped. The light itself is never touched.
    if budget < 0:
        raise SceneError(f"ghost_budget must be 0 or more ray-bounces, not {budget}")
    # The share of its parent's power a child must exceed to be made, per entry (a neighbour trace as its scene, so
    # its rays follow the same paths).
    mins = [min_child_power_of(sc, min_child_power) for sc in scenes]
    cmin = np.array([mins[g] for g, _ in entries], dtype=np.float64)
    # The sources each entry launches, in launch order (_launch): all of them for a scene traced as such, its wave
    # sources for a neighbour trace.
    launched = [[s for s in scenes[g].sources if role == 0 or s.name in launches[g]] for g, role in entries]
    # Polarization: where any scene of the batch is polarized, every ray carries its field E (complex, world
    # coordinates) and copy index; a scene that is not has E = 0 on its rays, which the kernels then trace as without.
    polarized = any(pol_scene)
    parts, chiefs, launch_state = [], [], {}
    for e, (g, role) in enumerate(entries):
        out = launch if launch is not None else _launch(scenes[g], launches[g], role,
                                                       wavemod.DIFFERENTIAL if role else (0.0, 0.0),
                                                       window=replay.window if replay is not None else None)
        parts.append(list(out[:6]))
        if role == 0:
            launch_state[g] = (out[3].copy(), out[5].copy())
        if pol_scene[g] and len(out[4]):
            launch_offset = 0
            if stream:
                # Neighbour entries omit geometric sources and their IDs
                # can have gaps. Count only the sources in this entry.
                launch_offset = int(out[4][0]) if not role else sum(
                    min(s.rays, max(0, int(out[4][0]) - out[6][s.name])) for s in launched[e])
            parts[-1] = _polarize_launch(launched[e], parts[-1], selective, offset=launch_offset)
        elif polarized:
            n0 = out[0].shape[0]
            parts[-1] += [np.zeros((n0, 3), dtype=np.complex128), np.zeros(n0, dtype=np.int8)]
        launch_counts[g] += len(parts[-1][0])
        chiefs.append(out[6])
    ent_geo = np.array([g for g, _ in entries], dtype=np.int64)
    # Neighbour traces keep only their detector hits; without record_segments no trace keeps segments.
    recorded = np.array([role == 0 and bool(record_segments) and g not in follows for g, role in entries],
                        dtype=np.bool_)
    # Each scene owns its wavelength axis. Its coatings and glass need only cover its own sources.
    wavelengths = [stream.wavelengths] if stream else [np.unique([s.wavelength_nm for s in sc.sources]) for sc in scenes]
    NTAB = stream.nt[None] if stream else K.stack([K.index_table(surfaces[g], wavelengths[g]) for g in range(G)])
    pos, direc, wl, power, ray_id, opl = (np.concatenate([p[i] for p in parts]) for i in range(6))
    pos, direc = np.ascontiguousarray(pos), np.ascontiguousarray(direc)
    ent = np.concatenate([np.full(p[0].shape[0], e, dtype=np.int64) for e, p in enumerate(parts)])
    wi = np.concatenate([np.searchsorted(wavelengths[g], parts[e][2]) for e, (g, _) in enumerate(entries)], dtype=np.int64)
    path = np.zeros(pos.shape[0], dtype=np.int64)
    field_columns: tuple = ()
    if polarized:
        efield = np.ascontiguousarray(np.concatenate([p[6] for p in parts]))
        pcopy = np.concatenate([p[7] for p in parts])
        path = pcopy.astype(np.int64) * wavemod.COPY_SEED  # the copy seeds the path key: two paths (wave.COPY_SEED)
        field_columns = (efield, pcopy)
    n_med = np.ones_like(power)
    if any(s.medium is not None for sc in scenes for s in sc.sources):  # a source in glass: its rays start there
        mediums = []
        for e, (g, _) in enumerate(entries):
            mediums.append(_launch_medium(scenes[g].sources, chiefs[e], parts[e][4]))
        n_med = np.concatenate(mediums)
    # Where a field is traced, each ray's reflections, splitter reflections among them, and its source's launch x axis
    # carried along (_turns): counted here from what the kernels return, so a trace without a field pays nothing.
    counting = any(launches[g] and waves[g] for g in range(G))
    split_extra = None
    phasing = False
    wave_columns: tuple = ()
    if counting:
        n_refl = np.zeros(pos.shape[0], dtype=np.int64)
        n_split = np.zeros(pos.shape[0], dtype=np.int64)
        # A plain splitter whose reflection phase is not the lossless 90 deg (scene.Surface.split_phase_deg): each
        # ray's sum of what its splitter reflections add beyond i (rad), only where some splitter has one.
        split_extra = np.zeros((G, max(S, 1)))
        for g, surfs in enumerate(surfaces):
            for k, sf_ in enumerate(surfs):
                if sf_.kind == "split" and sf_.split_phase_deg != 90.0:
                    split_extra[g, k] = math.radians(sf_.split_phase_deg - 90.0)
        phasing = bool(split_extra.any())
        # Each ray's line foci so far (_foci), and the wavefront curvature of its launch (a 'position' launch's; 0 for
        # an 'angle' launch, whose beamlets start at their waist, and for a source whose field is not traced).
        n_foci = np.zeros(pos.shape[0], dtype=np.int64)

        def launch_curvature(g, src):
            L = launches[g].get(src.name)
            return L.curvature if L is not None and L.kind == "position" else 0.0

        def local_count(g, s):
            n = s.rays
            if replay is not None:
                first = chiefs[g][s.name]
                n = max(0, min(first + n, replay.window.stop) - max(first, replay.window.first))
            return n * _copies(s, pol_scene[g], selective)

        curv = np.concatenate([np.full(local_count(g, s),
                                       launch_curvature(g, s), dtype=np.float64)
                               for (g, _), ss in zip(entries, launched) for s in ss])
        if phasing:
            n_phase = np.zeros(pos.shape[0])
        carried = np.concatenate([np.tile(np.array(s.frame[0], dtype=np.float64),
                                          (local_count(g, s), 1))
                                  for (g, _), ss in zip(entries, launched) for s in ss])

        wave_columns = (n_refl, n_split, carried, n_foci, curv, n_phase if phasing else None)
    has_axis = bool(axis)
    ent_role = np.array([role for _, role in entries], dtype=np.int64)
    initial = InitialRays(pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, field_columns, wave_columns)
    return Launch(waves, launches, entries, chiefs, orders, pol_scene, monitor_only, launch_state, E, budget,
                  polarized, counting, phasing, ghosting, has_axis, gmax, cmin, ent_geo, ent_role, recorded, NTAB,
                  split_extra, initial)
