"""Launch-aligned queries over recorded optical encounters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from ..engine import kernels as K
from ..geometry import Frame
from ..scene import Scene, SceneError
from ..wave import PATH_MODULUS, PATH_MULTIPLIER
from .groups import grouped_hits

if TYPE_CHECKING:
    from ..engine.trace import TraceResult
    from ..scene.model import Surface
    from .groups import FieldStats

Face = str | int
Encounter = str | tuple[str, Face]


@dataclass(frozen=True)
class LaunchRows:
    launch_ids: np.ndarray  # legacy integer IDs in the trace
    launch_rows: np.ndarray  # row within the bundle or legacy source
    source: np.ndarray
    ray_ids: np.ndarray
    field_ids: np.ndarray
    pupil_ids: np.ndarray
    chief: np.ndarray
    launch_power: np.ndarray
    launch_wavelength_nm: np.ndarray


@dataclass(frozen=True)
class HitEvents:
    """Individual accepted encounters, with incident unit directions. Join using launch_ids."""

    launch_ids: np.ndarray
    world: np.ndarray
    local: np.ndarray
    power: np.ndarray
    medium: np.ndarray
    wavelength_nm: np.ndarray
    surface: np.ndarray
    occurrence: np.ndarray
    path: np.ndarray
    segment_ids: np.ndarray
    ghost_order: np.ndarray
    direction_world: np.ndarray
    direction_local: np.ndarray


@dataclass(frozen=True)
class LossEvents:
    """Recorded final event of each unsuccessful branch, including clipped and stopped rays."""

    launch_ids: np.ndarray
    segment_ids: np.ndarray
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray


@dataclass(frozen=True)
class HitResult(LaunchRows):
    """One aligned row per launch, plus an event table preserving all selected encounters.

    An aligned row is valid when exactly one selected event belongs to it. Rows with zero or multiple events
    have NaN coordinates, directions and power. Use `events` to inspect individual split or repeated crossings.
    """

    valid: np.ndarray
    world: np.ndarray
    local: np.ndarray
    power: np.ndarray
    medium: np.ndarray
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray
    events: HitEvents
    losses: LossEvents
    direction_world: np.ndarray
    direction_local: np.ndarray

    def grouped(self, weighting: str = "power", *, group_by: str = "field") -> tuple[FieldStats, ...]:
        return grouped_hits(self, weighting=weighting, group_by=group_by)


@dataclass(frozen=True)
class PathResult(LaunchRows):
    """Existence of an ordered path for each launch. Multiple matching branches count once in coverage."""

    valid: np.ndarray
    coverage: float
    meets_minimum: bool
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray
    segment_ids: np.ndarray
    events: HitEvents
    losses: LossEvents


def _launches(scene: Scene, result: TraceResult, source: str | None) -> LaunchRows:
    parts: list[LaunchRows] = []
    order: dict[str, int] = {}
    if (result.rays_launched != sum(s.rays for s in scene.sources)
            or result.chief_ray_ids.keys() != {s.name for s in scene.sources}):
        raise SceneError("trace result does not match the scene's launches")
    for src in scene.sources:
        name = src.bundle_name or src.name
        if source is not None and source not in (name, src.name):
            continue
        start = result.chief_ray_ids[src.name]
        ids = np.arange(start, start + src.rays)
        if src.bundle is None:
            rows = np.arange(src.rays)
            ray_id, pupil = ids.astype(object), rows.astype(object)
            fields, chief = np.full(src.rays, None, dtype=object), rows == 0
        else:
            assert src.bundle_rows is not None
            rows = src.bundle_rows
            bundle = src.bundle
            ray_id, pupil, fields, chief = (col[rows] for col in (bundle.ray_ids, bundle.pupil_ids,
                                                                 bundle.field_ids, bundle.chief))
        parts.append(LaunchRows(ids, rows, np.full(src.rays, name, dtype=object), ray_id, fields, pupil, chief,
                                result.launch_power[ids], np.full(src.rays, src.wavelength_nm)))
        order.setdefault(name, len(order))
    if not parts:
        raise SceneError(f"unknown source {source!r}")
    if len(parts) == 1:
        return parts[0]
    columns = [np.concatenate([getattr(part, key) for part in parts]) for key in LaunchRows.__dataclass_fields__]
    if len(order) != len(parts):  # undo any wavelength partition of the original bundle rows
        group = np.concatenate([np.full(len(p.launch_ids), order[p.source[0]]) for p in parts])
        permutation = np.lexsort((columns[1], group))
        columns = [col[permutation] for col in columns]
    return LaunchRows(*columns)


def _resolve(surfaces: list[Surface], target: Encounter) -> tuple[set[int], str | None]:
    if isinstance(target, str):
        indices = {i for i, surface in enumerate(surfaces) if surface.element == target and surface.kind != "edge"}
        if indices:
            return indices, target if len(indices) > 1 else None
        named = {i for i, surface in enumerate(surfaces) if surface.name == target}
        if named:
            return named, None
    elif isinstance(target, tuple) and len(target) == 2:
        name, face = target
        faces = [i for i, s in enumerate(surfaces) if s.element == name and s.kind != "edge"]
        if isinstance(face, Integral) and not isinstance(face, bool) and 0 <= face < len(faces):
            return {faces[int(face)]}, None
        if isinstance(face, str):
            named = {i for i, s in enumerate(surfaces) if s.element == name and s.name in (face, f"{name}.{face}")}
            if named:
                return named, None
    raise SceneError(f"unknown optical encounter {target!r}; use an element, a surface name or (element, face)")


@dataclass(frozen=True)
class _History:
    start: np.ndarray
    end: np.ndarray
    ray: np.ndarray
    surface: np.ndarray
    wavelength: np.ndarray
    bounce: np.ndarray
    body: np.ndarray
    status: np.ndarray
    medium: np.ndarray
    power: np.ndarray
    clipped: np.ndarray
    ids: np.ndarray
    parent: np.ndarray
    path: np.ndarray
    wrong: np.ndarray
    ghost: np.ndarray


def _history(result: TraceResult, include_ghosts: bool = False) -> _History:
    if result.segment_recording is not True:
        raise SceneError("this query needs trace(record_segments=True) to distinguish misses and losses")
    n = len(result.seg_ray)
    links = result.segment_links
    primary = (result.seg_start, result.seg_end, result.seg_ray, result.seg_surface, result.seg_wavelength_nm,
               result.seg_bounce, result.seg_blocker, result.seg_status, result.seg_index, result.seg_power,
               result.seg_clipped, links.get("id", np.arange(n)), links.get("parent", np.full(n, -1)),
               links.get("path", np.full(n, -1)), links.get("wrong_medium", np.zeros(n, dtype=bool)),
               np.zeros(n, dtype=np.int8))
    if not include_ghosts:
        return _History(*primary)
    if not links:
        raise SceneError("querying ghost histories requires trace(record_paths=True, ghost_order=N)")
    ghost = result.ghost_segments
    if not ghost:
        return _History(*primary)
    keys = ("start", "end", "ray", "surface", "wavelength_nm", "bounce", "blocker", "status", "index", "power",
            "clipped", "id", "parent", "path", "wrong_medium", "order")
    joined = [np.concatenate((p, ghost[k])) for p, k in zip(primary, keys, strict=True)]
    order = np.argsort(joined[11], kind="stable")
    return _History(*(c[order] for c in joined))


def _parents(history: _History) -> np.ndarray:
    parents = np.searchsorted(history.ids, history.parent)
    parents[history.parent < 0] = -1
    return parents


def _accepted(history: _History, surfaces: list[Surface]) -> np.ndarray:
    accepted = ((history.surface >= 0) & ~history.wrong &
                ~np.isin(history.status, [K.RING, K.EDGE_STOP, K.FROM_BEHIND, K.EVANESCENT]))
    for i, surface in enumerate(surfaces):
        for sense in (surface.monitor_direction, surface.monitor_selection):
            if sense is None or sense == "both":
                continue
            rows = np.flatnonzero(accepted & (history.surface == i))
            dz = (history.end[rows] - history.start[rows]) @ np.asarray(surface.frame[2])
            accepted[rows] &= dz > 0 if sense == "forward" else dz < 0
    return accepted


def _occurrences(history: _History, matches: np.ndarray, linked: bool, n_launch: int) -> np.ndarray:
    if linked:
        parents = _parents(history)
        counts = np.zeros(len(parents), dtype=np.int64)
        for a, b in _bounce_slices(history.bounce):
            prev = parents[a:b]
            present = prev >= 0
            counts[a:b][present] = counts[prev[present]]
            counts[a:b] += matches[a:b]
        return counts[matches] - 1
    # A history without links can count repeated encounters only for rays with no simultaneous descendants.
    rid, bounce = history.ray, history.bounce
    count = np.bincount(rid, minlength=n_launch)
    order = np.lexsort((bounce, rid))
    simultaneous = (rid[order][1:] == rid[order][:-1]) & (bounce[order][1:] == bounce[order][:-1])
    ambiguous = np.zeros(n_launch, dtype=bool)
    ambiguous[rid[order][1:][simultaneous]] = True
    occurrence = np.full(int(matches.sum()), -1)
    match_rays = rid[matches]
    ix = np.argsort(match_rays, kind="stable")
    _, first, sizes = np.unique(match_rays[ix], return_index=True, return_counts=True)
    occurrence[ix] = np.arange(len(ix)) - np.repeat(first, sizes)
    occurrence[ambiguous[match_rays] & (count[match_rays] > 1)] = -1
    return occurrence


def _events(history: _History, surfaces: list[Surface], rows: np.ndarray, occurrence: np.ndarray) -> HitEvents:
    world = history.end[rows]
    local = np.empty_like(world)
    delta = world - history.start[rows]
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    direction_world = np.divide(delta, length, out=np.full_like(delta, np.nan), where=length > 0.0)
    direction_local = np.empty_like(direction_world)
    names = np.empty(len(rows), dtype=object)
    surface_ids = history.surface[rows]
    for i in np.unique(surface_ids):
        s = surfaces[i]
        at = surface_ids == i
        frame = Frame.from_surface(s)
        local[at] = frame.point_to_local(world[at])
        direction_local[at] = frame.vector_to_local(direction_world[at])
        names[at] = s.name
    incoming = history.path[rows]
    path = np.where(incoming < 0, -1, (incoming * PATH_MULTIPLIER + surface_ids + 1) % PATH_MODULUS)
    return HitEvents(history.ray[rows], world, local, history.power[rows], history.medium[rows],
                     history.wavelength[rows], names, occurrence, path, history.ids[rows], history.ghost[rows],
                     direction_world, direction_local)


def _detector_events(result: TraceResult, surface: Surface, ids: np.ndarray, path: int | None) -> HitEvents:
    packet = result.detector_hits.get(surface.name, {})
    selected = np.isin(packet.get("ray", np.empty(0, dtype=np.int64)), ids)
    if path is not None and packet:
        selected &= packet["path"] == path
    local = np.column_stack((packet.get("x", np.empty(0))[selected], packet.get("y", np.empty(0))[selected],
                             np.zeros(int(selected.sum()))))
    frame = Frame.from_surface(surface)
    world = frame.point_to_world(local)
    direction_local = packet.get("dir", np.empty((0, 3)))[selected]
    direction_world = frame.vector_to_world(direction_local)
    ray = packet.get("ray", np.empty(0, dtype=np.int64))[selected]
    _, inverse, sizes = np.unique(ray, return_inverse=True, return_counts=True)
    occurrence = np.where(sizes[inverse.ravel()] == 1, 0, -1)
    n = len(ray)
    return HitEvents(ray, world, local, packet.get("power", np.empty(0))[selected], np.full(n, np.nan),
                     packet.get("wavelength_nm", np.empty(0))[selected], np.full(n, surface.name, dtype=object),
                     occurrence, packet.get("path", np.empty(0, dtype=np.int64))[selected], np.full(n, -1),
                     np.zeros(n, dtype=np.int8), direction_world, direction_local)


def _matches_path(history: _History, surfaces: list[Surface], accepted: np.ndarray,
                  targets: list[tuple[set[int], str | None]], strict: bool) -> tuple[np.ndarray, np.ndarray]:
    parent = _parents(history)
    matched = np.zeros(len(parent), dtype=bool)
    bad = np.zeros(len(parent), dtype=bool)
    stage = np.zeros(len(parent), dtype=np.int32)
    owners = np.array([surface.element for surface in surfaces], dtype=object)
    for a, b in _bounce_slices(history.bounce):
        prev = parent[a:b]
        present = prev >= 0
        stage[a:b][present] = stage[prev[present]]
        bad[a:b][present] = bad[prev[present]]
        bad[a:b] |= history.wrong[a:b] & (stage[a:b] < len(targets))
        rows = np.flatnonzero(accepted[a:b] & ~bad[a:b] & (stage[a:b] < len(targets))) + a
        current = stage[rows].copy()
        for i, (targets_here, _) in enumerate(targets):
            candidates = rows[current == i]
            where = history.surface[candidates]
            match = np.isin(where, list(targets_here))
            found = candidates[match]
            stage[found] += 1
            if i + 1 == len(targets):
                matched[found] = True
            if strict:
                former = targets[i - 1][1] if i else None
                allowed = (owners[where] == former) if former is not None else False
                bad[candidates] = ~(match | allowed)
    return matched, bad


def _bounce_slices(bounce: np.ndarray):
    if len(bounce):
        indices = np.r_[0, np.flatnonzero(np.diff(bounce)) + 1, len(bounce)]
        yield from zip(indices[:-1], indices[1:], strict=True)


def _empty_losses() -> LossEvents:
    return LossEvents(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                      np.empty(0, dtype=object), np.empty(0, dtype=object), np.empty(0, dtype=object))


_TERMINAL = {K.BLOCKED: "blocked", K.RING: "aperture_ring", K.EDGE_STOP: "lens_edge", K.FROM_BEHIND: "from_behind",
             K.ABSORBED: "absorbed", K.EVANESCENT: "evanescent"}


def _lost(result: TraceResult, history: _History, surfaces: list[Surface], launch: LaunchRows,
          measured: np.ndarray, expected_surfaces: set[int], bad: np.ndarray | None = None) -> LossEvents:
    if not len(history.ray):
        return _empty_losses()
    clip = history.clipped.copy()
    wrong = history.wrong.copy()
    if result.segment_links:
        parent = _parents(history)
        past = measured.copy()
        for a, b in _bounce_slices(history.bounce):
            present = parent[a:b] >= 0
            child = np.flatnonzero(present) + a
            prev = parent[child]
            past[child] |= past[prev]
            wrong[child] |= wrong[prev]
            clip[child] = np.where(clip[prev] >= 0, clip[prev], clip[child])
        leaf = np.ones(len(parent), dtype=bool)
        leaf[parent[parent >= 0]] = False
        loss = leaf & ~past
    else:
        # A full legacy history still identifies terminal events. Without parent links, only report launches
        # that never measured and attribute their first observed clip only if all rows have a single lineage.
        rid, bounce = history.ray, history.bounce
        order = np.lexsort((bounce, rid))
        split = rid[order][1:] == rid[order][:-1]
        simultaneous = split & (bounce[order][1:] == bounce[order][:-1])
        last = np.r_[~split, True]
        loss = np.isin(history.status, [*list(_TERMINAL), K.ESCAPED, K.DETECTED])
        loss[order[last]] = True
        loss &= ~np.isin(rid, rid[measured])
        early = np.flatnonzero(clip >= 0)
        first = np.full(result.rays_launched, len(rid), dtype=np.int64)
        np.minimum.at(first, rid[early], early)
        lineage = np.ones(result.rays_launched, dtype=bool)
        lineage[rid[order][1:][simultaneous]] = False
        first_clip = (first[rid] < len(rid)) & lineage[rid]
        clip[first_clip] = clip[first[rid[first_clip]]]
    rows = np.flatnonzero(loss & np.isin(history.ray, launch.launch_ids))
    status = history.status[rows]
    reason = np.full(len(rows), "incomplete_trace", dtype=object)
    reason[np.isin(status, [K.ESCAPED, K.DETECTED])] = "missed"
    if bad is not None:
        reason[bad[rows]] = "wrong_path"
    expected_clip = np.isin(clip[rows], list(expected_surfaces))
    reason[expected_clip & (reason != "incomplete_trace")] = "clipped"
    reason[wrong[rows]] = "wrong_medium"
    blocker = np.full(len(rows), None, dtype=object)
    surface_names = np.array([s.element for s in surfaces], dtype=object)
    body_names = np.array([b["element"] for b in result.blockers], dtype=object)
    for code, why in _TERMINAL.items():
        mask = status == code
        reason[mask] = why
        blocker[mask] = (body_names[history.body[rows[mask]]] if code == K.BLOCKED
                         else surface_names[history.surface[rows[mask]]])
    clipped = np.full(len(rows), None, dtype=object)
    at = clip[rows] >= 0
    clipped[at] = surface_names[clip[rows[at]]]
    return LossEvents(history.ray[rows], history.ids[rows], reason, blocker, clipped)


def _align(launch: LaunchRows, events: HitEvents, losses: LossEvents, n_launch: int, recorded: bool):
    n = len(launch.launch_ids)
    inverse = np.full(n_launch, -1, dtype=np.int64)
    inverse[launch.launch_ids] = np.arange(n)
    hit_rows = inverse[events.launch_ids]
    counts = np.bincount(hit_rows, minlength=n)
    reason = np.full(n, "incomplete_trace" if recorded else "unrecorded", dtype=object)
    blocker = np.full(n, None, dtype=object)
    clipped = np.full(n, None, dtype=object)
    loss_rows = inverse[losses.launch_ids]
    occupied = np.zeros(n, dtype=bool)
    for i, row in enumerate(loss_rows):
        if counts[row]:
            continue
        loss = (losses.reason[i], losses.first_blocker[i], losses.first_clipped[i])
        if not occupied[row]:
            reason[row], blocker[row], clipped[row] = loss
            occupied[row] = True
        elif loss != (reason[row], blocker[row], clipped[row]):
            reason[row], blocker[row], clipped[row] = "multiple_losses", None, None
    reason[counts == 1] = "hit"
    reason[counts > 1] = "multiple_hits"
    return counts, hit_rows, reason, blocker, clipped


def hits(scene: Scene, result: TraceResult, element: str, *, face: Face | None = None,
         occurrence: int | None = 0, source: str | None = None, path: int | Sequence[Encounter] | None = None,
         include_ghosts: bool = False) -> HitResult:
    """Query one element or face, aligned to the original rows of each launch source.

    `face` is a zero-based face index, full surface name, or suffix such as `s2`. Occurrence counts accepted hits
    of the selected element or face along each branch from zero. Use `None` to see every occurrence. `path` can be
    a detector path key or an exact sequence of named encounters ending at the requested element. Repeated crossings
    from compact captures or ambiguous histories carry occurrence -1. Enable `record_paths=True` to resolve them.
    Positions and incident unit directions use world coordinates and the selected surface's local frame.
    Both are available for detector and monitor hits with `record_segments=False`, where loss details and
    incoming medium are unrecorded. Ghost records are included only on explicit request.
    """
    if occurrence is not None and (not isinstance(occurrence, Integral) or isinstance(occurrence, bool)
                                   or occurrence < 0):
        raise SceneError("occurrence must be a nonnegative integer or None")
    launch = _launches(scene, result, source)
    surfaces = scene.traced_surfaces
    indices, _ = _resolve(surfaces, element if face is None else (element, face))
    history = result.segment_recording is True
    path_key = int(path) if isinstance(path, Integral) else None
    if path is not None and (isinstance(path, (str, bool)) or path_key is None and not isinstance(path, Sequence)):
        raise SceneError("path must be an integer key or a sequence of encounters")
    sequence = path if isinstance(path, Sequence) else None
    if sequence is not None and not result.segment_links:
        raise SceneError("named path queries require trace(record_paths=True)")
    if include_ghosts and not result.segment_links:
        raise SceneError("include_ghosts requires trace(record_paths=True, ghost_order=N)")
    if not history and len(indices) == 1 and surfaces[next(iter(indices))].kind in ("detector", "monitor"):
        events = _detector_events(result, surfaces[next(iter(indices))], launch.launch_ids, path_key)
        if occurrence not in (0, None):
            raise SceneError("positive occurrences require trace(record_paths=True)")
        losses = _empty_losses()
    else:
        segments = _history(result, include_ghosts)
        accepted = _accepted(segments, surfaces)
        matches = accepted & np.isin(segments.surface, list(indices))
        occurrences = _occurrences(segments, matches, bool(result.segment_links), result.rays_launched)
        rows = np.flatnonzero(matches)
        select = np.isin(segments.ray[rows], launch.launch_ids)
        expected_surfaces = indices
        bad = None
        if sequence is not None:
            targets = _targets(surfaces, sequence)
            if not indices & targets[-1][0]:
                raise SceneError("the named path must end at the requested element or face")
            expected_surfaces = set().union(*(faces for faces, _ in targets))
            path_match, bad = _matches_path(segments, surfaces, accepted, targets, True)
            select &= path_match[rows]
        if path_key is not None:
            if not result.segment_links:
                # The compact detector packet contains keys even in legacy full-history captures.
                if len(indices) == 1 and surfaces[next(iter(indices))].kind in ("detector", "monitor"):
                    return _compact_result(launch, result, surfaces[next(iter(indices))], path_key, occurrence)
                raise SceneError("non-detector path keys require trace(record_paths=True)")
            incoming = segments.path[rows]
            key = (incoming * PATH_MULTIPLIER + segments.surface[rows] + 1) % PATH_MODULUS
            select &= key == path_key
        if occurrence is not None:
            if occurrence and np.any((occurrences < 0) & select):
                raise SceneError("occurrence is ambiguous across descendants; trace with record_paths=True")
            select &= (occurrences == occurrence) | ((occurrences < 0) & (occurrence == 0))
        chosen = rows[select]
        events = _events(segments, surfaces, chosen, occurrences[select])
        measured = np.zeros(len(segments.ray), dtype=bool)
        measured[chosen] = True
        losses = _lost(result, segments, surfaces, launch, measured, expected_surfaces, bad)
    return _hit_result(launch, result, events, losses, history)


def _compact_result(launch: LaunchRows, result: TraceResult, surface: Surface, path_key: int,
                    occurrence: int | None) -> HitResult:
    if occurrence not in (0, None):
        raise SceneError("positive occurrences with a path key require trace(record_paths=True)")
    return _hit_result(launch, result, _detector_events(result, surface, launch.launch_ids, path_key),
                       _empty_losses(), False)


def _hit_result(launch: LaunchRows, result: TraceResult, events: HitEvents, losses: LossEvents,
                recorded: bool) -> HitResult:
    counts, hit_rows, reason, blocker, clipped = _align(launch, events, losses, result.rays_launched, recorded)
    valid = counts == 1
    use = valid[hit_rows]
    rows = hit_rows[use]
    world, local = np.full((len(valid), 3), np.nan), np.full((len(valid), 3), np.nan)
    direction_world, direction_local = np.full_like(world, np.nan), np.full_like(local, np.nan)
    direction_world[rows], direction_local[rows] = events.direction_world[use], events.direction_local[use]
    power, medium = np.full(len(valid), np.nan), np.full(len(valid), np.nan)
    world[rows], local[rows], power[rows], medium[rows] = (v[use] for v in (events.world, events.local, events.power,
                                                                          events.medium))
    return HitResult(launch.launch_ids, launch.launch_rows, launch.source, launch.ray_ids, launch.field_ids,
                     launch.pupil_ids, launch.chief, launch.launch_power, launch.launch_wavelength_nm, valid, world,
                     local, power, medium, reason, blocker, clipped, events, losses, direction_world, direction_local)


def _targets(surfaces: list[Surface], through: Sequence[Encounter]) -> list[tuple[set[int], str | None]]:
    if not len(through) or isinstance(through, str):
        raise SceneError("through must be a nonempty sequence of named optical encounters")
    return [_resolve(surfaces, target) for target in through]


def check_path(scene: Scene, result: TraceResult, through: Sequence[Encounter], *, source: str | None = None,
               minimum_coverage: float = 1.0, strict: bool = True, include_ghosts: bool = False) -> PathResult:
    """Check that a single branch of each launch encountered `through` in order.

    An accepted branch starts with the named sequence by default. With `strict=False`, it may encounter other
    surfaces in between. For an element with multiple faces, a name without a face accepts a run of its faces.
    Set `minimum_coverage` in [0, 1] for the required fraction of distinct launches satisfying the path.
    `trace(record_paths=True)` is required. Both matching hit events and unsuccessful branches are retained.
    """
    if not 0 <= minimum_coverage <= 1:
        raise SceneError("minimum_coverage must be between zero and one")
    if not result.segment_links:
        raise SceneError("ordered path checking requires trace(record_paths=True)")
    launch = _launches(scene, result, source)
    surfaces = scene.traced_surfaces
    segments = _history(result, include_ghosts)
    accepted = _accepted(segments, surfaces)
    targets = _targets(surfaces, through)
    matched, bad = _matches_path(segments, surfaces, accepted, targets, strict)
    rows = np.flatnonzero(matched & np.isin(segments.ray, launch.launch_ids))
    last = accepted & np.isin(segments.surface, list(targets[-1][0]))
    occurrences = _occurrences(segments, last, True, result.rays_launched)
    events = _events(segments, surfaces, rows, occurrences[np.searchsorted(np.flatnonzero(last), rows)])
    expected_surfaces: set[int] = set().union(*(faces for faces, _ in targets))
    losses = _lost(result, segments, surfaces, launch, matched, expected_surfaces, bad)
    counts, hit_rows, reason, blocker, clipped = _align(launch, events, losses, result.rays_launched, True)
    valid = counts > 0
    coverage = float(valid.mean())
    segment_ids = np.full(len(valid), -1, dtype=np.int64)
    unique = counts[hit_rows] == 1
    segment_ids[hit_rows[unique]] = events.segment_ids[unique]
    return PathResult(launch.launch_ids, launch.launch_rows, launch.source, launch.ray_ids, launch.field_ids,
                      launch.pupil_ids, launch.chief, launch.launch_power, launch.launch_wavelength_nm, valid, coverage,
                      coverage >= minimum_coverage, reason, blocker, clipped, segment_ids, events, losses)
