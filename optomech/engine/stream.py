"""Geometric and coherent transport by whole launch trees with scene-wide limits."""

from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..scene import GHOST_ORDER_MAX, Scene, SceneError
from ..wave.attach import differential_maps
from ..wave.launch import DIFFERENTIAL, PATH_MODULUS, field_keys
from . import kernels as K
from .trace import (
    CLIP_CHUNK_BYTES,
    TraceResult,
    _launch_batches,
    _launch_windows,
    _monitor_rows,
    _Stream,
    _trace_batch,
    trace_many,
)


@dataclass(frozen=True)
class TraceBatch:
    """Global launch IDs in [first, stop) and their trace, including split children.

    Hit, chief and segment IDs are scene-wide. Subtract first to index this
    batch's launch_power and launch_opl. Paths are in bounce order within a
    batch. Consume and release each result to bound memory.
    """

    first: int
    stop: int
    result: TraceResult


def trace_batches(scene: Scene, *, batch_size: int = 16384, max_bounces: int = 64,
                  max_rays: int = 5_000_000, block: bool = True, record_segments: bool = False,
                  ghost_order: int = 0, min_child_power: float | None = None,
                  ghost_budget: int | None = None) -> Iterator[TraceBatch]:
    """Yield geometric traces of consecutive launch ranges.

    Each source uses its full pupil and power normalization. A batch keeps
    all descendants and polarization copies together. A whole-scene limit
    violation raises SceneError rather than silently dropping ghost branches.
    Only use aggregate results after exhausting the iterator successfully.
    Use trace() for coherent fields and global bounce-ordered histories.
    """
    for name, value, minimum in (("batch_size", batch_size, 1), ("max_bounces", max_bounces, 0),
                                 ("max_rays", max_rays, 1), ("ghost_order", ghost_order, 0),
                                 ("ghost_budget", 0 if ghost_budget is None else ghost_budget, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise SceneError(f"{name} must be an integer of at least {minimum}")
    if ghost_order > GHOST_ORDER_MAX:
        raise SceneError(f"ghost_order must be 0 to {GHOST_ORDER_MAX}")
    if not isinstance(record_segments, bool):
        raise SceneError("record_segments must be True or False")
    if scene.physical_field is not None or any(s.wave for s in scene.sources):
        raise SceneError("trace_batches requires geometric sources and no physical field")
    stream = _Stream(scene, block)
    for launch in _launch_batches(scene, int(batch_size)):
        ids = launch[4]
        try:
            result, = _trace_batch([scene], max_bounces, max_rays, 100., block, False,
                                   record_segments, ghost_order, min_child_power, ghost_budget,
                                   launch_counts=[0], stream=stream, launch=launch)
        except SceneError:
            raise
        except ValueError as error:
            raise SceneError(str(error)) from error
        result.rays_launched = len(ids)
        yield TraceBatch(int(ids[0]), int(ids[-1]) + 1, result)
        del result, ids, launch


class _ReplayLimit(SceneError):
    """A whole-scene truncation decision cannot be made per launch tree."""


class _Replay(_Stream):
    """Keep the differential maps, not the four extra hit records per crossing.

    The second pass in wave.attach sees the entire sampled pupil. Rows from
    different batches can be nearest neighbours, even across optical seams.
    """

    def __init__(self, scene: Scene, block: bool, memory_mb: int | None):
        self.ends = np.cumsum([s.rays for s in scene.sources])
        self.total = int(self.ends[-1])
        self.limit = None if memory_mb is None else int(memory_mb) * 2**20
        # Global launch coordinates, weights, nearest-neighbour index and
        # normalization. Reserve transient index construction as well.
        self.used = self.total * 384
        self.surfaces = len(scene.traced_surfaces)
        self.selection = {s.name: s.monitor_selection for s in scene.traced_surfaces if s.monitor_selection}
        self.guard(0)
        super().__init__(scene, block)
        self.used += sum(a.nbytes for a in (*self.packed, *self.index, self.nt) if isinstance(a, np.ndarray))
        self.guard(0)
        self.launches = None
        self.retry = False
        self.rows: dict[str, list] = {}
        self.pending: dict[str, list] = {}
        self.keys: dict[tuple, int] = {}
        self.totals: dict[int, np.ndarray] = {}
        self.previous: list = []
        self.chiefs: dict = {}
        self.escape: list = []
        self.lost: list = []
        self.physical = scene.physical_field
        if self.physical:
            source = next(i for i, s in enumerate(scene.sources) if s.name == self.physical["source"])
            self.first = self.ends[source] - scene.sources[source].rays
            self.stop = self.ends[source]
            self.target = next(i for i, s in enumerate(scene.traced_surfaces) if s.element == self.physical["detector"])
            self.axis = scene.detector_direction(self.physical["detector"], "forward")[0].axis
            self.routes: set[int] = set()
            self.history: list = []
            self.arrivals = self.offset = 0

    def guard(self, scratch):
        if self.limit is not None and self.used + scratch > self.limit:
            raise SceneError("Coherent replay exceeds memory_mb. Reduce sampling or raise the memory budget.")

    def start(self, ray, copy):
        if self.window.first == 0:
            # Share the immutable path of a single wave source. Mixed
            # pupils include geometric launches with zero optical path.
            launches = self.launches[0][0]
            opl = next(iter(launches.values())).opl0 if len(self.ends) == 1 else np.empty(self.total)
            self.launch_state = (np.empty(self.total), opl)
        self.crossing_bytes = 0
        self.history_bytes = 0
        # Primary order is source, polarization copy, then global launch ID.
        self.order = [(0, i) for i in range(len(self.ends) * 2)]
        self.group = np.searchsorted(self.ends, ray, side="right") * 2 + copy

    def regroup(self, bounce, keep, parent, surface):
        # Each native regroup appends children by surface, parent and order
        # slot. Within a single parent group, launch ranges never interleave.
        kept = self.group[keep]
        if not parent.size:
            self.group = kept
            return
        groups = self.group[parent]
        surfaces = surface[parent]
        starts = np.r_[0, np.flatnonzero((groups[1:] != groups[:-1]) | (surfaces[1:] != surfaces[:-1])) + 1]
        child = np.repeat(np.arange(len(starts)) + len(self.order), np.diff(np.r_[starts, len(parent)]))
        self.order.extend((bounce + 1, int(surfaces[i]), self.order[groups[i]]) for i in starts)
        self.group = np.concatenate((kept, child))

    def check(self, bounce, ent, max_rays):
        total = self.totals.setdefault(bounce, np.zeros(5, dtype=np.int64))
        total += np.bincount(ent, minlength=5)
        if np.any(total > max_rays):
            raise _ReplayLimit(f"Coherent launch batches exceed max_rays={max_rays} after splitting")
        clip = min(CLIP_CHUNK_BYTES, len(ent) * self.surfaces)
        if self.physical:
            self.history_bytes += 512 * np.count_nonzero(ent == 0)
        self.guard(2048 * len(ent) + clip + self.crossing_bytes + self.history_bytes)

    def witnesses(self, columns, limited):
        """Keep the first lit launch tree for each incoming path, plus hardware stops.

        Complete trees preserve split siblings and parent links. IDs in each
        launch window start at zero, so shift both IDs and non-root parents.
        """
        if columns is None:
            return
        if limited:
            raise _ReplayLimit("Physical route discovery requires a larger max_bounces")
        start, end, ray, surface, _, _, _, status, _, _, power = columns[:11]
        ids, parent, path, _ = columns[-4:]
        selected = (ray >= self.first) & (ray < self.stop) & (power > 0)
        at = np.flatnonzero(selected & (surface == self.target) &
                            ((status == K.DETECTED) | (status == K.MONITORED)))
        at = at[(end[at] - start[at]) @ self.axis > 0]
        self.arrivals += len(at)
        keys, first = np.unique(path[at], return_index=True)
        trees = [ray[at[i]] for key, i in zip(keys, first) if key not in self.routes]
        self.routes.update(keys)
        keep = selected & (surface == -2)
        if trees:
            keep |= np.isin(ray, trees)
        if keep.any():
            part = [col[keep] for col in columns]
            part[-4] += self.offset
            part[-3][part[-3] >= 0] += self.offset
            self.offset += int(ids[-1]) + 1
            self.history.append(part)
            self.used += 2 * sum(col.nbytes for col in part) + 4096
            self.guard(self.history_bytes + self.crossing_bytes)

    def route_columns(self):
        if self.history:
            return [np.concatenate(parts) for parts in zip(*self.history, strict=True)]
        return None

    def crossing(self, rows, bounce, chunk):
        # The raw packet, concatenated columns and detector views can coexist
        # before the offsets are reduced to a single transfer matrix.
        self.crossing_bytes += 3 * (sum(a.nbytes for a in chunk) + 16 * len(chunk[0]))
        self.guard(self.crossing_bytes + self.history_bytes)
        return self.group[rows], np.full(len(chunk[0]), bounce)

    @staticmethod
    def attach_maps(hits, others, direction):
        # Match only the selected monitor crossings, even across a seam.
        # Preserve every primary crossing for the global path census until
        # the automatic polarization decision has been made.
        main = hits
        if direction:
            keep = _monitor_rows(hits, direction)
            main = {k: v[keep] for k, v in hits.items()}
            for i, other in enumerate(others):
                if other:
                    selected = _monitor_rows(other, direction)
                    others[i] = {k: v[selected] for k, v in other.items()} if selected.any() else None
        state = np.column_stack((main["x"], main["y"], main["dir"][:, :2]))
        maps = differential_maps(main, others, DIFFERENTIAL, field_keys(main, main["ray"]),
                                 main.get("optical_path", main["path"]), state)
        for key, values in zip(("_maps", "_valid", "_across"), maps):
            if direction and not keep.all():
                hits[key] = np.zeros((len(keep), *values.shape[1:]), dtype=values.dtype)
                hits[key][keep] = values
            else:
                hits[key] = values

    def collect(self, hits_by, state, count, weight, body_rays, body_power, tirs, at_limit, escaped,
                chief_of, escape, lost):
        self.launch_state[0][self.window.first:self.window.stop] = state[0][0]
        if len(self.ends) > 1:
            self.launch_state[1][self.window.first:self.window.stop] = state[0][1]
        arrays = [*count.values(), *weight.values(), body_rays, body_power, tirs, at_limit, escaped]
        for current, old in zip(arrays, self.previous):
            current += old
        self.previous = arrays
        for body, names in chief_of[0].items():
            self.chiefs.setdefault(body, []).extend(names)
        for chunks, saved in ((escape, self.escape), (lost, self.lost)):
            self.used += sum(2 * a.nbytes for chunk in chunks for a in chunk)
            saved.extend(chunks)
            chunks[:] = saved if self.window.stop == self.total else []
        for name, h in hits_by[0].items():
            if self.retry:
                # This scalar result is discarded after the Jones retrace.
                # Keep one illuminated witness per source and optical path
                # per batch so paths_meet still sees cross-batch interference.
                live = np.flatnonzero(h["power"] > 0)
                if not live.size:
                    continue
                owner = np.searchsorted(self.ends, h["ray"][live], side="right")
                path = h.get("optical_path", h["path"])[live]
                _, pick = np.unique(owner * PATH_MODULUS + path, return_index=True)
                keep = live[pick]
                h = {key: value[keep] for key, value in h.items()}
            # Include output, differential maps and global wave-attachment scratch.
            self.used += 4096 * len(h["ray"]) + 8192
            self.guard(0)
            if not self.retry:
                self.attach_maps(h, [entry.get(name) for entry in hits_by[1:]], self.selection.get(name))
            labels = np.array([self.keys.setdefault(k, len(self.keys)) for k in self.order])
            h["_group"] = labels[h["_group"]]
            chunks = self.rows.setdefault(name, [])
            if len(h["ray"]) < 128:
                # Bound the number of tiny ndarray headers even when the
                # caller streams one launch at a time. Never reorder batches.
                page = self.pending.setdefault(name, [])
                page.append(h)
                if len(page) < 64:
                    continue
                h = {key: np.concatenate([part[key] for part in page]) for key in h}
                page.clear()
                self.used -= 63 * 8192
            elif name in self.pending:
                chunks.extend(self.pending.pop(name))
            chunks.append(h)
        self.guard(0)
        if self.window.stop < self.total:
            return False
        state[0] = self.launch_state
        chief_of[0] = self.chiefs
        rank = np.empty(len(self.keys), dtype=np.int64)
        rank[[self.keys[k] for k in sorted(self.keys)]] = np.arange(len(rank))
        for name, chunks in self.rows.items():
            chunks.extend(self.pending.pop(name, ()))
            bounce = np.concatenate([h.pop("_bounce") for h in chunks])
            group = np.concatenate([h.pop("_group") for h in chunks])
            # A single unbranched path already has batch order. Otherwise
            # restore stable bounce/branch order using one compact index.
            n = len(group)
            dest = None
            if not (np.all(group == group[0]) and np.all(bounce == bounce[0])):
                dest = np.empty(n, dtype=np.int32 if n <= 2**31-1 else np.intp)
                dest[np.lexsort((rank[group], bounce))] = np.arange(n, dtype=dest.dtype)
            del group, bounce
            out = hits_by[0][name] = {}
            # Release each column as soon as it is assembled. This avoids
            # holding two copies of every detector while scattering maps.
            for column in tuple(chunks[0]):
                if dest is None:
                    out[column] = np.concatenate([h.pop(column) for h in chunks])
                else:
                    sample = chunks[0][column]
                    out[column] = np.empty((n, *sample.shape[1:]), dtype=sample.dtype)
                    start = 0
                    for h in chunks:
                        values = h.pop(column)
                        stop = start + len(values)
                        out[column][dest[start:stop]] = values
                        start = stop
            chunks.clear()
        for entry in hits_by[1:]:
            entry.clear()
        return True


def trace_coherent(scene: Scene, *, batch_size: int = 2048, memory_mb: int | None = None, block: bool = True,
                   max_bounces: int = 64, max_rays: int = 5_000_000, min_child_power: float | None = None,
                   fallback: bool = True) -> TraceResult:
    """Trace wave sources in launch ranges, combining the whole pupil before evaluating fields.

    memory_mb limits estimated numeric working storage, including retained
    crossings and global neighbour indices. It is not a process RSS limit.
    A budget disables unbounded fallback. A physical field keeps representative
    launch trees for its requested route. Other results omit segment history.
    """
    for name, value, minimum in (("batch_size", batch_size, 1), ("max_bounces", max_bounces, 0),
                                 ("max_rays", max_rays, 1), ("memory_mb", memory_mb if memory_mb is not None else 1, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise SceneError(f"{name} must be an integer of at least {minimum}")

    def run(batch, bounces, limit, blocking, threshold, selective, launch_counts):
        replay = _Replay(batch[0], blocking, memory_mb)
        size = min(int(batch_size), replay.total)
        if replay.limit is not None:
            size = min(size, max(1, (replay.limit - replay.used) // (2048 * 10)))
            replay.guard(2048 * 5 * size)
        for window in _launch_windows(batch[0], size):
            replay.window = window
            routes = replay.physical is not None
            result = _trace_batch(batch[:1], bounces, limit, 100., blocking, True, routes, record_paths=routes,
                                  min_child_power=threshold, selective=selective, launch_counts=launch_counts,
                                  stream=replay, replay=replay)
        if len(batch) > 1:  # paraxial coupling needs just five more probes per source
            counts = [0]
            result.extend(_trace_batch(batch[1:], bounces, limit, 100., blocking, False, False,
                                       min_child_power=threshold, selective=selective, launch_counts=counts))
            launch_counts[1] = counts[0]
        return result

    supported = any(s.wave for s in scene.sources)
    if supported:
        if memory_mb is not None or sum(s.rays for s in scene.sources) > batch_size:
            try:
                return trace_many([scene], block=block, max_bounces=max_bounces, max_rays=max_rays,
                                  min_child_power=min_child_power, record_segments=False, _coherent=run)[0]
            except _ReplayLimit:
                if not fallback or memory_mb is not None:
                    raise
    elif not fallback or memory_mb is not None:
        raise SceneError("Coherent replay requires a wave source")
    return trace_many([scene], block=block, max_bounces=max_bounces, max_rays=max_rays,
                      min_child_power=min_child_power, record_segments=scene.physical_field is not None)[0]
