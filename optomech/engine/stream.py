"""Geometric and coherent transport by whole launch trees with scene-wide limits."""

from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..scene import GHOST_ORDER_MAX, Scene, SceneError
from ..wave.attach import differential_maps
from ..wave.launch import DIFFERENTIAL, PATH_MODULUS, field_keys
from .trace import CLIP_CHUNK_BYTES, TraceResult, _launch_batches, _LaunchWindow, _Stream, _trace_batch, trace_many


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
        self.guard(0)
        super().__init__(scene, block)
        self.used += sum(a.nbytes for a in (*self.packed, *self.index, self.nt) if isinstance(a, np.ndarray))
        self.guard(0)
        self.launches = None
        self.retry = False
        self.rows: dict[str, list] = {}
        self.keys: dict[tuple, int] = {}
        self.totals: dict[int, np.ndarray] = {}
        self.previous: list = []
        self.chiefs: dict = {}
        self.escape: list = []
        self.lost: list = []

    def guard(self, scratch):
        if self.limit is not None and self.used + scratch > self.limit:
            raise SceneError("Coherent replay exceeds memory_mb. Reduce sampling or raise the memory budget.")

    def start(self, ray, copy):
        if self.window.first == 0:
            # The launch optical path is immutable, including during retraces.
            # A single source already owns the exact array in global ID order.
            launches = self.launches[0][0]
            opl = [launch.opl0 for launch in launches.values()]
            self.launch_state = (np.empty(self.total), opl[0] if len(opl) == 1 else np.concatenate(opl))
        self.crossing_bytes = 0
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
        self.guard(2048 * len(ent) + clip + self.crossing_bytes)

    def crossing(self, rows, bounce, chunk):
        # The raw packet, concatenated columns and detector views can coexist
        # before the offsets are reduced to a single transfer matrix.
        self.crossing_bytes += 3 * (sum(a.nbytes for a in chunk) + 16 * len(chunk[0]))
        self.guard(self.crossing_bytes)
        return self.group[rows], np.full(len(chunk[0]), bounce)

    def collect(self, hits_by, state, count, weight, body_rays, body_power, tirs, at_limit, escaped,
                chief_of, escape, lost):
        self.launch_state[0][self.window.first:self.window.stop] = state[0][0]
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
                owner = np.searchsorted(self.ends, h["ray"][live], side="right")
                path = h.get("optical_path", h["path"])[live]
                _, pick = np.unique(owner * PATH_MODULUS + path, return_index=True)
                keep = live[pick]
                h = {key: value[keep] for key, value in h.items()}
            # Include output, differential maps and global wave-attachment scratch.
            self.used += 4096 * len(h["ray"]) + 8192
            self.guard(0)
            if not self.retry:
                others = [entry.get(name) for entry in hits_by[1:]]
                state_xy = np.column_stack((h["x"], h["y"], h["dir"][:, :2]))
                h["_maps"], h["_valid"], h["_across"] = differential_maps(
                    h, others, DIFFERENTIAL, field_keys(h, h["ray"]), h.get("optical_path", h["path"]), state_xy)
            labels = np.array([self.keys.setdefault(k, len(self.keys)) for k in self.order])
            h["_group"] = labels[h["_group"]]
            self.rows.setdefault(name, []).append(h)
        self.guard(0)
        if self.window.stop < self.total:
            return False
        state[0] = self.launch_state
        chief_of[0] = self.chiefs
        rank = np.empty(len(self.keys), dtype=np.int64)
        rank[[self.keys[k] for k in sorted(self.keys)]] = np.arange(len(rank))
        for name, chunks in self.rows.items():
            bounce = np.concatenate([h.pop("_bounce") for h in chunks])
            group = np.concatenate([h.pop("_group") for h in chunks])
            # Scatter directly to final storage without an unsorted copy of
            # each full column (the 4 x 4 transfer matrices in particular).
            dest = np.empty(len(group), dtype=np.intp)
            dest[np.lexsort((rank[group], bounce))] = np.arange(len(group))
            out = hits_by[0][name] = {}
            for column, sample in chunks[0].items():
                out[column] = np.empty((len(group), *sample.shape[1:]), dtype=sample.dtype)
            start = 0
            for h in chunks:
                stop = start + len(h["ray"])
                for column, values in h.items():
                    out[column][dest[start:stop]] = values
                h.clear()
                start = stop
        for entry in hits_by[1:]:
            entry.clear()
        return True


def trace_coherent(scene: Scene, *, batch_size: int = 2048, memory_mb: int | None = None, block: bool = True,
                   max_bounces: int = 64, max_rays: int = 5_000_000, min_child_power: float | None = None,
                   fallback: bool = True) -> TraceResult:
    """Trace wave sources in launch ranges, combining the whole pupil before evaluating fields.

    memory_mb limits estimated numeric working storage, including retained
    crossings and global neighbour indices. It is not a process RSS limit.
    A budget disables unbounded fallback. Physical propagation needs paths,
    so its fallback keeps segments. Other results omit segment history.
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
        for first in range(0, replay.total, size):
            replay.window = _LaunchWindow(first, min(first + size, replay.total), {}, {})
            result = _trace_batch(batch[:1], bounces, limit, 100., blocking, True, False,
                                  min_child_power=threshold, selective=selective, launch_counts=launch_counts,
                                  stream=replay, replay=replay)
        if len(batch) > 1:  # paraxial coupling needs just five more probes per source
            counts = [0]
            result.extend(_trace_batch(batch[1:], bounces, limit, 100., blocking, False, False,
                                       min_child_power=threshold, selective=selective, launch_counts=counts))
            launch_counts[1] = counts[0]
        return result

    supported = (scene.physical_field is None and scene.sources and all(s.wave for s in scene.sources)
                 and all(s.monitor_selection is None for s in scene.traced_surfaces))
    if supported:
        if memory_mb is not None or sum(s.rays for s in scene.sources) > batch_size:
            try:
                return trace_many([scene], block=block, max_bounces=max_bounces, max_rays=max_rays,
                                  min_child_power=min_child_power, record_segments=False, _coherent=run)[0]
            except _ReplayLimit:
                if not fallback or memory_mb is not None:
                    raise
    elif not fallback or memory_mb is not None:
        raise SceneError("Coherent replay requires only wave sources, no physical field or monitor selection")
    return trace_many([scene], block=block, max_bounces=max_bounces, max_rays=max_rays,
                      min_child_power=min_child_power, record_segments=scene.physical_field is not None)[0]
