"""Geometric transport by whole launch trees with one set of scene limits."""

from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Integral

from ..scene import GHOST_ORDER_MAX, Scene, SceneError
from .trace import TraceResult, _launch_batches, _Stream, _trace_batch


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
