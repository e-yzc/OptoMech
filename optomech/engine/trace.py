"""Non-sequential ray tracer.

Every ray is tested against every surface at each bounce and takes the nearest hit,
so elements can sit at any pose and be met in any order. The bounces run in compiled
C++ kernels on the CPU, in float64. The surrounding arrays are NumPy arrays.
That is the only engine: the GPU engines are frozen (kept in frozen/, not part of the package), and a trace asked
for on another device or in float32 runs here all the same and says so in its notes.

Vectors are stored as rows: local = (world - origin) @ R, world = local @ R.T, where
the columns of R are the surface's local axes in world coordinates.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np

from .. import mechanics
from .. import wave as wavemod
from .._native import native, workers
from ..scene import Scene, SceneError
from . import kernels as K
from .batch import CoincidentMonitor as CoincidentMonitor
from .batch import TraceOptions, pack_batch
from .bounces import bounces
from .collect import TraceResult, collect
from .collect import _monitor_rows as _monitor_rows
from .collect import paths_meet as paths_meet
from .path_state import VIA_BITS as VIA_BITS
from .path_state import _carry as _carry
from .path_state import detector_jones as detector_jones
from .path_state import unpack_via as unpack_via
from .ray_launch import (
    _copies,
    _launch_batches,
    _launch_count,
    _launch_medium,
    _polarize_launch,
    launch_batch,
    min_child_power_of,
)
from .ray_launch import _launch as _launch
from .ray_launch import _launch_windows as _launch_windows
from .recording import begin_recording, native_transport

if TYPE_CHECKING:
    from .trace_power import PlaneProbe


def trace(
    scene: Scene,
    device: str = "auto",
    dtype: str | None = None,
    max_bounces: int = 64,
    max_rays: int = 5_000_000,
    escape_length: float = 100.0,
    block: bool = True,
    wave: bool | None = None,
    engine: str = "auto",
    record_segments: bool | str = True,
    ghost_order: int = 0,
    min_child_power: float | None = None,
    ghost_budget: int | None = None,
    *,
    record_power: bool | Literal["summary"] = False,
    power_planes: tuple[PlaneProbe, ...] = (),
    record_paths: bool = False,
) -> TraceResult:
    """Trace every source through the scene. With `block`, mounts, posts, bases, camera bodies,
    laser boxes and the breadboard stop the rays that meet them (see mechanics.blockers).
    Surface indices in the result refer to scene.traced_surfaces: the optical surfaces, then the lens edges.

    With `wave` (the default when a source is gaussian or has diffraction), the hits of those sources at each
    detector also carry a Gaussian beamlet each (see `wave/beamlets.py`), from four more traces of neighbouring rays.

    `device`, `dtype`, `engine`: there is one engine, the compiled kernels on the CPU in float64 ("auto" or "cpu",
    float64). Any other device, or float32, traces there all the same and the first of the result's notes says so
    (the GPU engines are frozen); `engine` other than "auto" is an error.

    `record_segments=False` keeps no ray segments (the seg_* arrays come back empty): what a search needs
    (detector hits, counts, powers and blocker statistics) is the same, and the bookkeeping of every straight piece
    of every ray is skipped. `record_segments="chief"` keeps only the chief rays' segments (with any light split from
    them): the chief rays' paths, not what the drawings of every ray need. `record_segments="report"` keeps what
    analysis.summarize reads, of the light itself: the chief rays' segments, those that end on a body (where it stops
    rays) and those that end on a graded filter (the beam there); its report is the same as with every segment.

    `ghost_order`: how many Fresnel reflections at refracting surfaces a ray may take and still be traced (ghost rays,
    kept apart in ghost_hits and ghost_segments; `ghost_orders(scene)` is what a scene asks for). At 0 the reflected
    light is lost. Nothing else in the result depends on it: the light itself, its counts, powers, hits and
    segments, is the same at every order.

    `min_child_power`: a split's reflected light, a ghost reflection or a phase surface's further order goes on as a new
    ray only where it carries more than this share of the power of the ray it comes from (that ray's power as it met
    the surface); None takes the scene's `children: {min_power}`, else 0: only children of no power at all (a
    dichroic that reflects nothing at the ray's wavelength) are not made, and every other result is as without it.
    The light not traced is lost, as ghost rays past `ghost_order` are; it is counted nowhere.

    `ghost_budget`: the most ghost ray-bounces (a ghost ray traced from one surface to the next) a trace takes; None
    is GHOST_BUDGET. Past it no more ghost rays are traced, the ghost rays beyond it are dropped and the notes say so,
    with the number and the remedy; the light itself is the same with or without it.

    `max_rays`: the most rays active at once, with each scene and its wave neighbour traces counted separately. An
    oversized launch (including polarization copies) raises SceneError before the rays are allocated.
    After splitting, ghost rays give way first: where the light and its ghosts
    together pass it, the ghost rays past it are dropped, no more are made and the notes say so; only where the light
    alone passes it does the trace stop (its notes say so).

    `record_power` records individual terminal, lost and pruned flux events without requiring ray segments.
    `record_power="summary"` bins the same flux by source, order and destination within the trace.
    `power_planes` accumulates finite probe crossings, without consuming flux at the probe or storing paths.
    `record_paths=True` requires full segments and stores each segment's exact parent for named path queries.

    In a scene that names no polarization, wave sources reaching a detector along two or more paths are retraced
    as two incoherent polarization copies each (trace_many). Other sources remain scalar."""
    return trace_many([scene], device, dtype, max_bounces, max_rays, escape_length, block, wave, engine,
                      record_segments, ghost_order, min_child_power, ghost_budget, record_power=record_power,
                      power_planes=power_planes, record_paths=record_paths)[0]


# Bounding-sphere culling in the kernels; off only to measure what it saves.
CULL = True
# The spatial index of a scene of many objects (packing.pack_index); off only to measure it or hold it to the plain
# search (tests/engine/test_compiled.py): the results are the same bit for bit.
INDEX = True
# A wave source's neighbour traces make a child where their ray made one (by ray id and path key); off only to show
# what that fixes (tests/engine/test_segments.py).
AGREE_CHILDREN = True
# A scene that names no polarization is traced again as unpolarized light where a wave source's paths meet at a
# detector (trace_many); off only to show the scalar field's s-light fringe that this replaces (tests).
UNPOLARIZED_INTERFERENCE = True
# Ghost rays: how many reflections a command traces where the scene does not say (its `fresnel: {ghost_order}`).
GHOST_ORDER_DEFAULT = 0
# The most ghost ray-bounces a trace of one scene takes (trace's ghost_budget): two 3-order gratings among lenses
# multiply each ghost by 9 a crossing (millions of segments, gigabytes, from a few hundred rays).
GHOST_BUDGET = 1_000_000
# The most memory (bytes) a bounce's rays x surfaces clipping matrix takes at once (_trace_batch's nearest): rays go
# through the kernel this many surface-bytes at a time. Results do not depend on it.
CLIP_CHUNK_BYTES = 1 << 24


def ghost_orders(scene: Scene, default: int = GHOST_ORDER_DEFAULT) -> int:
    """The ghost order a command traces a scene with: its `fresnel: {ghost_order}`, else `default`."""
    return default if scene.ghost_order is None else scene.ghost_order


def rays_traced(scene: Scene, wave: bool | None = None, *, reserve_retrace: bool = False) -> int:
    """Rays a trace of this scene launches: each wave source's rays five times when its field is traced (the trace
    and its four neighbour traces), every other source's once; twice that for an unpolarized source of a polarized
    scene (its two copies, _polarize_launch). `wave` as trace() takes it. Plus, where the scene's fibre coupling is
    paraxial, the chief traces of its Gaussian sources (wave.paraxial.rays: five rays a source).
    By default this estimates the initial pass. With reserve_retrace, include the largest possible automatic
    retrace for budgeting. After a trace use TraceResult.rays_traced for the actual number."""
    on = any(s.wave for s in scene.sources) if wave is None else wave
    polarized = scene.polarized
    first = _launch_count(scene, polarized, neighbours=on) + wavemod.paraxial.rays(scene)
    if reserve_retrace and UNPOLARIZED_INTERFERENCE and not polarized and any(s.wave for s in scene.sources):
        # Every wave source (and Gaussian chief) could need two copies. The whole scene runs
        # again, so even unrelated geometric sources launch a second time, but they stay scalar.
        return 3 * first - sum(s.rays for s in scene.sources if not s.wave)
    return first


def chief_launch_count(scene: Scene) -> int:
    """Prealignment launches one ray per source, including explicit polarization copies."""
    return sum(_copies(s, scene.polarized, False) for s in scene.sources)


def as_unpolarized(scene: Scene, meets: dict[str, list[str]]) -> Scene:
    """Mark the wave sources whose polarization the automatic retrace must track."""
    from dataclasses import replace

    return replace(scene, sources=[replace(s, polarization_given=True) if s.name in meets else s for s in scene.sources])


class _Stream:
    """Shared immutable scene tables and cumulative limits for one launch stream."""

    def __init__(self, scene: Scene, block: bool):
        self.bodies = mechanics.blockers(scene) if block else []
        self.packed = K.pack_geometry(scene.traced_surfaces, self.bodies)
        sf, _, _, _, bf, _ = self.packed
        self.index = K.pack_index(sf, bf, min_objects=None if INDEX else len(sf) + len(bf) + 1)
        self.wavelengths = np.unique([s.wavelength_nm for s in scene.sources])
        self.nt = K.index_table(scene.traced_surfaces, self.wavelengths)
        self.budget = native.BatchBudget()


def stream_image(scene: Scene, image: tuple, batch_size: int, blocking: bool) -> float | None:
    """Accumulate geometric crossings in place. Return None when the full driver is required."""
    # Wave launches need the optical-axis probe and automatic polarization retraces.
    if any(s.wave for s in scene.sources):
        return None
    stream = _Stream(scene, blocking)
    sf, si, sa, sp, bf, ss = stream.packed
    if (si[:, K.I_SP] > 1).any():  # angular coating tables require the full driver
        return None
    threads = workers()
    polarized = scene.polarized
    immersed = any(s.medium is not None for s in scene.sources)
    cutoff = min_child_power_of(scene)
    limit = max(5_000_000, _launch_count(scene, polarized))
    empty = np.empty(0, dtype=np.int64)

    def partials():
        for batch in _launch_batches(scene, batch_size):
            pos, direc, wl, power, ids, opl, chiefs = batch
            if polarized:
                pos, direc, wl, power, ids, opl, field_, copies = _polarize_launch(
                    scene.sources, list(batch[:6]), offset=int(ids[0]))
                electric = field_.view(np.float64)
                path = copies.astype(np.int64) * wavemod.COPY_SEED
            else:
                electric, copies = np.empty((0, 6)), np.empty(0, dtype=np.int8)
                path = np.zeros(len(ids), dtype=np.int64)
            medium = _launch_medium(scene.sources, chiefs, ids) if immersed else np.ones_like(power)
            wi = np.searchsorted(stream.wavelengths, wl).astype(np.int64, copy=False)
            try:
                packet = native.transport(pos, direc, power, medium, opl, wl, wi, empty,
                                          sf, si, sa, sp, bf, stream.nt, ss, *stream.index,
                                          64, limit, cutoff, 100., 0, threads, CULL, 0, 0,
                                          ids, path, electric, copies, image, batch_size, stream.budget)
            except ValueError as error:
                if "monitor coincides" in str(error):
                    raise CoincidentMonitor(str(error)) from error
                raise SceneError(str(error)) from error
            yield packet["image"]

    return math.fsum(partials())


FROZEN = ("the GPU engines (Metal, CUDA) are frozen: their code is kept in the source repository under "
          "optomech/engine/frozen and is not part of an installed package")


def _fallback_note(device: str, dtype: str | None, engine: str) -> str | None:
    """There is one engine: the compiled kernels on the CPU, in float64. A note where another device or float type
    was asked for (the trace runs on the CPU in float64 all the same), None otherwise; an error for an engine that is
    not there."""
    if engine in ("metal", "cuda", "torch"):
        raise SceneError(f"engine {engine!r} is not available: {FROZEN}; leave engine at 'auto'")
    if engine != "auto":
        raise ValueError(f"engine must be 'auto', not {engine!r}")
    if dtype not in (None, "float64", "float32"):
        raise ValueError(f"dtype must be 'float64' or 'float32', not {dtype!r}")
    on_cpu = device in ("auto", "cpu")
    asked = dtype or ("float64" if on_cpu else "float32")
    if on_cpu and asked == "float64":
        return None
    if on_cpu:
        why = "the CPU engine runs in float64 only"
        fix = "leave dtype at its default (float64) to trace there without this note"
    else:
        why, fix = FROZEN, "pass device 'cpu' to trace there without this note"
    return f"device {device!r} in {asked} was asked for, but {why}: traced on the CPU in float64 instead; {fix}"


def trace_many(scenes: list[Scene], device: str = "auto", dtype: str | None = None, max_bounces: int = 64,
               max_rays: int = 5_000_000, escape_length: float = 100.0, block: bool = True,
               wave: bool | None = None, engine: str = "auto",
               record_segments: bool | str = True, ghost_order: int = 0,
               min_child_power: float | None = None, ghost_budget: int | None = None, *,
               record_power: bool | Literal["summary"] = False,
               power_planes: tuple[PlaneProbe, ...] = (), record_paths: bool = False,
               _coherent=None) -> list[TraceResult]:
    """trace() of several scenes, each as if traced alone. They go through the compiled kernels together, with the
    four neighbour traces of every wave source, so many small traces cost about one large one.
    record_segments, ghost_order, min_child_power, ghost_budget: as in trace() (None: each scene's own, the default
    budget), the budget per scene.

    A scene that names no polarization is of unpolarized light. The scalar field gives every reflection the phase of
    s light, so where two paths to a detector differ by an odd number of reflections it is right for s and wrong for
    p (their fringes are complementary), and where one path's image is turned out of the table plane against the
    other's it interferes where real light does not. So where a wave source of such a scene reaches a detector along
    two or more paths (paths_meet), a retrace tracks its polarization with two incoherent copies of its rays.
    Unrelated sources stay scalar, even at a shared detector. The result says where the paths met
    (TraceResult.unpolarized_interference). A scene with one path per detector is traced once, as before."""
    if record_segments not in (True, False, "chief", "report"):
        raise ValueError(f"record_segments must be True, False, 'chief' or 'report', not {record_segments!r}")
    if record_power not in (True, False, "summary"):
        raise ValueError(f"record_power must be True, False or 'summary', not {record_power!r}")
    if record_paths and record_segments is not True:
        raise ValueError("record_paths=True requires record_segments=True")
    note = _fallback_note(device, dtype, engine)
    if not scenes:
        return []
    if record_segments in (True, "report") and any(sc.physical_field is not None for sc in scenes):
        record_segments = True  # A surviving off-axis ray may define the physical route.
        record_paths = True  # Split children share the launch ray ID. Keep their parent segments.
    # A paraxial fibre coupling (wave.paraxial): each Gaussian source's chief ray and its four neighbours, traced in
    # the same batch as plain scenes that share their scene's geometry (_trace_batch's `follows`), their beams then
    # given to the hits at every fibre face.
    paraxial = [g for g, sc in enumerate(scenes) if sc.paraxial_coupling]
    G = len(scenes)
    completed_launches = 0

    def run_batch(batch: list[Scene], follows: dict[int, int], *, selective: bool = False) -> list[TraceResult]:
        nonlocal completed_launches
        launch_counts = [0] * len(batch)
        try:
            if _coherent is not None:
                traced = _coherent(batch, max_bounces, max_rays, block, min_child_power, selective, launch_counts)
            else:
                traced = _trace_batch(batch, max_bounces, max_rays, escape_length, block, wave, record_segments,
                                      ghost_order, min_child_power, ghost_budget, follows=follows,
                                      record_power=record_power, power_planes=power_planes, selective=selective,
                                      record_paths=record_paths, launch_counts=launch_counts)
        except SceneError as error:
            error.rays_traced += completed_launches + sum(launch_counts)
            raise
        completed_launches += sum(launch_counts)
        return traced

    results = run_batch(list(scenes) + [wavemod.paraxial.chief_scene(scenes[g]) for g in paraxial],
                        {G + i: g for i, g in enumerate(paraxial)})
    chief = dict(zip(paraxial, results[G:]))
    results = results[:G]
    # Interferometers in a scene that names no polarization: traced again as unpolarized light (see above).
    meets = {g: res.unpolarized_interference for g, res in enumerate(results) if res.unpolarized_interference}
    if meets:
        again = sorted(meets)
        redo = [as_unpolarized(scenes[g], meets[g]) for g in again]
        # the chief rays as the scene is traced again (polarized), so that their path keys are the scene's
        chiefs_again = [i for i, g in enumerate(again) if g in chief]
        chiefs = [wavemod.paraxial.chief_scene(redo[i], selective=True) for i in chiefs_again]
        # Only the source list and launch count survive a polarization retry.
        if _coherent is not None:
            for g in again:
                results[g].detector_hits.clear()
                results[g].reflections.clear()
        redone = run_batch(redo + chiefs, {len(redo) + j: i for j, i in enumerate(chiefs_again)}, selective=True)
        for j, i in enumerate(chiefs_again):
            g = again[i]
            redone[i].rays_traced += chief[g].rays_traced
            chief[g] = redone[len(redo) + j]
        for g, res in zip(again, redone):
            res.unpolarized_interference = meets[g]
            res.rays_traced += results[g].rays_traced
            results[g] = res
    for g, cr in chief.items():
        results[g].rays_traced += cr.rays_traced
        wavemod.paraxial.attach(scenes[g], results[g], cr)
    if note:
        for res in results:
            res.notes.insert(0, note)
    return results


def _trace_batch(scenes: list[Scene], max_bounces: int, max_rays: int, escape_length: float, block: bool,
                 wave: bool | None, record_segments: bool | str = True, ghost_order: int = 0,
                 min_child_power: float | None = None, ghost_budget: int | None = None,
                 follows: dict[int, int] | None = None, record_power: bool | Literal["summary"] = False,
                 power_planes: tuple[PlaneProbe, ...] = (), *, selective: bool = False,
                 record_paths: bool = False, launch_counts: list[int], stream: _Stream | None = None,
                 launch: tuple | None = None, replay=None) -> list[TraceResult]:
    """Scenes traced with the bounces in the native kernels, in float64. Each result is that scene's
    trace alone, with its rays, segments and detector hits in the same order: rays in launch order, then the light
    split from them, by surface.

    The batch is a list of entries: each scene traced as such (role 0) and, for a scene with a wave source, its four
    neighbour traces (roles 1-4, see `wave/beamlets.py`). Every ray carries its entry; the kernels read its scene's geometry.

    follows: {scene index: index of the scene whose geometry it shares} for scenes that differ from it only in their
    sources (wave.paraxial.chief_scene): their surfaces, blockers and packing are that scene's, not built again, and
    they are traced plain, without ghosts or segments. Each entry accumulates its launches in launch_counts for
    its scene as they are made, including if a later error prevents returning a result."""

    follows = follows or {}
    # Check before even the wave launch arrays. Each neighbour trace launches a subset of its scene's sources.
    pol_scene = [sc.polarized for sc in scenes]
    for sc, pol in zip(scenes, pol_scene):
        n_launch = _launch_count(sc, pol, selective=selective)
        if n_launch > max_rays:
            raise SceneError(f"scene {sc.name!r} would launch {n_launch} rays including polarization copies, exceeding "
                             f"max_rays={max_rays}. Reduce the sources' rays or raise max_rays to at least {n_launch}.")

    options = TraceOptions(max_bounces, max_rays, escape_length, record_segments, record_power,
                           record_paths, CULL, AGREE_CHILDREN)
    geometry = pack_batch(scenes, follows, block, stream, INDEX, CLIP_CHUNK_BYTES, CULL)
    batch = launch_batch(scenes, geometry, follows, pol_scene, wave, selective, ghost_order,
                                  GHOST_BUDGET if ghost_budget is None else int(ghost_budget),
                                  min_child_power, record_segments, launch_counts, stream, launch, replay)
    log = begin_recording(geometry, batch, options, power_planes)
    geometric = native_transport(geometry, batch, log, options, follows, stream, power_planes)
    if replay is not None:
        assert batch.initial is not None
        replay.start(batch.initial.ray_id, batch.initial.field_columns[1] if batch.polarized else 0)
    if geometric:
        batch.initial = None
    else:
        bounces(geometry, batch, log, options, stream, replay)
    return collect(scenes, geometry, batch, log, options, follows, block, launch_counts, replay,
                   selective, UNPOLARIZED_INTERFERENCE)
