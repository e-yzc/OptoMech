"""Non-sequential ray tracer.

Every ray is tested against every surface at each bounce and takes the nearest hit,
so elements can sit at any pose and be met in any order. The bounces run in compiled
kernels (Numba reference and optional C++ routines) on the CPU, in float64; the arrays around them are NumPy.
That is the only engine: the GPU engines are frozen (kept in frozen/, not part of the package), and a trace asked
for on another device or in float32 runs here all the same and says so in its notes.

Vectors are stored as rows: local = (world - origin) @ R, world = local @ R.T, where
the columns of R are the surface's local axes in world coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from .. import _jit, mechanics
from .. import wave as wavemod
from .._native import backend
from ..parts import materials
from ..scene import GHOST_ORDER_MAX, Scene, SceneError
from ..scene.aiming import UnreachableAim, resolve_aim
from ..wave.masked import PupilHits, focal_pupil

if TYPE_CHECKING:
    from .trace_power import PlaneProbe

_GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


class CoincidentMonitor(SceneError):
    """A monitor and another surface meet a ray at the same distance."""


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
    segment_links: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


def _launch(scene: Scene, launches: dict, role: int = 0, eps: tuple[float, float] = (0.0, 0.0)):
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
        i = np.arange(n, dtype=np.float64)
        # Sunflower pattern on the unit disk. Ray 0 sits at the centre: the chief ray.
        rr = np.sqrt(i / max(n - 1, 1))
        angle = i * _GOLDEN_ANGLE
        u, v = rr * np.cos(angle), rr * np.sin(angle)
        if src.preview_pupil is not None:
            u, v = src.preview_pupil.T
        frame = np.array(src.frame, dtype=np.float64)  # rows: the source's axes in world coordinates
        origin = np.array(src.position, dtype=np.float64)
        start = np.zeros(n)
        weight = np.full(n, 1 / n)
        if src.name in launches:
            L = launches[src.name]
            lp, ld = L.pos.copy(), L.dir.copy()
            if role in (1, 2):
                lp[:, role - 1] += eps[0]
            elif role in (3, 4):
                ld[:, role - 3] += eps[1]
                ld[:, 2] = np.sqrt(1 - (ld[:, :2] ** 2).sum(-1))
            pos.append(origin + lp @ frame)
            direc.append(ld @ frame)
            start = np.array(L.opl0, dtype=np.float64)
            weight = np.array(L.weight, dtype=np.float64)
        elif src.given is not None:  # a 'rays' source: its own rays (the first n of them), in its frame
            rows = np.asarray(src.given[:n], dtype=np.float64)
            starts = origin + rows[:, :3] @ frame
            pos.append(starts)
            if src.aim is None:
                direc.append(rows[:, 3:6] @ frame)
            else:
                aim = resolve_aim(scene, src, starts)
                if not aim.valid.all():
                    bad = np.flatnonzero(~aim.valid)
                    raise UnreachableAim(f"source '{src.name}': pupil aim has unreachable geometry for {len(bad)} "
                                         f"ray(s), starting at launch row {bad[0] + 1}")
                direc.append(aim.directions)
            weight = rows[:, 6] / rows[:, 6].sum()
        elif src.type == "collimated":
            local = np.stack([u * src.diameter / 2, v * src.diameter / 2, np.zeros_like(u)], -1)
            pos.append(origin + local @ frame)
            direc.append(np.tile(frame[2], (n, 1)))
        else:
            tan = math.tan(math.radians(src.half_angle_deg))
            local = np.stack([u * tan, v * tan, np.ones_like(u)], -1)
            local = local / np.linalg.norm(local, axis=-1, keepdims=True)
            pos.append(np.tile(origin, (n, 1)))
            direc.append(local @ frame)
        wl.append(np.full(n, float(src.wavelength_nm)))
        power.append(src.power * weight)
        ray_id.append(np.arange(chief[src.name], chief[src.name] + n, dtype=np.int64))
        opl.append(start)
    cat = np.concatenate
    return cat(pos), cat(direc), cat(wl), cat(power), cat(ray_id), cat(opl), chief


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
# A bounce's bookkeeping (counts, segments, children, the next bounce's rays) in compiled passes (kernels.tally,
# segments, offspring, regroup); off runs the NumPy it replaces, only to hold the two to each other bit for bit
# (tests/engine/test_compiled.py) or to measure them.
COMPILED_BOOKKEEPING = True
# A wave source's neighbour traces make a child where their ray made one (by ray id and path key); off only to show
# what that fixes (tests/engine/test_segments.py).
AGREE_CHILDREN = True
# A scene that names no polarization is traced again as unpolarized light where a wave source's paths meet at a
# detector (trace_many); off only to show the scalar field's s-light fringe that this replaces (tests).
UNPOLARIZED_INTERFERENCE = True
# Ghost rays: how many reflections a command traces where the scene does not say (its `fresnel: {ghost_order}`).
GHOST_ORDER_DEFAULT = 2
# The most ghost ray-bounces a trace of one scene takes (trace's ghost_budget): two 3-order gratings among lenses
# multiply each ghost by 9 a crossing (millions of segments, gigabytes, from a few hundred rays).
GHOST_BUDGET = 1_000_000
# The most memory (bytes) a bounce's rays x surfaces clipping matrix takes at once (_trace_batch's nearest): rays go
# through the kernel this many surface-bytes at a time. Results do not depend on it.
CLIP_CHUNK_BYTES = 1 << 24


def ghost_orders(scene: Scene, default: int = GHOST_ORDER_DEFAULT) -> int:
    """The ghost order a command traces a scene with: its `fresnel: {ghost_order}`, else `default`."""
    return default if scene.ghost_order is None else scene.ghost_order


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
        lit = hits["power"] > 0
        for index in np.unique(owner[lit]).tolist():
            if scene.sources[index].wave and np.unique(path[lit & (owner == index)]).size > 1:
                out.setdefault(scene.sources[index].name, []).append(name)
    return out


def as_unpolarized(scene: Scene, meets: dict[str, list[str]]) -> Scene:
    """Mark the wave sources whose polarization the automatic retrace must track."""
    from dataclasses import replace

    return replace(scene, sources=[replace(s, polarization_given=True) if s.name in meets else s for s in scene.sources])


# Focus counting (_foci): the regularising imaginary part of the beamlet curvature, per mm (it only keeps the 2 x 2
# complex matrices invertible where a segment starts at a caustic; any small positive value counts the same foci).
_FOCUS_EPS = 1e-9


def _foci(pos, direc, t, ray_id, path, ent, ent_geo, ent_role, curv, eps, gorder) -> np.ndarray:
    """How many line foci each ray of a traced field crosses on its segment from pos along direc to the next object
    (at distance t), (n,) int (0 for rays of the neighbour traces, of no wave source, or whose four neighbours are
    not on the same path).

    The ray's transfer from its launch (from its four neighbour traces, offset in launch x, y and direction x, y, as
    wave.attach takes it at a detector), taken across the ray at the segment's start: positions X and directions Y
    by launch position and direction. Along the segment X(s) = X + s Y (a straight line). A beamlet's A + B Q0 has the
    real part A' = A + c B (c the launch's wavefront curvature, curv; Q0's imaginary part is the beamlet's width), whose
    eigenvalues vanish at the ray's foci: each such zero turns that eigenvalue's phase by pi. So the count is the
    number of eigenvalues mu of (A' + i e B)^-1 (C' + i e D) with 1 + t mu past the imaginary axis (Re < 0): a factor
    of det(A' + s C') = det A' (1 + s mu1)(1 + s mu2) that changes sign within the segment. wave.attach takes the
    branch of each beamlet's sqrt det from it (_focus_signs)."""
    n = pos.shape[0]
    out = np.zeros(n, dtype=np.int64)
    if COMPILED_BOOKKEEPING:
        from . import kernels as K

        args = (t, ray_id, path, ent, ent_geo, ent_role, gorder)
        ext = backend()
        if ext is not None and _native_inputs(args, (np.float64,) + (np.int64,) * 6):
            main, nbr, found = ext.focus_neighbours(*args)
        else:
            main, nbr, found = K.focus_neighbours(*args)
    else:
        main, nbr, found = _focus_neighbours(t, ray_id, path, ent, ent_geo, ent_role)
    if main.size:
        crossed = np.zeros(main.size, dtype=np.int64)
        wavemod.count_foci(pos, direc, t, main, nbr, found, curv, float(eps[0]), float(eps[1]), _FOCUS_EPS, crossed)
        out[main] = crossed
    return out


def _focus_neighbours(t, ray_id, path, ent, ent_geo, ent_role):
    """Reference stable search for kernels.focus_neighbours, including the unused ghost rows."""
    role = ent_role[ent]
    main = np.nonzero((role == 0) & np.isfinite(t))[0]
    key = ray_id * wavemod.PATH_MODULUS + path
    g_of = ent_geo[ent]
    mk, mg = key[main], g_of[main]
    nbr = np.zeros((main.size, 4), dtype=np.int64)
    found = np.ones(main.size, dtype=np.bool_)
    for r in (1, 2, 3, 4):
        theirs = np.nonzero(role == r)[0]
        if theirs.size == 0:
            found[:] = False
            break
        tg = g_of[theirs]
        for g in np.unique(mg).tolist():  # by scene: ray ids and path keys are a scene's own
            m = np.nonzero(mg == g)[0]
            th = theirs if tg[0] == g and (tg == g).all() else theirs[tg == g]
            if th.size == 0:
                found[m] = False
                continue
            order = np.argsort(key[th], kind="stable")
            sk = key[th][order]
            j = np.minimum(np.searchsorted(sk, mk[m]), sk.size - 1)
            found[m] &= sk[j] == mk[m]
            nbr[m, r - 1] = th[order[j]]
    return main, nbr, found


def _jones(source):
    """A source's Jones vector (Ex, Ey) along its local x and y, or None for unpolarized light (Source.polarization)."""
    return source.polarization


# A ray launched closer than this (the sine of its angle, rad) to its source's local x or -x takes its polarization
# basis from local y (_polarize_launch). Beyond it, x projected across the ray is good to 1e-10 rad in direction.
BASIS_EPS = 1e-6


def _polarize_launch(sources, rays: list[np.ndarray], selective: bool = False) -> list[np.ndarray]:
    """The launched rays of these sources (pos, direc, wl, power, ray_id, opl, in launch order, as _launch gives them)
    with each ray's field E (n, 3) complex and its copy index (n,) int8 added. A polarized source's E is its Jones
    vector along its local x and y, both made square to the ray (for a ray off the source axis: x projected across it,
    y = d x x). A ray within BASIS_EPS (rad) of local x or -x, where x has no direction across it, takes its basis
    from local y instead: y projected across the ray, x = y x d (a ray along +x: x' = -z, y' = y). The two are the same
    for a ray leaving x or -x towards the axis +z without a local y component (a fan in the x-z plane); elsewhere the
    switch turns the basis about the ray by the ray's azimuth about x, as the projected basis itself turns there with
    that azimuth, and only within BASIS_EPS of x. An unpolarized source is launched twice, E along x (copy 0) and
    along y (copy 1), each copy with half the power: two incoherent copies of the same rays, the second after the
    first."""
    pos, direc, wl, power, ray_id, opl = rays
    out: list[list[np.ndarray]] = [[] for _ in range(8)]
    at = 0
    for src in sources:
        sl = slice(at, at + src.rays)
        at += src.rays
        d = direc[sl]
        if selective and not src.polarization_given:
            # Zero field is the kernels' scalar ray, as in a batch mixing scalar and polarized scenes.
            for i, a in enumerate(rays):
                out[i].append(a[sl])
            out[6].append(np.zeros((src.rays, 3), dtype=np.complex128))
            out[7].append(np.zeros(src.rays, dtype=np.int8))
            continue
        x = np.asarray(src.frame[0], dtype=np.float64)
        e1 = x[None, :] - (d @ x)[:, None] * d
        across = np.linalg.norm(e1, axis=1, keepdims=True)  # the sine of the ray's angle to x
        near = across[:, 0] < BASIS_EPS
        if near.any():  # along x: the basis from y (BASIS_EPS); every other ray as it is, bit for bit
            y = np.asarray(src.frame[1], dtype=np.float64)
            dn = d[near]
            e2n = y[None, :] - (dn @ y)[:, None] * dn
            e2n /= np.linalg.norm(e2n, axis=1, keepdims=True)
            e1[near] = np.cross(e2n, dn)
            across[near] = 1.0
        e1 /= across
        e2 = np.cross(d, e1)
        jones = _jones(src)
        if jones is None:
            copies = [(e1.astype(np.complex128), power[sl] * 0.5, 0), (e2.astype(np.complex128), power[sl] * 0.5, 1)]
        else:
            copies = [(complex(jones[0]) * e1 + complex(jones[1]) * e2, power[sl], 0)]
        for field_, pw, c in copies:
            for i, a in enumerate((pos[sl], d, wl[sl], pw, ray_id[sl], opl[sl], field_,
                                   np.full(src.rays, c, dtype=np.int8))):
                out[i].append(a)
    return [np.concatenate(x) for x in out]


def detector_jones(field: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Rotate each transverse field to the detector plane along the shortest turn of its ray to the nearer
    normal (+z forward, -z backward). Both inputs are in detector coordinates. This is the xy part of that
    rotation for field perpendicular to direction. Unlike dropping z, it preserves lengths and orthogonality."""
    z = direction[:, 2]
    scale = np.where(z >= 0, 1.0, -1.0) / (1.0 + np.abs(z))
    return field[:, :2] - direction[:, :2] * (scale * field[:, 2])[:, None]


# Ghost rays carry the surfaces of their first two reflections, packed in VIA_BITS bits each (index + 1; 0: none, or
# a surface past 1022).
VIA_BITS = 10


def ghost_via(order, via, k):
    """A ghost child's packed reflection surfaces (via: the parent's) with surface k added, where its parent had
    taken fewer than two reflections (order)."""
    mark = (k + 1) * ((k + 1) < (1 << VIA_BITS))
    return via + mark * (order < 2) * (1 << VIA_BITS) ** (order * (order < 2))


def unpack_via(via) -> np.ndarray:
    """(n, 2) surface indices of the first two reflections from packed via values (-1: none)."""
    via = np.asarray(via, dtype=np.int64)
    m = (1 << VIA_BITS) - 1
    return np.stack([(via & m) - 1, ((via >> VIA_BITS) & m) - 1], 1)


def _native_inputs(arrays, dtypes) -> bool:
    """Keep unusual layouts and dtypes on the reference path without copying ray buffers."""
    return all(a.flags.c_contiguous and a.flags.aligned and a.dtype == dt
               for a, dt in zip(arrays, dtypes, strict=True))


def _carry(v: np.ndarray, d_in: np.ndarray, d_out: np.ndarray, reflected) -> np.ndarray:
    """Unit vectors v (n, 3), square to rays of direction d_in, carried to their new direction d_out: mirrored in the
    plane of reflection where the ray reflected (its normal is along d_out - d_in), else made square to d_out (exact
    for a ray that goes on undeviated, close to parallel transport where it refracts)."""

    from . import kernels as K

    out = np.empty_like(v)
    reflected = np.asarray(reflected, dtype=np.bool_)
    if not reflected.ndim:
        reflected = np.full(v.shape[0], bool(reflected))
    ext = backend()
    if ext is not None and _native_inputs((v, d_in, d_out, reflected), (np.float64,) * 3 + (np.bool_,)):
        ext.carry(v, d_in, d_out, reflected, out, _jit.get_num_threads())
    else:
        with K.PARALLEL:
            K.carry(v, d_in, d_out, reflected, out)
    return out


def _turns(n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI, SF):
    """What a bounce does to the rays' reflection counts and carried launch axes (where a field is traced): the
    counts and axes after it (a mirror that let the ray go on, or total internal reflection, reflected it), and a
    function giving the carried axis in the local x and y of the detector or monitor each ray of a mask met."""

    from . import kernels as K

    count, out = np.empty_like(n_refl), np.empty_like(carried)
    args = (n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI)
    dtypes = (np.int64, np.float64, np.float64, np.float64, np.int8, np.int64, np.int64, np.bool_, np.int64)
    ext = backend()
    if ext is not None and _native_inputs(args, dtypes):
        ext.turn(*args, count, out, _jit.get_num_threads())
    else:
        with K.PARALLEL:
            K.turn(*args, count, out)

    def local(mask):  # local = world @ R: x and y are the first two columns of R
        R = SF[geo[mask], best_k[mask], K.R0:K.R0 + 9]
        v = carried[mask]
        return np.stack([v[:, 0] * R[:, 0] + v[:, 1] * R[:, 3] + v[:, 2] * R[:, 6],
                         v[:, 0] * R[:, 1] + v[:, 1] * R[:, 4] + v[:, 2] * R[:, 7]], -1)

    return count, out, local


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
               power_planes: tuple[PlaneProbe, ...] = (), record_paths: bool = False) -> list[TraceResult]:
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


def _grouped_sums(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> list[tuple[tuple[int, int], int, float]]:
    """The pairs (a, b) that occur, in order, each with how many rows have it and the sum of their w."""
    keys, inverse = np.unique(np.stack([a, b], 1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts, sums = np.bincount(inverse, minlength=len(keys)), np.bincount(inverse, w, len(keys))
    return [((int(k[0]), int(k[1])), int(c), float(p)) for k, c, p in zip(keys.tolist(), counts, sums)]


def _trace_batch(scenes: list[Scene], max_bounces: int, max_rays: int, escape_length: float, block: bool,
                 wave: bool | None, record_segments: bool | str = True, ghost_order: int = 0,
                 min_child_power: float | None = None, ghost_budget: int | None = None,
                 follows: dict[int, int] | None = None, record_power: bool | Literal["summary"] = False,
                 power_planes: tuple[PlaneProbe, ...] = (), *, selective: bool = False,
                 record_paths: bool = False, launch_counts: list[int]) -> list[TraceResult]:
    """Scenes traced with the bounces in the compiled kernels (kernels.py), in float64. Each result is that scene's
    trace alone, with its rays, segments and detector hits in the same order: rays in launch order, then the light
    split from them, by surface.

    The batch is a list of entries: each scene traced as such (role 0) and, for a scene with a wave source, its four
    neighbour traces (roles 1-4, see `wave/beamlets.py`). Every ray carries its entry; the kernels read its scene's geometry.

    follows: {scene index: index of the scene whose geometry it shares} for scenes that differ from it only in their
    sources (wave.paraxial.chief_scene): their surfaces, blockers and packing are that scene's, not built again, and
    they are traced plain, without ghosts or segments. Each entry accumulates its launches in launch_counts for
    its scene as they are made, including if a later error prevents returning a result."""

    from . import kernels as K

    eps = 1e-9
    G = len(scenes)
    follows = follows or {}
    # Check before even the wave launch arrays. Each neighbour trace launches a subset of its scene's sources.
    pol_scene = [sc.polarized for sc in scenes]
    for sc, pol in zip(scenes, pol_scene):
        n_launch = _launch_count(sc, pol, selective=selective)
        if n_launch > max_rays:
            raise SceneError(f"scene {sc.name!r} would launch {n_launch} rays including polarization copies, exceeding "
                             f"max_rays={max_rays}. Reduce the sources' rays or raise max_rays to at least {n_launch}.")
    surfaces = [sc.traced_surfaces for sc in scenes]
    bodies: list[list] = [[] for _ in scenes]
    for g, sc in enumerate(scenes):
        if block and g not in follows:
            bodies[g] = mechanics.blockers(sc)
    for g, lead in follows.items():
        surfaces[g], bodies[g] = surfaces[lead], bodies[lead]
    n_surf = np.array([len(x) for x in surfaces], dtype=np.int64)
    n_body = np.array([len(x) for x in bodies], dtype=np.int64)
    packed: list = [None] * G
    for g in range(G):
        if g not in follows:
            packed[g] = K.pack_geometry(surfaces[g], bodies[g])
    for g, lead in follows.items():
        packed[g] = packed[lead]
    SF, SI, SA, SP, BF, SS = (K.stack([p[i] for p in packed]) for i in range(6))
    S, B = SF.shape[1], BF.shape[1]  # padded counts: body j of any scene is object S + j
    # Each scene's spatial index (none for a small scene), stacked as the rest; padding rows are never visited.
    index = [K.pack_index(p[0], p[4]) for p in packed] if INDEX else []
    n_nodes = np.array([x[0].shape[0] for x in index] if INDEX else [0] * G, dtype=np.int64)
    XF, XI, XO = ((K.stack([x[i] for x in index]) for i in range(3)) if INDEX else
                  (np.zeros((G, 0, K.NX)), np.zeros((G, 0, K.NXI), dtype=np.int64), np.zeros((G, 0), dtype=np.int64)))
    scratch = np.empty((_jit.get_num_threads(), max(S, 1)))
    # Only batches containing monitors need simultaneous-hit checks. Reuse one distance row per worker.
    has_monitor = (SI[:, :, K.I_KIND] == K.KIND["monitor"]).any(axis=1)
    monitors = bool(has_monitor.any())
    hit_scratch = np.empty((scratch.shape[0], S + B if monitors else 0))
    # The faces of one closed piece of glass (a prism, scene/prism.py), by geometry: solid[g, k] numbers the prism
    # surface k belongs to, -1 for any other surface. A ray that meets one face of a prism does not pass "just
    # outside" its other faces: they are the same glass's other sides, whose planes it crosses outside them on its
    # way in. None where no scene has a prism (nothing else is changed).
    solid = None
    for g in range(G):
        lead_scene = scenes[follows.get(g, g)]
        prisms = [e.name for e in lead_scene.elements if e.type == "prism"]
        if prisms:
            solid = np.full((G, max(S, 1)), -1, dtype=np.int64) if solid is None else solid
            for k, face in enumerate(surfaces[g]):
                if face.element in prisms:
                    solid[g, k] = prisms.index(face.element)

    # A bounce's rays go through the kernel's rays x surfaces clipping matrix CLIP_CHUNK_BYTES at a time, and each
    # piece is reduced at once to what the trace keeps of it (kernels.clip_reduce: per entry and surface tallies, each
    # row's first surface passed just outside of). Neither the matrix (400 MB at 400 000 rays and 1 000 surfaces) nor
    # its events (up to rays x surfaces of them, 16 bytes each, where rays pass just outside many apertures) is held.
    chunk = max(1, CLIP_CHUNK_BYTES // max(S, 1))
    clip_buf = np.empty((0, S), dtype=np.bool_)
    solid_ = np.full((1, 1), -1, dtype=np.int64) if solid is None else solid

    ext = backend()
    reduce_clip = K.clip_reduce if ext is None else ext.clip_reduce

    def ray_kernel(name, *args):
        if ext is None:
            with K.PARALLEL:
                getattr(K, name)(*args)
        else:
            getattr(ext, name)(*args, _jit.get_num_threads())

    def nearest(pos, direc, geo, bodies_too=True, clip=None):
        """best_t, best_k and, with clip = (ent, gorder, power), the clipping of the light itself: per entry and surface
        the rays and power passing just outside its aperture, each row's first such surface (-1 none) and the count of
        such events (kernels.clip_reduce)."""
        nonlocal clip_buf
        n = pos.shape[0]
        best_t, best_k = np.empty(n), np.empty(n, dtype=np.int64)
        if clip is not None:
            n_clip, w_clip = np.zeros((E, S), dtype=np.int64), np.zeros((E, S))
            first, kept = np.full(n, -1, dtype=np.int32), 0
        nb_ = n_body if bodies_too else np.zeros_like(n_body)
        coincident = np.empty(min(n, chunk) if monitors else 0, dtype=np.int32)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            if clip_buf.shape[0] < b - a:
                clip_buf = np.empty((b - a, S), dtype=np.bool_)
            buf = clip_buf[:b - a]
            ray_kernel("nearest", pos[a:b], direc[a:b], geo[a:b], n_surf, nb_, eps, CULL, SF, SI, SA, SP, BF, XF, XI, XO,
                       n_nodes, scratch, best_t[a:b], best_k[a:b], buf, hit_scratch, coincident,
                       clip[1][a:b] if clip is not None else np.empty(0, dtype=np.int64))
            if monitors and coincident[:b - a].max() >= 0:
                row = int(np.argmax(coincident[:b - a] >= 0))
                g = int(geo[a + row])
                k, other = int(best_k[a + row]), int(coincident[row])
                if k >= S or surfaces[g][k].kind != "monitor":
                    k, other = other, k
                what = repr(surfaces[g][other].name) if other < S else mechanics.describe(bodies[g][other - S])
                raise CoincidentMonitor(
                    f"Monitor '{surfaces[g][k].name}' and {what} have coincident hits within "
                    f"{eps:g} mm along a ray. Move the monitor slightly before or after the surface.")
            if clip is not None and S:
                kept += reduce_clip(buf, a, clip[0], clip[1], clip[2], geo, best_k, solid is not None, solid_,
                                      n_clip, w_clip, first)
        if clip is None:
            return best_t, best_k, None
        return best_t, best_k, (n_clip, w_clip, first, kept)

    # Wave sources start where their beam meets the first surface: one ray down each axis, all scenes at once. A
    # monitor (a plane that measures and passes the light as it is) is not that surface: the ray goes on through it,
    # if no optic follows, the last monitor sets the launch distance. Warn about that exception.
    monitor_only: list[tuple[int, str]] = []
    waves = [any(s.wave for s in sc.sources) if wave is None else wave for sc in scenes]
    axis = [(g, s) for g, sc in enumerate(scenes) for s in sc.sources if s.wave]
    launches: list[dict] = [{} for _ in scenes]
    if axis:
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
    budget = GHOST_BUDGET if ghost_budget is None else int(ghost_budget)
    if budget < 0:
        raise SceneError(f"ghost_budget must be 0 or more ray-bounces, not {ghost_budget}")
    ghost_used = np.zeros(len(entries), dtype=np.int64)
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
        out = _launch(scenes[g], launches[g], role, wavemod.DIFFERENTIAL if role else (0.0, 0.0))
        parts.append(list(out[:6]))
        if role == 0:
            launch_state[g] = (out[3].copy(), out[5].copy())
        if pol_scene[g]:
            parts[-1] = _polarize_launch(launched[e], parts[-1], selective)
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
    wavelengths = [np.unique([s.wavelength_nm for s in sc.sources]) for sc in scenes]
    NTAB = K.stack([K.index_table(surfaces[g], wavelengths[g]) for g in range(G)])
    pos, direc, wl, power, ray_id, opl = (np.concatenate([p[i] for p in parts]) for i in range(6))
    pos, direc = np.ascontiguousarray(pos), np.ascontiguousarray(direc)
    ent = np.concatenate([np.full(p[0].shape[0], e, dtype=np.int64) for e, p in enumerate(parts)])
    wi = np.concatenate([np.searchsorted(wavelengths[g], parts[e][2]) for e, (g, _) in enumerate(entries)])
    path = np.zeros(pos.shape[0], dtype=np.int64)
    if polarized:
        efield = np.ascontiguousarray(np.concatenate([p[6] for p in parts]))
        pcopy = np.concatenate([p[7] for p in parts])
        path = pcopy.astype(np.int64) * wavemod.COPY_SEED  # the copy seeds the path key: two paths (wave.COPY_SEED)
    # Keep the full path for matching beamlet neighbours. For wavefronts, subtract the part
    # of its rolling hash due to polarization copies and passive monitors (path_bias).
    multiplier, modulus = wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS
    two_steps = multiplier**2 % modulus
    path_bias = path.copy() if monitors else None
    n_med = np.ones_like(power)
    if any(s.medium is not None for sc in scenes for s in sc.sources):  # a source in glass: its rays start there
        mediums = []
        for e, (g, _) in enumerate(entries):
            srcs = scenes[g].sources
            starts = np.array([chiefs[e][s.name] for s in srcs], dtype=np.int64)
            n_src = np.array([1.0 if s.medium is None else float(materials.refractive_index(s.medium,
                                                                                          s.wavelength_nm / 1000))
                              for s in srcs], dtype=np.float64)
            mediums.append(n_src[np.searchsorted(starts, parts[e][4], side="right") - 1])
        n_med = np.concatenate(mediums)
    gorder = np.zeros(pos.shape[0], dtype=np.int64)  # each ray's ghost order: its Fresnel reflections
    via = np.zeros(pos.shape[0], dtype=np.int64)  # and the surfaces of its first two (ghost_via)
    last = np.full(pos.shape[0], -1, dtype=np.int64)  # the surface each ray met last (-1: none yet)
    # Where a field is traced, each ray's reflections, splitter reflections among them, and its source's launch x axis
    # carried along (_turns): counted here from what the kernels return, so a trace without a field pays nothing.
    counting = any(launches[g] and waves[g] for g in range(G))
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

        curv = np.concatenate([np.full(s.rays * _copies(s, pol_scene[g], selective),
                                       launch_curvature(g, s), dtype=np.float64)
                               for (g, _), ss in zip(entries, launched) for s in ss])
        if phasing:
            n_phase = np.zeros(pos.shape[0])
        carried = np.concatenate([np.tile(np.array(s.frame[0], dtype=np.float64),
                                          (s.rays * _copies(s, pol_scene[g], selective), 1))
                                  for (g, _), ss in zip(entries, launched) for s in ss])

    count = {f: np.zeros((E, S), dtype=np.int64) for f in
             ("hits", "clipped", "wrong", "stopped", "behind", "through")}
    weight = {f: np.zeros((E, S)) for f in ("clipped", "stopped", "hit", "behind", "through")}
    # Annulus apertures (irises, mirrors with a hole): (scene, surface, origin, frame rows, hole radius). The light
    # through a hole meets nothing there, so it is counted here (NumPy, per bounce), not in the kernels.
    holes = [(g, k, np.array(sf_.origin, dtype=np.float64), np.array(sf_.frame, dtype=np.float64),
              float(sf_.aperture.hole_radius))
             for g, surfs in enumerate(surfaces) if g not in follows for k, sf_ in enumerate(surfs)
             if sf_.aperture is not None and sf_.aperture.shape == "annulus"]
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
    # Phase surfaces (gratings, phase plates): their further orders are children (kernels.orders), and the orders that
    # do not propagate are gathered (entry, surface, which traced order j, wavelength, the power it would have carried).
    phased = bool(np.isin(SI[:, :, K.I_KIND], (K.KIND["phase"], K.KIND["phase_mirror"])).any())
    evanescent: list[tuple] = []

    # Polarizers: the power of the light that meets each for the first time along its ray (forward light; what comes
    # back through it, as into an isolator's input polarizer, has met it before) and the power of that light it
    # passes. pbit[g, k]: the bit of polarizer k of scene g in each ray's `visited` mask (-1: not a polarizer, or past
    # the 63rd of a scene).
    pbit = np.full((G, max(S, 1)), -1, dtype=np.int64)
    for g, surfs in enumerate(surfaces):
        ks = [k for k, s in enumerate(surfs) if s.kind == "polarizer"][:63]
        pbit[g, ks] = np.arange(len(ks))
    pol_track = polarized and bool((pbit >= 0).any())
    if pol_track:
        visited = np.zeros(pos.shape[0], dtype=np.int64)
        weight["pol_met"], weight["pol_passed"] = np.zeros((E, S)), np.zeros((E, S))

    # Whether a child is made is decided once per ray, in the entry traced as such, and carried to its neighbour
    # traces by ray id and path key (as wave.attach matches them): a share near min_child_power, met at slightly
    # other angles by the neighbours, then gives every beamlet its four neighbours. decided[g]: the keys of scene g's
    # children decided so far (ray * PATH_MODULUS + child path), sorted, and whether each was made.
    ent_role = np.array([role for _, role in entries], dtype=np.int64)
    power_starts: np.ndarray | None = None
    if power_planes or record_power == "summary":
        max_sources = max(len(c) for c in chiefs)
        power_starts = np.full((E, max_sources), np.iinfo(np.int64).max, dtype=np.int64)
        for e, (_, role) in enumerate(entries):
            if role == 0:
                power_starts[e, :len(chiefs[e])] = tuple(chiefs[e].values())

    if record_power:
        from .trace_power import PowerEvents, PowerSummary

        power_events: PowerEvents | PowerSummary | None
        if record_power == "summary":
            assert power_starts is not None
            normals = SF[:, :, K.R0+2:K.R0+9:3]
            power_events = PowerSummary(ent_role, power_starts, ent_geo, normals, S+B, max(orders)+1)
        else:
            power_events = PowerEvents(ent_role)
    else:
        power_events = None
    plane_tallies = None
    if power_planes:
        from .trace_power import tally_planes

        plane_table = np.asarray([(*p.origin_mm, *p.normal, p.radius_mm, p.extent_mm, p.direction) for p in power_planes])
        assert power_starts is not None
        plane_starts = power_starts
        plane_tallies = np.zeros((E, max_sources, len(power_planes), max(orders)+1, 2), dtype=np.float64)
    neighboured = AGREE_CHILDREN and bool((ent_role > 0).any())
    decided: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pending: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_made = True

    def agree(made, kids, child_path):
        """made (per child: kids its parent rows, child_path its path keys) with each neighbour trace's child made as
        its ray's own was, where that ray made or dropped a child of the same path; a child its ray never met keeps its
        own decision."""
        nonlocal all_made
        e = ent[kids]
        key = ray_id[kids] * wavemod.PATH_MODULUS + child_path
        own, nb = ent_role[e] == 0, ent_role[e] > 0
        for g in np.unique(ent_geo[e[own]]).tolist():
            mine = own & (ent_geo[e] == g)
            pending.setdefault(g, []).append((key[mine], made[mine]))
        # No child can disagree while every decision is positive. Retain unsorted
        # batches for later, including bounces where only ghosts had children.
        all_made = all_made and bool(made.all())
        if all_made or not nb.any():
            return made
        made = made.copy()
        for g in np.unique(ent_geo[e[nb]]).tolist():
            if g in pending:
                batches = pending.pop(g)
                if g in decided:
                    batches.insert(0, decided[g])
                k0, m0 = (np.concatenate(col) for col in zip(*batches, strict=True))
                order = np.argsort(k0, kind="stable")
                decided[g] = (k0[order], m0[order])
            if g not in decided:
                continue
            theirs = np.nonzero(nb & (ent_geo[e] == g))[0]
            ks, ms = decided[g]
            at = np.minimum(np.searchsorted(ks, key[theirs]), ks.size - 1)
            found = ks[at] == key[theirs]
            made[theirs[found]] = ms[at[found]]
        return made

    def by_entry(key_e, key_k, w=None, width=S):
        return np.bincount(key_e * width + key_k, weights=w, minlength=E * width).reshape(E, width)

    # record_segments="report": the segments analysis.summarize reads, of the light itself: the chief rays' (and what
    # splits from them), those a body stops (where its rays stop) and those that end on a graded filter (the beam
    # there).
    if record_segments == "report":
        profiled = np.zeros((G, max(S, 1)), dtype=np.bool_)
        for g, surfs in enumerate(surfaces):
            for k, sf_ in enumerate(surfs):
                profiled[g, k] = sf_.profile is not None

    def reported(e, rid, surf, order):
        """Which of these segments (entry, ray id, surface at the end, ghost order) record_segments="report" keeps."""
        on = (surf >= 0) & profiled[ent_geo[e], np.clip(surf, 0, max(S, 1) - 1)]
        return (order == 0) & (np.isin(e * (1 << 32) + rid, chief_keys) | (surf == -2) | on)

    parent = np.full(len(pos), -1, dtype=np.int64) if record_paths else None
    next_parent: np.ndarray | None = None
    link_columns: list[tuple] = []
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
            link_columns.append((ids, parent, path, rejected))
        else:
            next_parent[rows] = ids
            link_columns.append((ids, parent[rows], path[rows], rejected[rows]))

    def record(m, every, start, end, surf, bounce, st, body=None, rejected=None):
        """Segments of the rays in mask m (`every`: all of them); start, end and an array surf or body are cut to m;
        st, the status at the segment's end, is a code or an array over all rays. With them, what the ray carried
        along the segment: its optical path at the start, the medium's index, its power, the first surface it passed
        just outside of (-1: none) and, where a scene is polarized, its field: gathered for the rows kept only."""
        if not record_segments:
            return
        keep = recorded[ent] if every else recorded[ent[m]]
        if record_segments == "chief" and keep.any():  # only the chief rays, and what splits from them
            key = (ent if every else ent[m]) * (1 << 32) + (ray_id if every else ray_id[m])
            keep = keep & np.isin(key, chief_keys)
        elif record_segments == "report" and keep.any():
            e_m = ent if every else ent[m]
            keep = keep & reported(e_m, ray_id if every else ray_id[m],
                                   surf if isinstance(surf, np.ndarray) else np.full(e_m.shape[0], surf),
                                   gorder if every else gorder[m])
        if not keep.any():
            return
        n, whole = keep.shape[0], bool(keep.all())
        parts = (ent if every else ent[m], start, end, ray_id if every else ray_id[m],
                 surf if isinstance(surf, np.ndarray) else np.full(n, surf), wl if every else wl[m],
                 np.full(n, bounce), np.full(n, -1) if body is None else body, gorder if every else gorder[m])
        if not whole:
            parts = tuple(x[keep] for x in parts)
        # The carried state, gathered once for the rows kept (the chief rays alone pay for theirs only).
        rows = (None if whole else keep) if every else (np.nonzero(m)[0] if whole else np.nonzero(m)[0][keep])
        sub = [a if rows is None else a[rows] for a in (opl, n_med, power)]
        if clipping:  # the first surface passed just outside of, -1 for none
            sub.append(first_clip if rows is None else first_clip[rows])
        else:
            sub.append(np.full(sub[0].shape[0], -1, dtype=np.int32))
        code = (st if rows is None else st[rows]) if isinstance(st, np.ndarray) else np.full(sub[0].shape[0], st,
                                                                                            dtype=np.int8)
        segs.append(parts + (code, *sub) + (((efield if rows is None else efield[rows]),) if polarized else ()))
        if record_paths:
            link(rows, np.zeros(len(pos), dtype=bool) if rejected is None else rejected)

    def chief_stops(stopped):
        """The chief rays among the rows of mask `stopped` (rays of the light itself a body stopped), by entry, body,
        then ray order: added to chief_of."""
        idx = np.nonzero(stopped)[0]
        is_chief = np.isin(ent[idx] * (1 << 32) + ray_id[idx], chief_keys)
        idx = idx[is_chief]
        for i in idx[np.lexsort((idx, best_k[idx], ent[idx]))]:  # by entry, body, then ray order
            chief_of[ent[i]].setdefault(int(best_k[i] - S), []).append(
                chief_key[int(ent[i]) * (1 << 32) + int(ray_id[i])])

    def ghost_chunk(r):
        """The detector hits of the ghost rays in r (a mask or rows)."""
        ghost_chunks.append((ent[r], best_k[r], rec[r], new_opl[r], power[r], ray_id[r], wl[r], new_path[r],
                             gorder[r], via[r]) + ((efield[r], pcopy[r]) if polarized else ()))

    def seen_chunk(r, turns):
        """The detector hits of the light itself in r (a mask or rows), with what a traced field needs (turns: the
        bounce's _turns, None where no field is traced)."""
        seen_chunks.append((ent[r], best_k[r], rec[r], new_opl[r], power[r], ray_id[r], wl[r], new_path[r])
                           + (((path[r] - path_bias[r]) % modulus,) if path_bias is not None else ())
                           + ((n_refl[r], n_split[r], turns(r)) if counting else ())
                           + ((n_foci[r],) if counting else ())
                           + ((n_phase[r],) if counting and phasing else ())
                           + ((efield[r], pcopy[r]) if polarized else ()))

    bookkeeping = K if ext is None else ext
    fast = COMPILED_BOOKKEEPING
    compact = fast and ghosting and not record_paths and not record_power and record_segments is True
    ghost_segs: list[tuple] = []
    no_field, no_copy = np.zeros((0, 6)), np.zeros(0, dtype=np.int8)  # placeholders where nothing is polarized
    no_hit = np.zeros(0, dtype=np.bool_)  # the hit mask, where the compiled bookkeeping does not need it
    no_clip = np.zeros(0, dtype=np.int32)  # each row's first clipped surface, where no ray was clipped
    every_recorded = bool(recorded.all())  # no neighbour traces, and segments asked for
    no_orders = (np.zeros(0, dtype=np.int64), np.zeros((0, K.NORD_MAX), dtype=np.int8),
                 np.zeros((0, K.NORD_MAX, 3)), np.zeros((0, K.NORD_MAX)), np.zeros((0, K.NORD_MAX)),
                 np.zeros((0, K.NORD_MAX), dtype=np.int64), np.zeros((0, K.NORD_MAX, 6)))
    alive: np.ndarray | None = None  # the rays that go on (a mask), where some trace stopped or ghosts were dropped
    for bounce in range(max_bounces + 1):
        if ghosting:  # the ghost budget: each entry's ghost rays this bounce, the first ones up to what is left
            gh = gorder > 0
            if alive is not None:
                gh &= alive
            if gh.any():
                now = np.bincount(ent[gh], minlength=E)
                past = ghost_used + now > budget
                if past.any():
                    alive = np.ones(gh.size, dtype=np.bool_) if alive is None else alive
                    for e in np.nonzero(past)[0].tolist():
                        rows = np.nonzero(gh & (ent == e))[0]
                        dropped = rows[budget - int(ghost_used[e]):]
                        alive[dropped] = False
                        if power_events is not None:
                            power_events.unresolved(ent[dropped], ray_id[dropped], wl[dropped], gorder[dropped],
                                                    last[dropped], power[dropped], pos[dropped], direc[dropped])
                        if gmax[e]:  # said once
                            notes[e].append(
                                f"ghost rays stopped after {budget:,} ray-bounces: the ghosts here are incomplete, "
                                "the light itself is not. Set fresnel: {ghost_order: 1} or children: {min_power: "
                                "0.01} to trace fewer ghosts in full")
                        gmax[e] = 0
                ghost_used = np.minimum(ghost_used + now, budget)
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
            at_limit += np.bincount(ent, minlength=E)
            if power_events is not None:
                power_events.unresolved(ent, ray_id, wl, gorder, last, power, pos, direc)
            break
        if record_paths:
            next_parent = np.full(n, -1, dtype=np.int64)
        geo = ent_geo[ent]
        best_t, best_k, (n_clip, w_clip, first_clip, n_clip_events) = nearest(pos, direc, geo,
                                                                             clip=(ent, gorder, power))
        if plane_tallies is not None:
            tally_planes(plane_table, plane_starts, ent_role, ent, ray_id, gorder, power, pos, direc,
                         best_k, best_t, escape_length, plane_tallies)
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
        if holes:  # the light itself through an annulus' hole: its segment crosses the vertex plane inside the hole
            reach = np.where(best_k >= 0, best_t, np.inf)
            if monitors:
                probe = (best_k >= 0) & (best_k < S)
                probe[probe] = SI[geo[probe], best_k[probe], K.I_KIND] == K.KIND["monitor"]
            for g, k, orig, fr, b in holes:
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
                    reached[at_probe] = t[at_probe] - reach[idx[at_probe]] <= eps
                cross = (dz != 0) & (t > eps) & reached
                idx, rel, d, t = idx[cross], rel[cross], d[cross], t[cross]
                at = rel + t[:, None] * d
                inside = (at @ fr[0]) ** 2 + (at @ fr[1]) ** 2 < b * b
                if inside.any():
                    count["through"][:, k] += np.bincount(ent[idx[inside]], minlength=E)
                    weight["through"][:, k] += np.bincount(ent[idx[inside]], power[idx[inside]], minlength=E)
        hit = (best_k >= 0) & (best_k < S) if not fast or pol_track else no_hit
        # fast: counted and recorded after interact (kernels.tally, kernels.segments)

        all_hit = False if fast else bool(hit.all())
        if not fast and not all_hit:
            miss, stopped = best_k < 0, best_k >= S
            if stopped.any() and record_segments:
                record(stopped, False, pos[stopped], pos[stopped] + best_t[stopped, None] * direc[stopped], -2,
                       bounce, K.BLOCKED, best_k[stopped] - S)
            if record_segments:
                record(miss, False, pos[miss], pos[miss] + direc[miss] * escape_length, -1, bounce, K.ESCAPED)
            if prim is not None:
                miss, stopped = miss & prim, stopped & prim
            if stopped.any():
                sb, se = best_k[stopped] - S, ent[stopped]
                body_rays += by_entry(se, sb, width=max(B, 1))
                body_power += by_entry(se, sb, power[stopped], width=max(B, 1))
                if chief_keys.size:
                    chief_stops(stopped)
            escaped += np.bincount(ent[miss], minlength=E)
            out_rows = np.nonzero(miss & (ent_role[ent] == 0))[0]
            if out_rows.size:
                escape_chunks.append((ent[out_rows], ray_id[out_rows], last[out_rows], power[out_rows]))

        new_pos, new_dir = np.empty_like(pos), np.empty_like(direc)
        new_n, new_power, new_opl = np.empty_like(n_med), np.empty_like(power), np.empty_like(opl)
        new_path, status = np.empty_like(path), np.empty(n, dtype=np.int8)
        child_dir, child_power, child_path = np.empty_like(direc), np.empty_like(power), np.empty_like(path)
        rec = np.empty((n, 5))
        wrong, tir = np.empty(n, dtype=np.bool_), np.empty(n, dtype=np.bool_)
        lost = np.empty(n, dtype=np.int16)  # a bit per evanescent order of a phase surface (up to NORD_MAX)
        ghost = gorder < gmax[ent] if ghosting else np.zeros(n, dtype=np.bool_)
        incident = (pos, direc, geo, best_t, best_k, n_med, power, opl, wi, path, ghost,
                    wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS, SF, SI, SA, NTAB, SS)
        outgoing = (new_pos, new_dir, new_n, new_power, new_opl, new_path, status, child_dir,
                    child_power, child_path, rec, wrong, tir, lost)
        if polarized:
            new_field, child_field = np.empty_like(efield), np.empty_like(efield)
            ray_kernel("interact_pol", *incident, efield.view(np.float64), *outgoing,
                       new_field.view(np.float64), child_field.view(np.float64))
        else:
            ray_kernel("interact", *incident, *outgoing)
        del incident, outgoing  # release references before regrouping a large batch
        if fast:  # the bounce's counts, in one compiled pass (the NumPy below, where not fast)
            out_rows, seen_rows, ghost_rows, n_stop = bookkeeping.tally(
                ent, best_k, power, status, gorder, prim is not None, ent_role, wrong, tir,
                count["hits"], count["wrong"], count["stopped"], count["behind"], weight["stopped"], weight["hit"],
                weight["behind"], body_rays, body_power, escaped, tirs)
            if n_stop and chief_keys.size:
                chief_stops((best_k >= S) if prim is None else (best_k >= S) & prim)
            if out_rows.size:
                escape_chunks.append((ent[out_rows], ray_id[out_rows], last[out_rows], power[out_rows]))
        if pol_track:  # light meeting a polarizer for the first time along its ray, and what of it passes
            b = pbit[geo, np.clip(best_k, 0, S - 1)]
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
        if phased:
            drows = np.nonzero((status == K.DIFFRACTED) | (lost != 0))[0]
        if drows.size:
            m = drows.size
            oflag = np.empty((m, K.NORD_MAX), dtype=np.int8)
            odir, ofield = np.empty((m, K.NORD_MAX, 3)), np.empty((m, K.NORD_MAX, 6))
            opow, oopl = np.empty((m, K.NORD_MAX)), np.empty((m, K.NORD_MAX))
            opath = np.empty((m, K.NORD_MAX), dtype=np.int64)
            ray_kernel("orders", drows, pos, direc, geo, best_t, best_k, n_med, power, opl, wi, path,
                       wavemod.PATH_MULTIPLIER, wavemod.PATH_MODULUS, SF, SI, SA, NTAB,
                       efield.view(np.float64) if polarized else np.zeros((1, 6)), polarized,
                       oflag, odir, opow, oopl, opath, ofield)
            gone = oflag == 2
            if prim is not None:
                gone &= prim[drows][:, None]
            if gone.any():
                r, j = np.nonzero(gone)
                i = drows[r]
                evanescent.append((ent[i], best_k[i], j, wl[i], opow[r, j]))
        if not fast:
            new_last = np.where(hit, best_k, last)
        if counting:
            next_refl, next_carried, turns = _turns(n_refl, carried, direc, new_dir, status, best_k, geo, tir, SI, SF)
        if fast:  # the segments of the bounce in one compiled pass: stopped, escaped, then met (record's order)
            if (record_segments is True and every_recorded and (not compact or prim is None)
                    and bool(best_k.min() >= 0) and bool(best_k.max() < S)):
                # every ray met a surface and every one is kept: the arrays as they are, no copy (a dense trace)
                record(None, True, pos, new_pos, best_k, bounce, status, rejected=wrong)
            elif record_segments:
                cols = bookkeeping.segments(
                    ent, ray_id, wl, gorder, pos, direc, best_t, best_k, new_pos, status, opl, n_med,
                    power, first_clip, clipping, S, efield.view(np.float64) if polarized else no_field,
                    polarized, recorded, record_segments == "chief", chief_keys, float(escape_length),
                    bounce, record_segments == "report", compact)
                if compact and cols[0].size > cols[9].size:
                    # The direct rays have full history. Ghosts need only the drawing columns.
                    direct = cols[9].size
                    ghost_segs.append(tuple(c[direct:] for c in cols[:9]))
                    cols = tuple(c[:direct] for c in cols[:9]) + cols[9:]
                if record_segments == "report" and cols[0].size:
                    want = reported(cols[0], cols[3], cols[4], cols[8])
                    cols = tuple(c[want] for c in cols[:14]) + ((cols[14][want] if polarized else cols[14]),)
                if cols[0].size:
                    segs.append(cols[:14] + ((cols[14].view(np.complex128),) if polarized else ()))
                    if record_paths:
                        keep_segment = recorded[ent]
                        # Same stable region order as kernels.segments.
                        rows = np.concatenate(tuple(np.flatnonzero(keep_segment & condition)
                                                    for condition in (best_k >= S, best_k < 0,
                                                                      (best_k >= 0) & (best_k < S))))
                        link(rows, wrong)
            if ghost_rows.size:
                ghost_chunk(ghost_rows)
            if seen_rows.size:
                seen_chunk(seen_rows, turns if counting else None)
        else:
            if not record_segments:
                pass
            elif all_hit:
                record(hit, True, pos, new_pos, best_k, bounce, status, rejected=wrong)
            else:
                record(hit, False, pos[hit], new_pos[hit], best_k[hit], bounce, status, rejected=wrong)
            if prim is not None:
                seen = (status == K.DETECTED) | (status == K.MONITORED)
                gs = seen & ~prim
                if gs.any():
                    ghost_chunk(gs)
                hit, all_hit, wrong, tir = hit & prim, False, wrong & prim, tir & prim
            if all_hit or hit.any():
                eh, kh = (ent, best_k) if all_hit else (ent[hit], best_k[hit])
                ph, sh = (power, status) if all_hit else (power[hit], status[hit])
                ring = sh == K.RING
                if ring.any():
                    count["stopped"] += by_entry(eh[ring], kh[ring])
                    weight["stopped"] += by_entry(eh[ring], kh[ring], ph[ring])
                    eh, kh, ph, sh = eh[~ring], kh[~ring], ph[~ring], sh[~ring]
                count["hits"] += by_entry(eh, kh)
                weight["hit"] += by_entry(eh, kh, ph)
                behind = sh == K.FROM_BEHIND
                if behind.any():
                    count["behind"] += by_entry(eh[behind], kh[behind])
                    weight["behind"] += by_entry(eh[behind], kh[behind], ph[behind])
                if wrong.any():
                    count["wrong"] += by_entry(ent[wrong], best_k[wrong])
                if tir.any():
                    tirs += np.bincount(ent[tir], minlength=E)
                seen = (status == K.DETECTED) | (status == K.MONITORED)
                if prim is not None:
                    seen &= prim
                if seen.any():
                    seen_chunk(seen, turns if counting else None)

        # The children: a split's or a ghost's (one per ray, from interact), then a phase surface's further orders
        # (from orders): each with its parent row, direction, power, optical path, path key, status and order slot.
        # Children too weak to trace (of no power, by default) are not made.
        if fast:  # in compiled passes: offspring finds them, regroup below builds the next bounce's rays
            o = (drows, oflag, odir, opow, oopl, opath, ofield) if drows.size else no_orders
            keep, n_keep, new_last, par, c_slot, c_src, c_path, made = bookkeeping.offspring(
                status, phased, best_k, last, S, ent, power, cmin, child_power, child_path, o[0], o[1], o[3], o[5])
            if neighboured and par.size:
                made = agree(made, par, c_path)
            if power_events is not None:
                primary = c_src < 0
                proposed = np.empty(par.size, dtype=np.float64)
                proposed[primary] = child_power[par[primary]]
                proposed[~primary] = o[3].reshape(-1)[c_src[~primary]]
                power_events.bounce(ent, ray_id, wl, gorder, status, best_k, last, power, new_pos, direc,
                                    keep, new_power, par, proposed, gorder[par]+(primary & (status[par] == K.GHOST)), made)
            settled = n_keep == n and not made.any()
        else:
            keep = (status == K.CONTINUES) | (status == K.MONITORED) | (status == K.SPLIT) | (status == K.GHOST)
            if phased:
                keep |= status == K.DIFFRACTED
            par = np.nonzero((status == K.SPLIT) | (status == K.GHOST))[0]
            c_dir, c_power, c_opl, c_path = child_dir[par], child_power[par], new_opl[par], child_path[par]
            c_status, c_slot = status[par], np.zeros(par.size, dtype=np.int64)
            if polarized:
                c_field = child_field[par]
            if drows.size:
                r, j = np.nonzero(oflag == 1)
                if r.size:
                    par = np.concatenate([par, drows[r]])
                    c_dir, c_power = np.concatenate([c_dir, odir[r, j]]), np.concatenate([c_power, opow[r, j]])
                    c_opl, c_path = np.concatenate([c_opl, oopl[r, j]]), np.concatenate([c_path, opath[r, j]])
                    c_status = np.concatenate([c_status, np.full(r.size, K.DIFFRACTED, dtype=c_status.dtype)])
                    c_slot = np.concatenate([c_slot, j])
                    if polarized:
                        c_field = np.concatenate([c_field, np.ascontiguousarray(ofield[r, j]).view(np.complex128)])
            if par.size or power_events is not None:
                made = c_power > cmin[ent[par]] * power[par]
                if neighboured:
                    made = agree(made, par, c_path)
                if power_events is not None:
                    power_events.bounce(ent, ray_id, wl, gorder, status, best_k, last, power, new_pos, direc,
                                        keep, new_power, par, c_power, gorder[par]+(c_status == K.GHOST), made)
                if not made.all():
                    par, c_dir, c_power, c_opl, c_path, c_status, c_slot = (
                        x[made] for x in (par, c_dir, c_power, c_opl, c_path, c_status, c_slot))
                    if polarized:
                        c_field = c_field[made]
            settled = par.size == 0 and bool(keep.all())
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
            if fast:
                state = bookkeeping.regroup(
                    keep, n_keep, par, c_slot, c_src, made, best_k, status, 1 << VIA_BITS, polarized, E,
                    new_pos, new_dir, new_power, new_opl, new_n, new_path, new_last,
                    new_field.view(np.float64) if polarized else no_field, wl, wi, n_med, ray_id, ent, via, gorder,
                    pcopy if polarized else no_copy, child_dir, child_power, child_path,
                    child_field.view(np.float64) if polarized else no_field, o[2], o[3], o[4], o[5], o[6])
                par, c_status, c_dir = state[16], state[17], state[1][n_keep:]
            else:
                order = np.lexsort((c_slot, par, best_k[par]))
                par, c_path, c_status = par[order], c_path[order], c_status[order]
                c_dir, c_power, c_opl = c_dir[order], c_power[order], c_opl[order]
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
                    n_phase = np.concatenate([n_phase[keep], n_phase[par] + np.where(
                        c_status == K.SPLIT, split_extra[geo[par], np.clip(best_k[par], 0, S - 1)], 0.0)])
                carried = np.concatenate([next_carried[keep], _carry(carried[par], direc[par], c_dir, bounced)])
            if pol_track:
                visited = np.concatenate([visited[keep], visited[par]])
            if fast:
                (pos, direc, wl, wi, power, opl, n_med, ray_id, path, ent, via, gorder, last, field_, copy_,
                 per_entry) = state[:16]
                if polarized:
                    efield, pcopy = field_.view(np.complex128), copy_
            else:
                pos = np.concatenate([new_pos[keep], new_pos[par]])
                direc = np.concatenate([new_dir[keep], c_dir])
                wl, wi = np.concatenate([wl[keep], wl[par]]), np.concatenate([wi[keep], wi[par]])
                power = np.concatenate([new_power[keep], c_power])
                opl = np.concatenate([new_opl[keep], c_opl])
                n_med = np.concatenate([new_n[keep], n_med[par]])
                ray_id = np.concatenate([ray_id[keep], ray_id[par]])
                path = np.concatenate([new_path[keep], c_path])
                ent = np.concatenate([ent[keep], ent[par]])
                born = c_status == K.GHOST
                via = np.concatenate([via[keep], np.where(born, ghost_via(gorder[par], via[par], best_k[par]),
                                                          via[par])])
                gorder = np.concatenate([gorder[keep], gorder[par] + born])
                last = np.concatenate([new_last[keep], new_last[par]])
                if polarized:
                    efield = np.concatenate([new_field[keep], c_field[order]])
                    pcopy = np.concatenate([pcopy[keep], pcopy[par]])
                per_entry = np.bincount(ent, minlength=E)
            over = per_entry > max_rays
            if over.any():  # ghost rays go first (the last ones past the limit); a trace whose light alone passes
                # the limit stops here. Either way the rays are dropped at the top of the next bounce.
                gh = gorder > 0
                light = np.bincount(ent[~gh], minlength=E) if ghosting else per_entry
                alive = np.ones(ent.size, dtype=np.bool_)
                for e in np.nonzero(over)[0].tolist():
                    if light[e] > max_rays:
                        notes[e].append(f"stopped: ray count exceeded max_rays={max_rays} after beam splitting")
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
                    if not any(note.startswith("ghost rays dropped:") for note in notes[e]):  # said once
                        notes[e].append(
                            f"ghost rays dropped: {int(light[e]):,} rays of light and {rows.size:,} ghost rays passed "
                            f"max_rays={max_rays:,}; {dropped.size:,} ghost rays were dropped and no more were made. "
                            "The ghosts here are incomplete, the light itself is not. Raise max_rays (above "
                            f"{int(per_entry[e]):,} at least) to trace them in full")
                    gmax[e] = 0  # no more ghost children in this trace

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

    seg_by: list[list[np.ndarray] | None] = [None] * E
    ghost_seg_by: list[list[np.ndarray] | None] = [None] * E
    link_names = ("id", "parent", "path", "wrong_medium")
    if segs or ghost_segs:
        # A column at a time, each bounce's pieces let go once joined (and the ghosts' split off a column at a time):
        # the segments are held about once, not two or three times over.
        by_col: list = [list(col) for col in zip(*segs, strict=True)]
        segs.clear()
        ghost_by_col: list = [list(col) for col in zip(*ghost_segs, strict=True)]
        ghost_segs.clear()
        seg_cols: list[np.ndarray] = []
        gcols: list[np.ndarray] = []
        for ci in range(max(len(by_col), len(ghost_by_col))):
            # Join both views of each shared column together to release its backing storage.
            for chunks, dest in ((by_col, seg_cols), (ghost_by_col, gcols)):
                if ci < len(chunks):
                    col, chunks[ci] = chunks[ci], None
                    dest.append(col[0] if len(col) == 1 else np.concatenate(col))
                    del col
        if record_paths:
            seg_cols.extend(columns(link_columns))
            link_columns.clear()
        if not compact and (ghostly := seg_cols[8] > 0).any():
            # Gather only published ghost columns. A full drawing can carry a million
            # ghosts but never uses their OPL, field or clipping history.
            selected = list(range(9))
            if record_power:
                selected.append(12)
            if record_paths:
                selected.extend((9, 11, 13, *range(len(seg_cols) - 4, len(seg_cols))))
                if not record_power:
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
            bounds = np.searchsorted(ordered, np.arange(E + 1))
            for e in range(E):
                sel = pick(order, bounds[e], bounds[e + 1])
                if bounds[e + 1] > bounds[e]:
                    ghost_seg_by[e] = [c[sel] for c in gcols[1:]]
        if seg_cols:
            order, ordered = grouped(seg_cols[0])
            bounds = np.searchsorted(ordered, np.arange(E + 1))
            for e in range(E):
                sel = pick(order, bounds[e], bounds[e + 1])
                seg_by[e] = [c[sel] for c in seg_cols[1:8] + seg_cols[9:]]

    def hits_of(chunks: list[tuple], extra: tuple[str, ...] = ()) -> list[dict]:
        """Detector hits gathered per bounce, by entry and detector, in their order; `extra` names the columns past
        the eighth ("via" is unpacked)."""
        out: list[dict] = [{} for _ in range(E)]
        if not chunks:
            return out
        cols = columns(chunks)
        order, ordered = grouped(cols[0] * S + cols[1])
        uniq, first = np.unique(ordered, return_index=True)
        for u, a, b in zip(uniq, first, [*first[1:], ordered.size]):
            e, k = divmod(int(u), S)
            sel = pick(order, a, b)
            r = cols[2][sel]
            surface = surfaces[entries[e][0]][k]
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
                if name == "optical_path" and not has_monitor[ent_geo[e]]:
                    continue
                if name == "via":
                    h[name] = unpack_via(cols[i][sel])
                elif name == "jones":
                    R = SF[ent_geo[e], k, K.R0:K.R0 + 9].reshape(3, 3)
                    h[name] = detector_jones(cols[i][sel] @ R, h["dir"])
                else:
                    h[name] = cols[i][sel].copy()
        return out

    lost_by: list[list[dict]] = [[] for _ in range(E)]
    if evanescent:
        lost_cols = columns(evanescent)
        keys = np.stack(lost_cols[:4], 1)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        rays, lost_power = np.bincount(inverse, minlength=len(uniq)), np.bincount(inverse, lost_cols[4], len(uniq))
        for (e, k, j, w), r, pw in zip(uniq.tolist(), rays.tolist(), lost_power.tolist()):
            e, k = int(e), int(k)
            lost_by[e].append({"surface": k, "order": float(SF[ent_geo[e], k, K.PH_M + int(j)]),
                               "wavelength_nm": float(w), "rays": int(r), "power": float(pw)})

    turned: tuple[str, ...] = ("reflections", "splitter_reflections", "frame", "foci")
    if counting and phasing:
        turned += ("splitter_phase",)
    polar = ("jones", "pol_copy") if polarized else ()
    optical = ("optical_path",) if monitors else ()
    hits_by = hits_of(seen_chunks, optical + (turned if counting else ()) + polar)
    ghost_hits_by = hits_of(ghost_chunks, ("order", "via") + polar)
    # Automatic polarization depends on the crossings recorded by the scene, just as for
    # irradiance. Narrow a beam request only afterwards, before assigning its beamlets.
    meets = [paths_meet(sc, hits_by[g]) if UNPOLARIZED_INTERFERENCE and not pol_scene[g] else {}
             for g, sc in enumerate(scenes)]
    if monitors:
        for e, (g, _) in enumerate(entries):
            for surface in surfaces[g]:
                direction = surface.monitor_selection
                if direction is None:
                    continue
                for packet in (hits_by[e], ghost_hits_by[e]):
                    hits = packet.get(surface.name)
                    if hits is None:
                        continue
                    keep_hit = hits["dir"][:, 2] > 0 if direction == "forward" else hits["dir"][:, 2] < 0
                    if keep_hit.any():
                        packet[surface.name] = {key: v[keep_hit] for key, v in hits.items()}
                    else:
                        del packet[surface.name]
    if polarized:  # the field's keys only where the scene is polarized
        for e, (g, _) in enumerate(entries):
            for hits in (*hits_by[e].values(), *ghost_hits_by[e].values()):
                if not pol_scene[g] or (selective and not hits["jones"].any()):
                    hits.pop("jones", None)
                    hits.pop("pol_copy", None)
    # The reflections are kept beside the hits (TraceResult.reflections), not among them.
    # Counting is decided for the whole batch; a scene keeps the block only as it would traced alone: where its own
    # field is traced, with splitter_phase only where its own splitters have one.
    def own_turns(e: int, hits: dict) -> dict:
        popped = {name: {k: h.pop(k) for k in turned} for name, h in hits.items()} if counting else {}
        g = entries[e][0]
        if not (launches[g] and waves[g]):
            return {}
        if counting and phasing and not split_extra[g].any():
            for block in popped.values():
                block.pop("splitter_phase", None)
        return popped

    turns_by = [own_turns(e, hits) for e, hits in enumerate(hits_by)]

    # The light that left each scene, by source and by the element it last met.
    escaped_by: list[tuple[float, list[dict]]] = [(0.0, []) for _ in range(E)]
    if escape_chunks:
        ecols = columns(escape_chunks)
        for e in np.unique(ecols[0]).tolist():
            g = entries[e][0]
            sel = ecols[0] == e
            ids, lasts, pw = ecols[1][sel], ecols[2][sel], ecols[3][sel]
            starts = np.array([chiefs[e][s.name] for s in scenes[g].sources], dtype=np.int64)
            src = np.searchsorted(starts, ids, side="right") - 1
            light = [{"source": scenes[g].sources[si].name, "element": surfaces[g][k].element if k >= 0 else None,
                      "rays": r_, "power": p_} for (si, k), r_, p_ in _grouped_sums(src, lasts, pw)]
            light.sort(key=lambda r: -r["power"])
            escaped_by[e] = (float(pw.sum()), light)

    events = power_events.split(E) if power_events is not None else None
    results: list[TraceResult] = []
    for g, sc in enumerate(scenes):
        e, ns = g, int(n_surf[g])  # entry g is scene g as such
        res = TraceResult(
            device="cpu", dtype="float64",
            rays_launched=sum(s.rays for s in sc.sources), chief_ray_ids=chiefs[e],
            # The segments are set below, in both branches.
            seg_start=None, seg_end=None, seg_ray=None, seg_surface=None, seg_wavelength_nm=None, seg_bounce=None,  # type: ignore[arg-type]
            seg_blocker=None, blocking=block, detector_hits=hits_by[e],  # type: ignore[arg-type]
            surface_hits=count["hits"][e, :ns].tolist(), surface_clipped=count["clipped"][e, :ns].tolist(),
            surface_wrong_medium=count["wrong"][e, :ns].tolist(), surface_stopped=count["stopped"][e, :ns].tolist(),
            surface_from_behind=count["behind"][e, :ns].tolist(), clipped_power=weight["clipped"][e, :ns].tolist(),
            stopped_power=weight["stopped"][e, :ns].tolist(), hit_power=weight["hit"][e, :ns].tolist(),
            from_behind_power=weight["behind"][e, :ns].tolist(), escaped=int(escaped[e]),
            surface_through=count["through"][e, :ns].tolist(), through_power=weight["through"][e, :ns].tolist(),
            escaped_power=escaped_by[e][0], escaped_light=escaped_by[e][1],
            total_internal_reflections=int(tirs[e]), stopped_at_bounce_limit=int(at_limit[e]), notes=notes[e],
            ghost_order=orders[g], ghost_hits=ghost_hits_by[e], reflections=turns_by[e], evanescent=lost_by[e],
            unpolarized_interference=meets[g], rays_traced=launch_counts[g], segment_recording=record_segments,
        )
        if events is not None:
            res.power_events = events[e]
            if res.power_events:
                targets = res.power_events["surface"]
                targets[targets >= S] -= S-ns
        if plane_tallies is not None:
            res.plane_power = np.ascontiguousarray(plane_tallies[e, :len(sc.sources), :, :orders[g]+1])
        if pol_track:
            res.polarizer_light = [{"surface": k, "met": float(weight["pol_met"][e, k]),
                                    "passed": float(weight["pol_passed"][e, k])}
                                   for k in np.nonzero(pbit[g] >= 0)[0].tolist()]
        ghost_seg = ghost_seg_by[e]
        if ghost_seg is not None:
            names: tuple[str, ...] = ("start", "end", "ray", "surface", "wavelength_nm", "bounce", "blocker", "order")
            if record_power:
                names += ("power",)
            if record_paths:
                names += ("status", "index", "clipped", *link_names)
                if not record_power:
                    names += ("power",)
            res.ghost_segments = dict(zip(names, (np.ascontiguousarray(x) for x in ghost_seg), strict=True))
        res.blockers = [{"element": b.owner, "role": b.role, "part": b.part, **({"piece": b.piece} if b.piece else {}),
                         "what": mechanics.describe(b),
                         "rays": int(body_rays[e, j]), "power": float(body_power[e, j]),
                         "chief_ray_of": chief_of[e].get(j, [])} for j, b in enumerate(bodies[g])]
        seg = seg_by[e]
        if record_paths:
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
            if pol_scene[g]:
                res.seg_field = np.ascontiguousarray(seg[12])
        for el in sc.elements:
            hits = res.detector_hits.get(el.name)
            if hits is not None and el.mode_field is not None:  # the fibre's mode at each hit's wavelength
                hits["mode_radius_mm"] = el.mode_field.diameter_mm(hits["wavelength_nm"]) / 2
        # trace_many replaces this scalar result with its polarization retrace. Keep the
        # path crossings and launch accounting, but only build beamlets for retained results.
        replaced = bool(meets[g]) and g not in follows and not selective
        if launches[g] and waves[g] and not replaced:
            roles = [i for i, (gg, role) in enumerate(entries) if gg == g and role]
            limits: dict[str, list[str]] = {}
            for entry, offset in zip(roles, ("position x", "position y", "direction x", "direction y"), strict=True):
                if at_limit[entry]:
                    limits.setdefault(f"max_bounces={max_bounces}", []).append(offset)
                for note in notes[entry]:  # neighbour traces carry no ghosts, so only a ray limit can stop them
                    limits.setdefault(note.removeprefix("stopped: "), []).append(offset)
            res.wave_neighbour_limited = bool(limits)
            for cause, offsets in limits.items():
                res.notes.append(f"Incomplete wave neighbour tracing ({', '.join(offsets)}): {cause}. "
                                 "The field may be missing beamlets. Raise the tracing limit.")
            launch_power, launch_opl = launch_state[g]
            for name, hits in res.detector_hits.items():
                wavemod.attach(hits, launches[g], sc.sources, chiefs[e], launch_power, launch_opl,
                               [hits_by[r].get(name) for r in roles], wavemod.DIFFERENTIAL, turns_by[e].get(name))
                pupil = focal_pupil(sc, name)
                if pupil is not None and not any(body["power"] > 0 for body in res.blockers):
                    res.detector_hits[name] = PupilHits(hits, pupil)
        res.launch_power = launch_state[g][0]
        results.append(res)
    return results
