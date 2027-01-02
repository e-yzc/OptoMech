"""Geometry shared by launch probes and all bounces in a trace batch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .. import mechanics
from .._native import native, workers
from ..scene import Scene, SceneError
from . import kernels as K


class CoincidentMonitor(SceneError):
    """A monitor and another surface meet a ray at the same distance."""


@dataclass(slots=True)
class TraceOptions:
    """Limits and history requested for one trace."""

    max_bounces: int
    max_rays: int
    escape_length: float
    record_segments: bool | str
    record_power: bool | str
    record_paths: bool
    cull: bool
    agree_children: bool


@dataclass(slots=True)
class Geometry:
    """Padded kernel tables and a nearest-hit query with reusable scratch storage."""

    surfaces: list
    bodies: list
    holes: list
    n_surf: np.ndarray
    SF: np.ndarray
    SI: np.ndarray
    SA: np.ndarray
    SP: np.ndarray
    BF: np.ndarray
    SS: np.ndarray
    XF: np.ndarray
    XI: np.ndarray
    XO: np.ndarray
    has_monitor: np.ndarray
    pbit: np.ndarray
    S: int
    B: int
    threads: int
    monitors: bool
    phased: bool
    has_prisms: bool
    nearest: Callable


EPS = 1e-9


def pack_batch(scenes: list[Scene], follows, block, stream, index_enabled, clip_bytes, cull) -> Geometry:
    G = len(scenes)
    surfaces = [sc.traced_surfaces for sc in scenes]
    bodies: list[list] = [[] for _ in scenes]
    for g, sc in enumerate(scenes):
        if block and g not in follows:
            bodies[g] = stream.bodies if stream else mechanics.blockers(sc)
    for g, lead in follows.items():
        surfaces[g], bodies[g] = surfaces[lead], bodies[lead]
    n_surf = np.array([len(x) for x in surfaces], dtype=np.int64)
    n_body = np.array([len(x) for x in bodies], dtype=np.int64)
    packed: list = [None] * G
    for g in range(G):
        if g not in follows:
            packed[g] = stream.packed if stream else K.pack_geometry(surfaces[g], bodies[g])
    for g, lead in follows.items():
        packed[g] = packed[lead]
    SF, SI, SA, SP, BF, SS = (K.stack([p[i] for p in packed]) for i in range(6))
    S, B = SF.shape[1], BF.shape[1]  # padded counts: body j of any scene is object S + j
    # Each scene's spatial index (none for a small scene), stacked as the rest; padding rows are never visited.
    index = ([stream.index] if stream else [K.pack_index(p[0], p[4]) for p in packed]) if index_enabled else []
    n_nodes = np.array([x[0].shape[0] for x in index] if index_enabled else [0] * G, dtype=np.int64)
    XF, XI, XO = ((K.stack([x[i] for x in index]) for i in range(3)) if index_enabled else
                  (np.zeros((G, 0, K.NX)), np.zeros((G, 0, K.NXI), dtype=np.int64), np.zeros((G, 0), dtype=np.int64)))
    threads = workers()
    scratch = np.empty((threads, max(S, 1)))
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
    # piece is reduced at once to what the trace keeps of it (native.clip_reduce: per entry and surface tallies, each
    # row's first surface passed just outside of). Neither the matrix (400 MB at 400 000 rays and 1 000 surfaces) nor
    # its events (up to rays x surfaces of them, 16 bytes each, where rays pass just outside many apertures) is held.
    # One word per ray avoids scanning all flags for unclipped rays. Keep the
    # dense representation for smaller rows, wider scenes and older extensions.
    masked = 8 <= S <= 64 and hasattr(native, "nearest_mask")
    search = native.nearest_mask if masked else native.nearest
    reduce_clips = native.clip_reduce_mask if masked else native.clip_reduce
    chunk = max(1, clip_bytes // (8 if masked else max(S, 1)))
    clip_buf = np.empty(0, dtype=np.uint64) if masked else np.empty((0, S), dtype=np.bool_)
    solid_ = np.full((1, 1), -1, dtype=np.int64) if solid is None else solid

    def nearest(pos, direc, geo, bodies_too=True, clip=None, E=0):
        """best_t, best_k and, with clip = (ent, gorder, power), the clipping of the light itself: per entry and surface
        the rays and power passing just outside its aperture, each row's first such surface (-1 none) and the count of
        such events (native.clip_reduce)."""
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
                clip_buf = np.empty((b - a, *clip_buf.shape[1:]), dtype=clip_buf.dtype)
            buf = clip_buf[:b - a]
            search(pos[a:b], direc[a:b], geo[a:b], n_surf, nb_, EPS, cull, SF, SI, SA, SP, BF, XF, XI, XO,
                   n_nodes, scratch, best_t[a:b], best_k[a:b], buf, hit_scratch, coincident,
                   clip[1][a:b] if clip is not None else np.empty(0, dtype=np.int64), threads)
            if monitors and coincident[:b - a].max() >= 0:
                row = int(np.argmax(coincident[:b - a] >= 0))
                g = int(geo[a + row])
                k, other = int(best_k[a + row]), int(coincident[row])
                if k >= S or surfaces[g][k].kind != "monitor":
                    k, other = other, k
                what = repr(surfaces[g][other].name) if other < S else mechanics.describe(bodies[g][other - S])
                raise CoincidentMonitor(
                    f"Monitor '{surfaces[g][k].name}' and {what} have coincident hits within "
                    f"{EPS:g} mm along a ray. Move the monitor slightly before or after the surface.")
            if clip is not None and S:
                kept += reduce_clips(buf, a, clip[0], clip[1], clip[2], geo, best_k, solid is not None, solid_,
                                     n_clip, w_clip, first)
        if clip is None:
            return best_t, best_k, None
        return best_t, best_k, (n_clip, w_clip, first, kept)
    # Annulus apertures (irises, mirrors with a hole): (scene, surface, origin, frame rows, hole radius). The light
    # through a hole meets nothing there, so it is counted here (NumPy, per bounce), not in the kernels.
    holes = [(g, k, np.array(sf_.origin, dtype=np.float64), np.array(sf_.frame, dtype=np.float64),
              float(sf_.aperture.hole_radius))
             for g, surfs in enumerate(surfaces) if g not in follows for k, sf_ in enumerate(surfs)
             if sf_.aperture is not None and sf_.aperture.shape == "annulus"]
    # Phase surfaces (gratings, phase plates): their further orders are children (native.orders), and the orders that
    # do not propagate are gathered (entry, surface, which traced order j, wavelength, the power it would have carried).
    phased = bool(np.isin(SI[:, :, K.I_KIND], (K.KIND["phase"], K.KIND["phase_mirror"])).any())
    # Polarizers: the power of the light that meets each for the first time along its ray (forward light; what comes
    # back through it, as into an isolator's input polarizer, has met it before) and the power of that light it
    # passes. pbit[g, k]: the bit of polarizer k of scene g in each ray's `visited` mask (-1: not a polarizer, or past
    # the 63rd of a scene).
    pbit = np.full((G, max(S, 1)), -1, dtype=np.int64)
    for g, surfs in enumerate(surfaces):
        ks = [k for k, s in enumerate(surfs) if s.kind == "polarizer"][:63]
        pbit[g, ks] = np.arange(len(ks))
    has_prisms = solid is not None
    return Geometry(surfaces, bodies, holes, n_surf, SF, SI, SA, SP, BF, SS, XF, XI, XO, has_monitor, pbit, S, B,
                    threads, monitors, phased, has_prisms, nearest)
