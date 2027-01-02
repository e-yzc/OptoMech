"""Paraxial foci, chief paths and blocked margins for schematic drawings."""

from __future__ import annotations

import math
from functools import cache
from typing import NamedTuple

import numpy as np

from ...engine import kernels as K
from ...engine.trace import TraceResult
from ...parts import materials
from ...scene import Element, Scene
from .ray_details import _segment_fates


def _index(material: str | float, wavelength_nm: float) -> float:
    if isinstance(material, (int, float)):
        return float(material)
    return 1.0 if material == "air" else float(materials.refractive_index(material, wavelength_nm / 1000.0))


def focal_offsets(el: Element, wavelength_nm: float) -> tuple[float, float] | None:
    """Front and rear paraxial foci in air, signed distances from the placed lens center."""
    if el.type == "ideal_lens":
        f = el.surfaces[0].focal_length
        return -f, f
    if el.type != "lens" or not el.face_z:
        return None
    # Neither a line focus nor two different meridional foci are a point.
    if any(s.cylinder or s.curvature_y is not None or s.kind != "refract" for s in el.surfaces):
        return None
    from ...parts.generic import focal_lengths

    radii = [1 / s.curvature if s.curvature else math.inf for s in el.surfaces]
    gaps = [b-a for a, b in zip(el.face_z, el.face_z[1:])]
    indices = [_index(s.material_after, wavelength_nm) for s in el.surfaces[:-1]]
    try:
        _, rear = focal_lengths(radii, gaps, indices)
        _, front = focal_lengths([-r for r in reversed(radii)], gaps[::-1], indices[::-1])
    except ZeroDivisionError:  # afocal
        return None
    return el.face_z[0] - front, el.face_z[-1] + rear


def _marginal_start(src) -> tuple[float, float]:
    """A source's marginal ray at its position, as height (mm) and slope across its axis: a Gaussian's at its 1/e^2
    far-field angle from its waist, a point source's at its half-angle, a collimated beam's at its radius."""
    if src.type == "gaussian" and src.waist_diameter > 0:
        theta = src.wavelength_nm * 1e-6 / (np.pi * src.waist_diameter / 2)
        return -theta * src.waist_position, theta  # a waist ahead of it (positive): converging toward it
    if src.half_angle_deg > 0:
        return 0.0, math.tan(math.radians(src.half_angle_deg))
    return src.diameter / 2, 0.0


def _block_label(res: TraceResult, segment: int) -> dict:
    j = int(res.seg_blocker[segment])
    blocker = res.blockers[j] if 0 <= j < len(res.blockers) else {}
    return {key: blocker.get(key) for key in ("element", "role", "part")}


def _blocked_margins(res: TraceResult, chief: int, end: int, path: np.ndarray, rows: list[list[float]],
                     first: int, fates: list[list[str]] | None, blocks: dict[int, dict] | None) -> None:
    """Use traced launches nearest the schematic margins when hardware stops the chief or an edge.

    Match the optical path up to the obstruction, so rays cut off by an earlier mount
    cannot stand in for the transmitted beam. Never select by detector success: either
    margin may itself be stopped. Keep the first-order diagram for ambiguous branches.
    """
    if len(rows) - first != 3 * len(path) or not np.array_equal(res.seg_bounce[path], np.arange(len(path))):
        return
    within = (res.seg_ray >= chief) & (res.seg_ray < end)
    chief_blocked = res.seg_status[path[-1]] == K.BLOCKED
    launch = np.flatnonzero(within & (res.seg_bounce == 0))
    # Compare transverse launch position for parallel beams, direction for point sources.
    axis = res.seg_end[path[0]] - res.seg_start[path[0]]
    across = np.array([-axis[1], axis[0], 0.])
    if not np.any(across):
        across[0] = 1
    across /= np.linalg.norm(across)
    starts = res.seg_start[launch]
    ends = res.seg_end[launch]
    origin = res.seg_start[path[0]]
    side = (starts - origin) @ across
    point_launch = np.ptp(side) < 1e-9
    if point_launch:
        side = (ends - starts) @ across
    # A blocked chief defines the last common segment. With a clear chief the
    # edge may stop anywhere, even before the first optic.
    if chief_blocked:
        reached = res.seg_ray[within & (res.seg_bounce == len(path) - 1)]
        side[~np.isin(res.seg_ray[launch], reached)] = 0
    margins: dict[int, np.ndarray] = {}
    for offset, sign in ((1, 1), (2, -1)):
        candidates = np.flatnonzero(sign * side > 1e-9)
        if not len(candidates):
            continue
        target = rows[first + offset]
        if point_launch:
            direction = ends[candidates] - starts[candidates]
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
            aim = np.subtract(target[3:6], origin)
            distance = np.linalg.norm(direction - aim / max(np.linalg.norm(aim), 1e-12), axis=1)
        else:
            distance = np.linalg.norm(starts[candidates] - target[:3], axis=1)
        ray = res.seg_ray[launch[candidates[distance.argmin()]]]
        ids = np.flatnonzero(res.seg_ray == ray)
        ids = ids[np.argsort(res.seg_bounce[ids])]
        if not chief_blocked and (len(ids) > len(path) or res.seg_status[ids[-1]] != K.BLOCKED):
            continue  # keep the first-order geometry for unaffected margins
        prefix = min(len(path), len(ids)) - 1
        if (not np.array_equal(res.seg_bounce[ids], np.arange(len(ids)))
                or not np.array_equal(res.seg_surface[ids[:prefix]], res.seg_surface[path[:prefix]])):
            continue
        margins[offset] = ids
    if not margins or (chief_blocked and len(margins) < 2):
        return
    # Rebuild only this source's triplets. A shorter margin leaves no phantom
    # segments after the stop, and later sources keep correct marker indices.
    original = rows[first:]
    del rows[first:]
    if fates is not None:
        original_fates = fates[first:]
        del fates[first:]
    outcomes = {offset: _segment_fates(res, ids) for offset, ids in margins.items()}
    shared_stop = chief_blocked and all(res.seg_blocker[ids[-1]] == res.seg_blocker[path[-1]]
                                        for ids in margins.values())
    for bounce in range(max(len(path), *(len(ids) for ids in margins.values()))):
        for offset in range(3):
            if offset not in margins:
                if bounce < len(path):
                    i = 3 * bounce + offset
                    rows.append(original[i])
                    if fates is not None:
                        fates.append(original_fates[i])
                continue
            ids = margins[offset]
            if bounce < len(ids):
                k = ids[bounce]
                if blocks is not None and not shared_stop and res.seg_status[k] == K.BLOCKED:
                    blocks[len(rows)] = _block_label(res, k)
                rows.append([*res.seg_start[k].tolist(), *res.seg_end[k].tolist(), *original[0][6:8], 1])
                if fates is not None:
                    fates.append(outcomes[offset][bounce])


class _ChiefStep(NamedTuple):
    row: int
    start: np.ndarray
    end: np.ndarray
    surface: int
    outcome: list[str]
    length: float
    direction: np.ndarray
    across: np.ndarray
    normal: np.ndarray


def _chief_steps(res: TraceResult, path: np.ndarray, surfaces) -> dict[int, list[_ChiefStep]]:
    """Prepare each chief segment once for both aperture sizing and drawing."""
    steps = res.seg_end[path] - res.seg_start[path]
    lengths = np.sqrt(np.vecdot(steps, steps))
    directions = steps / np.where(lengths > 0, lengths, 1)[:, None]
    directions[lengths == 0] = (1, 0, 0)
    across = np.cross((0., 0., 1.), directions)
    widths = np.sqrt(np.vecdot(across, across))
    across /= np.where(widths > 1e-9, widths, 1)[:, None]
    across[widths <= 1e-9] = (1, 0, 0)
    by_bounce: dict[int, list[_ChiefStep]] = {}
    for j, (k, outcome) in enumerate(zip(path, _segment_fates(res, path), strict=True)):
        surf = int(res.seg_surface[k])
        normal = np.asarray(surfaces[surf].frame[2], dtype=np.float64) if surf >= 0 else directions[j]
        step = _ChiefStep(int(k), res.seg_start[k], res.seg_end[k], surf, outcome, float(lengths[j]),
                          directions[j], across[j], normal)
        by_bounce.setdefault(int(res.seg_bounce[k]), []).append(step)
    return by_bounce


def schematic_rays(scene: Scene, res: TraceResult, stops: dict[str, str] | None = None,
                   fates: list[list[str]] | None = None,
                   blocks: dict[int, dict] | None = None) -> list[list[float]]:
    """What the schematic draws for each source: its chief ray's traced path (every branch it splits into) and two
    marginal rays carried along it in first-order optics, as a ray diagram draws a beam. Per row: start (3), end (3),
    wavelength (nm), source index, 0 for the chief or 1 for a marginal ray.

    The marginal ray is a height h and slope u across the chief, in the table plane (along z x the chief's way):
    h grows by u L over a segment; a refracting face of curvature c (signed along the way the light goes) between
    indices n1 and n2 makes n2 u' = n1 u - h (n2 - n1) c; an ideal lens u' = u - h / f; a mirror or a cube's
    reflection turns the ray physically about the surface normal, so a fold flips its side as a mirror does. Its
    start (`_marginal_start`) is scaled down so that it passes every aperture on the way, and a detector ends it;
    the element whose aperture does the limiting, the beam's stop, goes in `stops` by source name.
    If hardware stops the chief or an edge, use matching traced margins when available (see _blocked_margins). A curved mirror
    adds u' = u - 2 h c (its paraxial power, also off axis) and a grating's order carries the beam unchanged; phase
    plates and apertures off the chief are taken as flat or absent: the rays are for looking at, not for measuring."""
    surfaces = scene.traced_surfaces
    rows: list[list[float]] = []
    index = cache(_index)
    # Only sources with a hardware stop need to search their beam for traced margins.
    blocked: dict[int, int] = {}
    if res.blockers:
        chiefs = sorted(res.chief_ray_ids.values())
        stopped = res.seg_ray[res.seg_status == K.BLOCKED]
        for i in np.unique(np.searchsorted(chiefs, stopped, side="right")):
            if i:
                blocked[chiefs[i - 1]] = chiefs[i] if i < len(chiefs) else np.iinfo(np.int64).max

    for si, src in enumerate(scene.sources):
        chief = res.chief_ray_ids.get(src.name)
        if chief is None:
            continue
        m = np.nonzero(res.seg_ray == chief)[0]
        key = np.concatenate([res.seg_bounce[m, None], res.seg_start[m], res.seg_end[m]], 1)
        m = m[np.sort(np.unique(np.round(key, 9), axis=0, return_index=True)[1])]  # an s and p pair drawn once
        by_bounce = _chief_steps(res, m, surfaces)
        children = {step.row: [child for child in by_bounce.get(bounce + 1, [])
                                 if np.linalg.norm(child.start - step.end) < 1e-6]
                    for bounce, steps in by_bounce.items() for step in steps}
        wl = src.wavelength_nm

        def walk(h0, u0, emit):
            """Carry the marginal ray (h0, u0) along every branch, with the points where its two copies (+ and -)
            start; emit(segment, its starts, h, u) gives where they end, which the next segment starts
            from. Returns the largest ratio of |h| to an aperture it met."""
            worst, stop = 0.0, None
            stack = [(t, h0, u0, None) for t in by_bounce.get(0, [])]
            seen = 0
            while stack and seen < 10000:
                seen += 1
                seg, h, u, starts = stack.pop()
                surf, L, d, a, normal = seg.surface, seg.length, seg.direction, seg.across, seg.normal
                ends = emit(seg, starts, h, u)
                h_end = h + u * L
                if surf < 0:
                    continue
                S = surfaces[surf]
                if S.aperture_radius > 0 and S.kind in ("refract", "mirror", "split", "ideal"):
                    if abs(h_end) / S.aperture_radius > worst:
                        worst, stop = abs(h_end) / S.aperture_radius, S.element
                if S.kind in ("detector", "absorber"):
                    continue
                for child in children[seg.row]:
                    d2, a2 = (child.direction, child.across) if child.length > 0 else (d, a)
                    # Ghost rays are stored separately. A strongly bent refracted chief ray is still the
                    # beam. Only total internal reflection reverses its side of a refracting face.
                    tir = S.kind == "refract" and float(d @ normal) * float(d2 @ normal) < 0
                    if tir or (S.kind in ("mirror", "split", "pbs", "phase_mirror") and float(d2 @ d) < 0.999):
                        v = d + u * a  # the marginal ray's way and its side, reflected about the surface normal
                        v = v - 2 * (v @ normal) * normal
                        side = a - 2 * (a @ normal) * normal
                        h2 = h_end * float(side @ a2)
                        u2 = float(v @ a2) / max(float(v @ d2), 1e-9)
                        if abs(float(d2 @ (d - 2 * (d @ normal) * normal))) < 0.999999:
                            # a grating's order leaves off the mirror direction: the beam goes with it
                            turn = 1.0 if float(side @ a2) >= 0 else -1.0
                            h2, u2 = h_end * turn, u * turn
                        elif S.kind == "mirror" and S.curvature:  # a concave mirror focuses at R / 2
                            u2 -= 2 * h2 * S.curvature * (1.0 if float(d @ normal) < 0 else -1.0)
                        stack.append((child, h2, u2, ends))
                    else:
                        u2 = u
                        sign = float(a @ a2)
                        if S.kind == "refract":
                            forward = float(d @ normal) >= 0
                            n1 = index(S.material_before if forward else S.material_after, wl)
                            n2i = index(S.material_after if forward else S.material_before, wl)
                            c = S.curvature if forward else -S.curvature
                            u2 = (n1 * u - h_end * (n2i - n1) * c) / n2i
                            if not c and abs(d @ normal) > 1e-9 and abs(d2 @ normal) > 1e-9:
                                # Projection onto the face, then across the outgoing ray. The first-order
                                # angular change follows by differentiating Snell's law on the same plane.
                                sign = float((a - d * (a @ normal) / (d @ normal)) @ a2)
                                u2 *= float((a - normal * (a @ d2) / (d2 @ normal)) @ a2)
                                stack.append((child, h_end * sign, u2, ends))
                                continue
                        elif S.kind == "ideal" and S.focal_length:
                            u2 = u - h_end / S.focal_length
                        stack.append((child, h_end * sign, u2 * sign, ends if sign > 0 else ends[::-1]))
            return worst, stop

        h0, u0 = _marginal_start(src)
        worst, stop = walk(h0, u0, lambda *args: (None, None))
        if worst > 1:  # the stop: the beam that passes every aperture on the way
            h0, u0 = h0 / worst, u0 / worst
            if stops is not None and stop is not None:
                stops[src.name] = stop

        def emit(seg, starts, h, u):
            k, start, end, _, outcome, L, d, a, normal = seg
            if blocks is not None and res.seg_status[k] == K.BLOCKED:
                # Index the actual chief endpoint even if the physical view subsamples this launch away.
                blocks[len(rows)] = _block_label(res, k)
            if fates is not None:
                fates.extend([outcome] * 3)  # chief ray and its two schematic margins
            rows.append([*start.tolist(), *end.tolist(), wl, si, 0])
            ends = []
            for k, sgn in enumerate((1, -1)):
                p0 = starts[k] if starts and starts[k] is not None else start + sgn * h * a
                way = d + sgn * u * a
                hit = float(way @ normal)
                # where it crosses the plane of the surface it ends on (a tilted mirror: not beside the chief's end)
                p1 = p0 + way * float((end - p0) @ normal) / hit if abs(hit) > 1e-6 else end + sgn * (h + u * L) * a
                delta = p1 - end
                distance = math.sqrt(delta @ delta)
                if not math.isfinite(distance) or distance > 10 * (abs(h) + abs(u) * L) + 1:
                    p1 = end + sgn * (h + u * L) * a
                rows.append([*p0.tolist(), *p1.tolist(), wl, si, 1])
                ends.append(p1)
            return ends

        first = len(rows)
        walk(h0, u0, emit)
        if m.size and chief in blocked:
            _blocked_margins(res, chief, blocked[chief], m, rows, first, fates, blocks)
    return [[round(v, 4) for v in r[:6]] + [r[6], int(r[7]), int(r[8])] for r in rows]
