"""What the 3D inspector draws and inspects, built from a trace: the payload of /api/scene (`build_payload`), one
ray's path (`ray_path`, /api/ray), one ray's ghost segments (`ghost_path`, /api/ghosts), and the pieces they are made
of: drawn bodies and lens meshes, catalog record summaries, traced surface rows, and each ray's fate (`ray_status`,
from the segment columns the tracer recorded).

Pure functions of a Scene and its TraceResult: no HTTP, no files written. `view/server.py` serves them and re-exports every
name here.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict
from functools import cache
from typing import Any, NamedTuple

import numpy as np

from .. import mechanics, wave
from ..analysis import report as analysis
from ..analysis.report import collision_check, summarize
from ..engine import kernels as K
from ..engine.trace import TraceResult
from ..parts import catalog, materials, vendor
from ..scene import POLARIZING_KINDS, Element, Scene, SceneError, surface_sag, surface_sag_xy
from ..scene.articulation import adjustment_limits
from .editing import editable_defaults

# Use the CAD defaults for the glass. A monitor has no physical body.
_BODY = {**mechanics._THIN, "mirror": mechanics._MIRROR_THICKNESS, "monitor": 0.3}


def _span(el: Element) -> tuple[float, float]:
    """Where the drawn body of a single-surface element lies along its axis, (z0, z1) from its face: light meets a
    detector, a block, a filter, a polarizer, a waveplate or a transmitting grating or phase plate travelling along +z,
    so their body lies at +z; a mirror's (and a reflecting grating's) lies against the axis; a Faraday rotator's
    housing is centred on its plane (`mechanics.CENTRED`). A plate, a mirror or a housing is as thick as its record
    or the element itself says (`mechanics.optic_thickness`, as the collision box and the CAD body take it), else
    `_BODY`."""
    if el.cube_side is not None:  # the diagonal coating alone, the glass is drawn separately
        return 0.0, 0.0
    if el.type in ("filter", "beamsplitter") and el.edge is not None and el.edge.edge_span is not None:
        return el.edge.edge_span  # signed axial thickness at the centre, even on a wedge
    t = _BODY[el.type]
    if el.type in ("mirror", "beamsplitter", *mechanics.PLATES, *mechanics.CENTRED):
        t = float(mechanics.optic_thickness(el, t))
    elif el.type == "block" or (el.type == "detector" and el.surfaces[0].aperture is None):
        t = mechanics.body_depth(el, catalog.load_part(el.part)["mechanical"] if el.part else {})
    if el.type in mechanics.CENTRED:
        return -t / 2, t / 2
    ahead = el.type in ("detector", "monitor", "block", "filter", *mechanics.POLARIZATION_BODIES) or (
        el.type in ("grating", "phase_plate") and not mechanics.reflecting_plate(el))
    return (0.0, t) if ahead else (-t, 0.0)


def _depth(el: Element) -> float:
    """The drawn body depth from the face along the axis, signed: negative on the side against the axis. A body centred
    on its plane (a Faraday rotator) has no one side: its depth is its far end, and `_span` gives both."""
    z0, z1 = _span(el)
    return z0 if z1 == 0 else z1


def _profile(el: Element, steps: int = 24) -> list[list[float]]:
    """Closed (radius, height along the axis) outline, relative to the element position."""
    a = el.outer_radius
    radii = [a * i / steps for i in range(steps + 1)]
    if el.type == "lens":
        s1, s2 = el.surfaces[0], el.surfaces[-1]
        half = math.dist(s1.origin, s2.origin) / 2
        front = [[r, -half + surface_sag(s1, r)] for r in radii]
        back = [[r, half + surface_sag(s2, r)] for r in reversed(radii)]
        return front + back
    s = el.surfaces[0]
    z0, z1 = _span(el)
    if z0 < 0 < z1:  # a body about its plane: a flat-ended cylinder from z0 to z1
        return [[0.0, z0], [a, z0], [a, z1], [0.0, z1]]
    face = [[r, surface_sag(s, r)] for r in radii]
    depth = _depth(el)
    return face + [[a, depth], [0.0, depth]]


def _lens_mesh(el: Element, rings: int = 12, steps: int = 64) -> dict | None:
    """A lens that is not a solid of revolution (a cylindrical, toroidal or rectangular one) as triangles: its two
    faces over its outline and the side wall between them, in the lens's local x, y, z relative to its position. None
    for a round lens of spheres, conics and aspheres, which is drawn by turning its profile."""
    s1, s2 = el.surfaces[0], el.surfaces[-1]
    ap = s1.aperture
    if not (s1.cylinder or s2.cylinder) and s1.curvature_y is None and s2.curvature_y is None and ap is None:
        return None
    if ap is None:
        a = el.outer_radius  # include the glass beyond the clear aperture, as in CAD
        edge = [(a * math.cos(2 * math.pi * j / steps), a * math.sin(2 * math.pi * j / steps)) for j in range(steps)]
    else:  # each side of the rectangle in steps / 4 pieces, so a curved face bends along it
        corners, n = ap.outline(), steps // 4
        edge = [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n)
                for p, q in zip(corners, corners[1:] + corners[:1]) for i in range(n)]
    half = math.dist(s1.origin, s2.origin) / 2
    points: list[float] = []
    index: list[int] = []

    def face(s, z0):  # rings scaled from the centre out to the outline; the centre first
        start = len(points) // 3
        points.extend([0.0, 0.0, z0 + surface_sag_xy(s, 0.0, 0.0)])
        for i in range(1, rings + 1):
            for x, y in edge:
                u, v = x * i / rings, y * i / rings
                points.extend([u, v, z0 + surface_sag_xy(s, u, v)])
        return start

    m = len(edge)
    for s, z0, flip in ((s1, -half, True), (s2, half, False)):
        c = face(s, z0)
        for j in range(m):
            k = (j + 1) % m
            tri = [c, c + 1 + j, c + 1 + k]
            index.extend(tri[::-1] if flip else tri)
            for i in range(rings - 1):
                a0, b0 = c + 1 + i * m, c + 1 + (i + 1) * m
                quad = [a0 + j, b0 + j, b0 + k, a0 + j, b0 + k, a0 + k]
                index.extend(quad[::-1] if flip else quad)
    front, back = 1 + (rings - 1) * m, len(points) // 3 - m  # the outer rings of the two faces
    for j in range(m):
        k = (j + 1) % m
        index.extend([front + j, back + j, back + k, front + j, back + k, front + k])
    return {"positions": [round(v, 5) for v in points], "index": index}


def _wedge_mesh(el: Element, steps: int = 72) -> dict | None:
    """A round plate cut by two planes in the front frame. Its rim stays cylindrical.

    The first fan is the coating at z = 0. Keep the rim's vertices separate from the two
    caps so the viewer smooths around the cylinder without rounding the polished edges.
    """
    if el.type not in ("filter", "beamsplitter") or el.edge is None or el.edge.edge_slope == (0.0, 0.0):
        return None
    sx, sy = el.edge.edge_slope
    depth = _depth(el)
    radius = el.outer_radius
    rim = [(radius * math.cos(math.tau * i / steps), radius * math.sin(math.tau * i / steps))
           for i in range(steps)]
    front = [(x, y, 0.0) for x, y in rim]
    rear = [(x, y, depth + sx * x + sy * y) for x, y in rim]
    points = [(0.0, 0.0, 0.0), *front, (0.0, 0.0, depth), *rear, *front, *rear]
    index: list[int] = []
    for center, clockwise in ((0, depth > 0), (steps + 1, depth < 0)):
        for i in range(steps):
            a, b = center + 1 + i, center + 1 + (i + 1) % steps
            index.extend((center, b, a) if clockwise else (center, a, b))
    lo = 2 * (steps + 1)
    hi = lo + steps
    if depth < 0:
        lo, hi = hi, lo
    for i in range(steps):
        j = (i + 1) % steps
        index.extend((lo + i, lo + j, hi + j, lo + i, hi + j, hi + i))
    return {"positions": [v for p in points for v in p], "index": index, "coating_count": 3 * steps}


def _prism_mesh(el: Element) -> dict:
    """A prism as triangles: its two ends (fans from the first corner; the outline is convex) and its sides, in the
    local x, y, z of its first surface (the frame the page draws an element in) relative to its position."""
    from ..scene import prism_corners

    corners = prism_corners(el)
    n = len(corners) // 2  # the top end, then the bottom end, corner for corner
    frame, pos = el.surfaces[0].frame, el.position
    points = [round(sum((p[i] - pos[i]) * row[i] for i in range(3)), 5) for p in corners for row in frame]
    index: list[int] = []
    for j in range(1, n - 1):
        index += [0, j, j + 1, n, n + j + 1, n + j]
    for j in range(n):
        k = (j + 1) % n
        index += [j, n + j, n + k, j, n + k, k]
    return {"positions": points, "index": index}


def _clean(x):
    """JSON-safe copy of catalog and scene data: dates as text, infinities as the strings 'inf' and '-inf'."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else ("inf" if v > 0 else "-inf" if v < 0 else None)
    return str(x)


def clean_drawing(drawing: dict) -> dict:
    """JSON-safe preview, sharing native lists from ray_payload instead of copying every segment.

    Info columns come from integer arrays via tolist(), branches are strings or None, and
    fates contain only strings. Coordinates can still need the normal non-finite conversion.
    """
    out = {}
    for key, value in drawing.items():
        if key in ("seg_info", "ghost_info", "seg_branch", "seg_fates", "schematic_fates"):
            out[key] = value
        elif key in ("segments", "ghost_segments") and all(
            type(v) is float and math.isfinite(v) for row in value for v in row
        ):
            out[key] = value
        else:
            out[str(key)] = _clean(value)
    return out


def _radius(c: float):
    return "inf" if c == 0 else round(1.0 / c, 5)


def _record_file(r: dict) -> str | None:
    """Where a record lives, by the catalog's naming (a '/' in the part number is '_'), without reading the catalog
    again."""
    path = catalog.CATALOG_DIR / str(r["vendor"]).lower() / (str(r["part_number"]).replace("/", "_") + ".yaml")
    return str(path) if path.exists() else None


def record_summary(part_number: str | None) -> dict | None:
    """What the inspector shows of a catalog record: vendor, what it is, its optical numbers, price and source."""
    if not part_number:
        return None
    try:
        r = catalog.load_part(part_number)
    except catalog.CatalogError as e:
        return {"part_number": part_number, "error": str(e)}
    opt, mech, nominal = r.get("optical") or {}, r.get("mechanical") or {}, r.get("nominal") or {}
    src, commercial = r.get("source") or {}, r.get("commercial") or {}
    return _clean({
        "part_number": r["part_number"], "vendor": r["vendor"], "kind": r["kind"], "description": r.get("description"),
        "focal_length_mm": nominal.get("efl", opt.get("focal_length")), "nominal": nominal or None,
        "coating": opt.get("coating"), "band_nm": opt.get("wavelength_range_nm"),
        "optical": {k: v for k, v in opt.items() if k not in ("coating", "wavelength_range_nm")} or None,
        "mechanical": {k: v for k, v in mech.items() if k != "step"} or None,
        "price_usd": commercial.get("price_usd"), "url": commercial.get("url"),
        "synthetic": bool(src.get("synthetic", False)),
        "audit": ((mech.get("step") or {}).get("audit") or {}).get("status"),
        "record_file": _record_file(r),
    })


def _surface_rows(scene: Scene, res: TraceResult, name: str) -> list[dict]:
    """The traced surfaces of an element with what the trace says of each: the rays and power that reached it, that
    passed outside its aperture (clipped), that the ring around it stopped, and that reached a detector's back."""
    rows = []
    for k, s in enumerate(scene.traced_surfaces):
        if s.element != name:
            continue

        def at(values, k=k):
            return values[k] if k < len(values) else None

        rows.append(_clean({
            "index": k, "name": s.name, "kind": s.kind, "origin": list(s.origin),
            "radius_mm": _radius(s.curvature), "conic": s.conic or None, "asphere": list(s.asphere) or None,
            "cylinder": s.cylinder or None, "aperture_radius_mm": s.aperture_radius,
            "radius_y_mm": None if s.curvature_y is None else _radius(s.curvature_y),
            "aperture": type(s.aperture).__name__ if s.aperture is not None else "circle",
            "material_before": s.material_before, "material_after": s.material_after,
            "coating_reflectance": s.coating_reflectance, "coating_band_nm": s.coating_band_nm,
            "reflectance": s.reflectance if isinstance(s.reflectance, (int, float)) else "spectrum",
            "reflectance_p": (s.reflectance_p if isinstance(s.reflectance_p, (int, float)) else "spectrum")
            if s.sp_coated else None,  # s and p apart: `reflectance` is then the s light's
            "rays_hit": at(res.surface_hits), "power_hit": at(res.hit_power),
            "rays_clipped": at(res.surface_clipped), "power_clipped": at(res.clipped_power),
            "rays_stopped": at(res.surface_stopped), "power_stopped": at(res.stopped_power),
            "rays_from_behind": at(res.surface_from_behind),
        }))
    return rows


def _polarization_of(el: Element) -> dict | None:
    """What a polarizer, waveplate, Faraday rotator or polarizing beamsplitter does to the polarization, as built
    (from its traced surface, so a part's record is included): its axis in its local x, y (deg from x toward y), its
    retardance, its rotation, its extinction ratios. None for any other element."""
    s = next((s for s in el.surfaces if s.kind in POLARIZING_KINDS), None)
    if s is None:
        return None
    out: dict[str, Any]
    if s.kind == "polarizer":
        out = {"transmission_axis_deg": s.pol_axis_deg, "extinction_ratio": s.extinction_ratio}
    elif s.kind == "waveplate":
        out = {"fast_axis_deg": s.pol_axis_deg, "retardance_waves": s.retardance_waves, "order": s.waveplate_order,
               "design_wavelength_nm": s.design_wavelength_nm}
    elif s.kind == "faraday":
        out = {"rotation_deg": s.rotation_deg}
    else:  # pbs
        out = {"extinction_ratio": s.extinction_ratio, "reflected_extinction_ratio": s.reflected_extinction_ratio}
    return _clean(out)


def names_in(text: str, name: str) -> bool:
    """Whether a diagnostic names this element, as a whole word ('L1' is not in 'L10')."""
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text) is not None


def _source_of(res: TraceResult) -> tuple[np.ndarray, list[str]]:
    """Each source's first ray id in ascending order, and the source names in that order."""
    starts = sorted(res.chief_ray_ids.items(), key=lambda kv: kv[1])
    return np.array([v for _, v in starts], dtype=np.int64), [n for n, _ in starts]


# What the tracer says happened at a segment's end (trace.TraceResult.seg_status, the kernels' codes), by name.
SEGMENT_STATUS = {K.CONTINUES: "continues", K.ESCAPED: "escaped", K.BLOCKED: "blocked", K.RING: "ring",
                  K.EDGE_STOP: "edge", K.DETECTED: "detected", K.FROM_BEHIND: "detector back",
                  K.MONITORED: "monitored", K.ABSORBED: "absorbed", K.SPLIT: "split", K.GHOST: "continues",
                  K.EVANESCENT: "evanescent", K.DIFFRACTED: "diffracted"}
# The ends that stop a branch: hardware, an aperture's ring, a lens edge, a detector's back, an absorber, an order
# that does not propagate.
STOPS = (K.BLOCKED, K.RING, K.EDGE_STOP, K.FROM_BEHIND, K.ABSORBED, K.EVANESCENT)


def ray_status(scene: Scene, res: TraceResult, ids) -> dict[int, tuple[str | None, str, bool]]:
    """One summary per launch. Mixed means its children ended in different ways.
    The viewer filters individual paths with _segment_fates, including the shared path to each split."""
    firsts, names = _source_of(res)
    phase = {k for k, s in enumerate(scene.traced_surfaces) if s.kind in ("phase", "phase_mirror")}
    ids = np.asarray(ids, dtype=np.int64)
    m = np.nonzero(np.isin(res.seg_ray, ids))[0]
    ray = res.seg_ray[m]
    arrives = set(ray[res.seg_status[m] == K.DETECTED].tolist())
    stops = set(ray[np.isin(res.seg_status[m], STOPS)].tolist())
    escapes = set(ray[res.seg_status[m] == K.ESCAPED].tolist())
    clips = set(ray[res.seg_clipped[m] >= 0].tolist())
    phased = set(ray[np.isin(res.seg_surface[m], list(phase))].tolist()) if phase else set()
    out = {}
    for r in ids.tolist():
        source = names[int(np.searchsorted(firsts, r, side="right")) - 1] if firsts.size else None
        mixed = sum((r in stops, r in arrives, r in escapes)) > 1
        status = ("mixed" if mixed else "stopped" if r in stops else "clipped" if r in clips
                  else "arriving" if r in arrives else "escaped" if r in escapes else "unfinished")
        out[int(r)] = (source, status, r in phased)
    return out


def _segment_fates(res: TraceResult, rows: np.ndarray) -> list[list[str]]:
    """All outcomes reached through each displayed segment, in bounce order.

    A child starts at its parent's exact, unrounded endpoint. A backward pass joins outcomes
    only on the common prefix (also for coincident paths). Clipping can happen anywhere along
    an otherwise arriving or escaping path, so carry it forward before walking back.
    """
    # Convert the selected rows once. Tuple keys on Python scalars avoid indexing and
    # unpacking NumPy rows separately for every parent and child in the two passes.
    nodes = list(zip(res.seg_ray[rows].tolist(), res.seg_bounce[rows].tolist()))
    starts, ends = res.seg_start[rows].tolist(), res.seg_end[rows].tolist()
    statuses = res.seg_status[rows].tolist()
    clipped: set[tuple] = set()
    fates: list[set[str]] = [set() for _ in rows]
    for j, clip in enumerate(res.seg_clipped[rows].tolist()):
        ray, bounce = nodes[j]
        if clip >= 0 or (clipped and (ray, bounce, *starts[j]) in clipped):
            fates[j].add("clipped")
            clipped.add((ray, bounce + 1, *ends[j]))
    children: dict[tuple, set[str]] = {}
    for j in reversed(range(len(rows))):
        ray, bounce = nodes[j]
        status = statuses[j]
        if status == K.DETECTED:
            fates[j].add("arriving")
        elif status == K.ESCAPED:
            fates[j].add("escaped")
        elif status in STOPS:
            fates[j].add("stopped")
        else:
            fates[j].update(children.get((ray, bounce + 1, *ends[j]), {"unfinished"}))
        children.setdefault((ray, bounce, *starts[j]), set()).update(fates[j])
    return [sorted(f) for f in fates]


def _index(material: str | float, wavelength_nm: float) -> float:
    if isinstance(material, (int, float)):
        return float(material)
    return 1.0 if material == "air" else float(materials.refractive_index(material, wavelength_nm / 1000.0))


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


def _ghost_sample(ray: np.ndarray, cap: int) -> np.ndarray:
    """Which ghost segments to draw (indices, in trace order), at most `cap`: those of every k-th ray (the smallest k
    that fits), each such ray with all its ghost segments, of every order, so a drawn ghost tree is never cut and the
    orders keep their proportions."""
    if ray.size <= cap:
        return np.arange(ray.size)
    rays, counts = np.unique(ray, return_counts=True)
    k = max(1, math.ceil(ray.size / max(cap, 1)))
    while k <= rays.size and counts[::k].sum() > cap:
        k += 1
    if k > rays.size:
        return np.zeros(0, dtype=np.int64)
    return np.nonzero(np.isin(ray, rays[::k]))[0]


def _ghost_rows(ghosts: dict, selection: np.ndarray) -> np.ndarray:
    return np.column_stack((ghosts["start"][selection], ghosts["end"][selection],
                            ghosts["order"][selection].astype(np.float64)))


def _display_rows(rows: np.ndarray, packed: bool) -> np.ndarray | list[list[float]]:
    if not packed or not np.isfinite(rows).all():
        return [[round(v, 4) for v in row] for row in rows.tolist()]
    # Same display precision as the JSON version. At a half step the scaled
    # binary float may have lost the deciding bit, so use Python's decimal rounding.
    scaled = rows * 10000
    rounded = np.rint(scaled)
    ties = (np.abs(scaled - rounded) == 0.5) | (np.abs(scaled) >= 2**52)
    rounded /= 10000
    if ties.any():
        rounded[ties] = [round(v, 4) for v in rows[ties].tolist()]
    return rounded.astype("<f8", copy=False)


def ghost_path(res: TraceResult, ray_id: int) -> dict:
    """Every ghost segment of one ray (what the page draws of a selected ray, past the payload's cap): start (3),
    end (3), ghost order, and per segment the surface it ends on."""
    g = res.ghost_segments
    if not g:
        return {"ray": int(ray_id), "segments": [], "surfaces": []}
    m = np.nonzero(g["ray"] == ray_id)[0]
    return {"ray": int(ray_id), "segments": _display_rows(_ghost_rows(g, m), False), "surfaces": g["surface"][m].tolist()}


def _has_body(part_number: str | None) -> bool:
    return part_number is not None and vendor.has_body(catalog.load_part(part_number))


def _branches(res: TraceResult, rows: np.ndarray, scene: Scene | None = None) -> list[str | None]:
    """A stable key for each drawn piece after a split. Supply all segments of the selected rays.

    Ray id and bounce alone no longer identify a line after a splitter or diffraction. Fingerprint the
    directed endpoints before display rounding, even if just one child survives. Coincident polarization
    copies are the same line. A moved or missing line must orphan the pin, never select a sibling by index.
    """
    split_at = np.isin(res.seg_status[rows], [K.SPLIT, K.DIFFRACTED])
    if scene is not None:
        # A multi-order grating can have only one propagating order at this wavelength.
        orders = [i for i, s in enumerate(scene.traced_surfaces) if len(s.orders) > 1]
        if orders:
            split_at |= np.isin(res.seg_surface[rows], orders)
    splits = rows[split_at]
    if not splits.size:
        return [None] * rows.size
    first: dict[int, int] = {}
    for i in splits:
        ray, bounce = int(res.seg_ray[i]), int(res.seg_bounce[i])
        first[ray] = min(first.get(ray, bounce), bounce)
    keys: list[str | None] = [None] * rows.size
    branches = [j for j, (ray, bounce) in enumerate(zip(res.seg_ray[rows].tolist(), res.seg_bounce[rows].tolist()))
                if bounce > first.get(ray, bounce)]
    selected = rows[branches]
    ends = np.concatenate((res.seg_start[selected], res.seg_end[selected]), axis=1, dtype="<f8")
    ends[ends == 0] = 0  # signed zero must not distinguish coincident copies
    for j, line in zip(branches, ends, strict=True):
        keys[j] = hashlib.blake2s(line.tobytes(), digest_size=16).hexdigest()
    return keys


def ghost_payload(res: TraceResult, ids: np.ndarray, max_ghosts: int = 2000, *, packed: bool = False) -> dict:
    """Sample complete ghost trees for the displayed launch IDs."""
    ghosts: np.ndarray | list[list[float]] = np.empty((0, 7)) if packed else []
    ghost_info: list[list[int]] = []
    ghosts_drawn = None
    if res.ghost_segments:  # ghost rays of the same rays, drawn apart, up to max_ghosts segments
        g = res.ghost_segments
        gm = np.nonzero(np.isin(g["ray"], ids))[0]
        keep = _ghost_sample(g["ray"][gm], max_ghosts)
        sel = gm[keep]
        ghosts = _display_rows(_ghost_rows(g, sel), packed)
        ghost_info = np.stack([g["ray"][sel], g["surface"][sel]], 1).astype(np.int64).tolist()
        orders = sorted(set(g["order"][gm].tolist()))
        ghosts_drawn = {
            "segments": int(sel.size), "of": int(gm.size), "left_out": int(gm.size - sel.size), "cap": max_ghosts,
            "rays": [int(np.unique(g["ray"][sel]).size), int(np.unique(g["ray"][gm]).size)],  # drawn, of
            "in_trace": int(g["ray"].size),  # every ghost segment traced, of all rays (drawn or not)
            # per ghost order: [segments drawn, segments of the drawn rays]
            "by_order": {str(o): [int((g["order"][sel] == o).sum()), int((g["order"][gm] == o).sum())]
                         for o in orders},
        }
    return {
        "ghost_segments": ghosts,  # start (3), end (3), ghost order
        "ghost_info": ghost_info,  # per ghost segment: ray id, surface index
        "ghosts_drawn": ghosts_drawn,  # None without ghosts; else segments sent, of how many, left out, by order
    }


def ray_payload(scene: Scene, res: TraceResult, max_rays: int = 400, max_ghosts: int = 2000,
                *, schematic: bool = True, packed: bool = False) -> dict:
    """Ray layers without building the bench or report. Physical-only previews leave diagram layers empty."""
    ids = np.unique(res.seg_ray)
    if ids.size > max_rays:
        ids = ids[:: math.ceil(ids.size / max_rays)]
    m = np.nonzero(np.isin(res.seg_ray, ids))[0]  # the drawn rays' segments, in trace order
    if res.seg_field.shape[0]:
        # a polarized trace's unpolarized source (s and p copies) records the same path twice where nothing splits
        # it: draw it once. The key is built of the drawn rays' segments only; an unpolarized trace has no copies.
        key = np.concatenate([res.seg_ray[m, None], res.seg_bounce[m, None], res.seg_start[m], res.seg_end[m],
                              res.seg_wavelength_nm[m, None]], 1)
        m = m[np.sort(np.unique(key, axis=0, return_index=True)[1])]
    segments = np.concatenate([res.seg_start[m], res.seg_end[m], res.seg_wavelength_nm[m, None]], 1)
    stops: dict[str, str] = {}
    seg_info = np.stack([res.seg_ray[m], res.seg_surface[m], res.seg_bounce[m]], 1).astype(np.int64).tolist()
    physical = list(dict.fromkeys(s.spectral_parent or s.name for s in scene.sources))
    index = {name: i for i, name in enumerate(physical)}
    source_index: dict[str | None, int] = {s.name: index[s.spectral_parent or s.name] for s in scene.sources}
    rays = {r: [source_index.get(src, 0), status, diffracted]
            for r, (src, status, diffracted) in ray_status(scene, res, ids).items()}
    schematic_fates: list[list[str]] = []
    blocks: dict[int, dict] = {}
    diagram = schematic_rays(scene, res, stops, schematic_fates, blocks) if schematic else []
    if len(physical) != len(scene.sources):
        for row in diagram:
            row[7] = source_index[scene.sources[int(row[7])].name]
    return {
        "segments": _display_rows(segments, packed),
        "seg_info": seg_info,  # per segment: ray id, surface index (-1 escaped, -2 stopped by hardware), bounce
        "seg_branch": _branches(res, m, scene),  # per segment: directed line after a split, else null
        "seg_fates": _segment_fates(res, m),
        "schematic_fates": schematic_fates,
        "schematic_blocks": blocks,
        "schematic_rays": diagram,  # start (3), end (3), nm, source index, 0 chief | 1 marginal
        "schematic_stops": stops,  # source -> the element whose aperture limits its beam (schematic_rays)
        "rays": rays,  # per drawn launch id: source index, summary status, met a phase surface
        "surface_elements": [s.element for s in scene.traced_surfaces],
        **ghost_payload(res, ids, max_ghosts, packed=packed),
    }


def _spots(res: TraceResult, max_spot: int) -> dict:
    spots = {}
    for name, hits in res.detector_hits.items():
        step = max(1, math.ceil(hits["x"].size / max_spot))
        spots[name] = {
            "x": [round(v, 5) for v in hits["x"][::step].tolist()],
            "y": [round(v, 5) for v in hits["y"][::step].tolist()],
            "wavelength_nm": hits["wavelength_nm"][::step].tolist(),
        }

    return spots


def detector_readouts(scene: Scene, res: TraceResult) -> dict:
    """Measure all hits from the drawing trace. Sample only the thumbnails and skip wavefront fits."""
    detectors: dict[str, dict] = {}
    for el in scene.elements:
        if el.type not in ("monitor", "detector"):
            continue
        hits = res.detector_hits.get(el.name)
        row: dict = {"diameter": el.diameter, "power": 0.0}
        detectors[el.name] = row
        if hits is None or not analysis.lit(hits):
            continue
        row.update(power=analysis._power(hits["power"].sum()),
                   centroid_mm=[analysis._r(x) for x in analysis.measure(hits, "centroid_mm")],
                   rms_radius_mm=analysis._r(analysis.measure(hits, "rms_radius_mm")[0]))
        # As in wave_report, coherent port power requires a resolved, single-direction field.
        if "beam_source" in hits and not analysis._both_directions(hits):
            groups = wave.groups(hits)
            if not analysis.field_limit(groups) and any(b.power > 1e-300 and wave.path_count(b) > 1 for b in groups):
                row["wave"] = {"port_power": analysis._power(wave.port_power(hits, groups)[0])}
    return {"detectors": detectors, "spots": _spots(res, 512), "launched_power": sum(s.power for s in scene.sources)}


def _shape_payload(s: mechanics.Shape, *, vendor: bool) -> dict:
    # A split plate takes a slice of a vendor body. Simplified previews only need the bore.
    return {**asdict(s), "vendor": vendor and _has_body(s.part),
            **({"bore_z": sum((s.anchor[i] - s.center[i]) * v for i, v in enumerate(mechanics.frame(s)[2]))}
               if s.bore_radius else {})}


def mount_geometry(scene: Scene) -> dict:
    """A complete preview since placing one base can change another's hole or orientation."""
    from ..mechanics.primitives import primitive_collisions

    built = mechanics.build(scene)
    return {"shapes": [_shape_payload(s, vendor=False) for s in built["shapes"]],
            "board": built["table"], "assemblies": built["assemblies"], "diagnostics": built["diagnostics"],
            "collisions": primitive_collisions(scene, built)["collisions"]}


def complete_collisions(scene: Scene, payload: dict) -> dict:
    """Replace only collision-related fields. A response in flight still owns the original dictionaries."""
    report = payload["report"]
    diagnostics = list(report["diagnostics"])
    targets = dict(payload["diagnostic_targets"])
    clash = collision_check(scene, mechanics.build(scene), diagnostics, targets)
    extra = diagnostics[len(report["diagnostics"]):]
    result = {**payload, "diagnostic_targets": targets,
              "report": {**report, "diagnostics": diagnostics, "collisions": clash["collisions"],
                         "mechanics": {**report["mechanics"], "collision_bodies": clash["bodies"]}}}
    if extra:
        for group in ("elements", "sources"):
            result[group] = [{**item, "diagnostics": item["diagnostics"] + [d for d in extra if names_in(d, item["name"])]}
                             for item in payload[group]]
    return result


def build_payload(scene: Scene, res: TraceResult, max_rays: int = 400, max_spot: int = 3000,
                  raw: dict | None = None, max_ghosts: int = 2000, *, drawing_only: bool = False,
                  defer_collisions: bool = False) -> dict:
    """What the page draws and inspects. `raw` is the scene as written (its YAML mapping): each element and source
    then carries its own entry, as the inspector shows it. Of the drawn rays' ghost segments at most `max_ghosts` are
    sent (`_ghost_sample`); `ghosts_drawn` says how many were left out, and /api/ghosts gives one ray's in full."""
    mech = mechanics.build(scene)
    has_cad = analysis.cad_available()
    targets: dict[int, dict] = {}
    # Opening sketch only. Never publish it as the saved trace or offer its measurements.
    report: dict = ({"pending": True, "diagnostics": [], "collisions": None} if drawing_only else
                    summarize(scene, res, built=mech, diagnostic_targets=targets, interactive=True,
                              defer_collisions=defer_collisions))
    raw = raw if isinstance(raw, dict) else {}
    entries = {e.get("name"): e for e in raw.get("elements") or [] if isinstance(e, dict)}
    source_entries = {e.get("name"): e for e in raw.get("sources") or [] if isinstance(e, dict)}
    lines: dict[str, list] = {}
    for src in scene.sources:
        if src.spectral_parent:
            lines.setdefault(src.spectral_parent, []).append(src)
    assemblies = (report.get("mechanics") or {}).get("assemblies") or {}
    # A report may switch a rough paraxial estimate to the field result. The optimizer
    # uses the model selected for the whole scene, even on a detector with that fallback.
    coupling_targets = {t.at for t in scene.optimize.targets if t.measure == "coupling"} if scene.optimize else set()
    coupling_model = "paraxial" if scene.paraxial_coupling else "field"
    elements = []
    split = {s.owner for s in mech["shapes"] if s.piece or s.role in ("xy_carriage", "axial_carriage")}
    z0 = (mech["table"] or {}).get("top_z", 0.)
    for el in scene.elements:
        part = catalog.load_part(el.part) if el.part else None
        stack = assemblies.get(el.name)
        elements.append({
            "name": el.name,
            "type": el.type,
            "part": el.part,
            "description": part["description"] if part else None,
            "position": list(el.position),
            "frame": [list(row) for row in el.surfaces[0].frame],
            "diameter": el.diameter,
            "clear_aperture": el.clear_aperture,
            # A shaped opening: its outline in local x, y, the hole of an annulus, and the body depth behind the face
            # (negative: on the side against the axis).
            "outline": [[x * el.footprint[0] / 2, y * el.footprint[1] / 2]
                        for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))] if el.footprint else
            [list(p) for p in el.surfaces[0].aperture.outline()]
            if el.surfaces[0].aperture and el.type not in ("lens", "prism") else None,
            # Non-revolved lenses, prisms and wedges use triangles in local x, y, z.
            "mesh": _lens_mesh(el) if el.type == "lens" else _prism_mesh(el) if el.type == "prism" else _wedge_mesh(el),
            "hole_radius": el.aperture.hole_radius,
            "depth": _depth(el) if el.type in _BODY else None,
            "span": list(_span(el)) if el.type in _BODY else None,  # the body from z0 to z1 along the axis
            "profile": _profile(el) if el.type != "prism" else None,
            "cube_side": el.cube_side,
            "ring": None if el.name in split else mech["rings"].get(el.name),
            # For the inspector: the entry as written, the axis as angles, the catalog record, the mount stack with
            # each part's record, the traced surfaces and the diagnostics that name the element.
            "entry": _clean(entries.get(el.name)),
            "adjustment_limits": adjustment_limits(el, z0) if el.mount else {},
            "defaults": editable_defaults("elements", entries.get(el.name, {})),
            **({"optimizer_coupling_model": coupling_model} if el.name in coupling_targets else {}),
            "axis": list(el.axis),
            "yaw_deg": round(math.degrees(math.atan2(el.axis[1], el.axis[0])), 4),
            "pitch_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, el.axis[2])))), 4),
            "record": record_summary(el.part),
            "stack": _clean({**stack, "parts": {role: record_summary(stack[role]) for role in
                                                ("optic_mount", "post", "post_holder", "base", "adapter")
                                                if stack.get(role)}}) if stack else None,
            "surfaces": _surface_rows(scene, res, el.name),
            "polarization": _polarization_of(el),
            "diagnostics": [d for d in report["diagnostics"] if names_in(d, el.name)],
        })

    return {
        "report": report,
        "cad_available": has_cad,
        "diagnostic_targets": targets,
        "elements": elements,
        "sources": [{"name": s.name, "position": list(s.position), "wavelength_nm": ([c.wavelength_nm for c in lines[s.name]]
                                               if s.name in lines else s.wavelength_nm), "type": s.type,
                     "axis": list(s.frame[2]), "frame": [list(r) for r in s.frame], "rays": s.rays,
                     "power": sum(c.power for c in lines[s.name]) if s.name in lines else s.power,
                     "diameter": s.diameter, "wave": s.wave, "first_ray": res.chief_ray_ids.get(s.name),
                     "entry": _clean(source_entries.get(s.name)),
                     "defaults": editable_defaults("sources", source_entries.get(s.name, {})),
                     "diagnostics": [d for d in report["diagnostics"] if names_in(d, s.name)]}
                    for s in scene.sources if s.spectral_parent in (None, s.name)],
        **({"channels": [{"name": c.name, "wavelength_nm": c.wavelength_nm, "wave": c.wave,
                           "label": c.spectral_parent or c.name} for c in scene.sources]} if lines else {}),
        **ray_payload(scene, res, max_rays, max_ghosts),
        "spots": _spots(res, max_spot),
        "table": {**mech["table"], "vendor": has_cad and _has_body(mech["table"]["part"])} if mech["table"] else None,
        # `vendor` says a vendor body can be drawn in place of the simplified shape, at `anchor` turned by `yaw` (and
        # raised by `pitch`); a `piece` is the part of it on one side of part-frame x = `split`
        "shapes": [_shape_payload(s, vendor=has_cad) for s in mech["shapes"]],
    }


def ray_path(scene: Scene, res: TraceResult, ray_id: int) -> dict:
    """One traced ray, segment by segment in bounce order (a split ray is a tree whose branches share the id), as the
    tracer recorded it (TraceResult.seg_*): where each piece ends (element and surface, or the hardware that stopped
    it) and what happened there, its length, the medium it crossed and that medium's index, n times the length, the
    optical path at its end, the power it carried, the aperture it passed just outside of (an optic without a mount
    lets it go on) and, where the scene is polarized, its field; and at each detector it reaches, the power and
    optical path recorded there."""
    m = np.nonzero(res.seg_ray == ray_id)[0]
    if m.size == 0:
        raise SceneError(f"ray {ray_id} has no recorded segments")
    m = m[np.lexsort((m, res.seg_bounce[m]))]
    surfs = scene.traced_surfaces
    types = {e.name: e.type for e in scene.elements}
    source, status, diffracted = ray_status(scene, res, [ray_id])[int(ray_id)]
    # A scalar source sharing a trace with an interferometer has zero placeholders for its field.
    polarized = res.seg_field.shape[0] == res.seg_ray.shape[0] and bool(res.seg_field[m].any())
    rows: list[dict[str, Any]] = []
    ends_opl: list[float] = []  # each row's optical path at its end, unrounded
    for i, branch in zip(m.tolist(), _branches(res, m, scene), strict=True):
        a, b = res.seg_start[i], res.seg_end[i]
        k, wl = int(res.seg_surface[i]), float(res.seg_wavelength_nm[i])
        length = float(np.linalg.norm(b - a))
        d = (b - a) / length if length > 0 else np.zeros(3)
        n, start_opl = float(res.seg_index[i]), float(res.seg_opl[i])
        code = int(res.seg_status[i])
        st = SEGMENT_STATUS.get(code, str(code))
        row: dict[str, Any] = {"bounce": int(res.seg_bounce[i]), "branch": branch,
                               "from_mm": [round(float(v), 4) for v in a],
                               "to_mm": [round(float(v), 4) for v in b], "wavelength_nm": wl,
                               "length_mm": round(length, 5), "status": st, "power": float(res.seg_power[i]),
                               "index": round(n, 6), "opl_mm": round(n * length, 5)}
        if k >= 0:
            s = surfs[k]
            ahead = float(np.dot(d, s.frame[2])) >= 0  # met from its -z side
            medium = s.material_before if ahead else s.material_after
            ends = ("arrives" if code == K.DETECTED else "detector back" if code == K.FROM_BEHIND else
                    "passes" if s.kind == "monitor" else "stopped" if code in STOPS else "meets")
            row.update(element=s.element, element_type=types.get(s.element), surface=s.name, kind=s.kind, ends=ends,
                       medium=_clean(medium))
        elif k == -2:
            j = int(res.seg_blocker[i])
            blocker = res.blockers[j] if 0 <= j < len(res.blockers) else {}
            row.update(element=blocker.get("element"), surface=None, kind="hardware", ends="blocked",
                       blocked_by=blocker.get("what"), part=blocker.get("part"))
        else:
            row.update(element=None, surface=None, kind=None, ends="escaped")
        c = int(res.seg_clipped[i])
        if c >= 0:  # passed just outside this aperture on its way (counted in the report's clipped rays)
            row.update(clipped_by=surfs[c].element, clipped_surface=surfs[c].name)
        if polarized:  # the field along it, in world x, y, z, and its Stokes over S0 in (horizontal, vertical)
            e = res.seg_field[i]
            up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
            v = up - float(up @ d) * d
            v /= np.linalg.norm(v)
            jones = np.array([np.cross(v, d) @ e, v @ e])
            row.update(field=[[round(float(x.real), 6) + 0.0, round(float(x.imag), 6) + 0.0] for x in e],
                       stokes=[round(float(x), 6) + 0.0 for x in analysis.ray_stokes(jones[None])[0]])
        # The branch it continues: a segment of the bounce before that ends where it starts (of those, the one whose
        # optical path there is nearest its own start: the two copies of an unpolarized ray share their geometry).
        cands = [j for j in range(len(rows)) if rows[j]["bounce"] == row["bounce"] - 1
                 and np.allclose(rows[j]["to_mm"], row["from_mm"], atol=1e-3)]
        parent = min(cands, key=lambda j: (abs(ends_opl[j] - start_opl), -j)) if cands else None
        row["parent"] = parent
        # The optical path the tracer carries, at the segment's end; and what the surface it starts from added to it
        # (an ideal lens, a phase surface) where that is not nothing.
        row["path_opl_mm"] = round(start_opl + n * length, 5)
        if parent is not None and abs(start_opl - ends_opl[parent]) > 1e-9:
            row["added_opl_mm"] = round(start_opl - ends_opl[parent], 6)
        ends_opl.append(start_opl + n * length)
        rows.append(row)
    arrivals = []
    for name, h in res.detector_hits.items():
        for j in np.nonzero(h["ray"] == ray_id)[0].tolist():
            arrival = {"detector": name, "x_mm": round(float(h["x"][j]), 6), "y_mm": round(float(h["y"][j]), 6),
                       "power": float(h["power"][j]), "opl_mm": round(float(h["opl"][j]), 6),
                       "wavelength_nm": float(h["wavelength_nm"][j])}
            if polarized and "jones" in h:  # transverse field rotated onto the signed detector axis, and its Stokes
                jones = h["jones"][j]
                s = analysis.ray_stokes(jones[None])[0]
                arrival.update(jones=[[round(float(c.real), 6) + 0.0, round(float(c.imag), 6) + 0.0] for c in jones],
                               stokes=[round(float(v), 6) + 0.0 for v in s], pol_copy=int(h["pol_copy"][j]))
            arrivals.append(arrival)
    ghosts = int((res.ghost_segments["ray"] == ray_id).sum()) if res.ghost_segments else 0
    return {"ray": int(ray_id), "source": source, "status": status, "diffracted": diffracted,
            "fates": sorted({f for outcomes in _segment_fates(res, m) for f in outcomes}),
            "chief": source is not None and res.chief_ray_ids[source] == ray_id,
            "segments": rows, "arrivals": arrivals, "ghost_segments": ghosts}


def ray_point(res: TraceResult, ray_id: int, bounce: int, t: float, branch: str | None = None,
              scene: Scene | None = None) -> list[float] | None:
    """The point on the named segment. A missing or unidentifiable branch has no safe position."""
    rows = np.flatnonzero(res.seg_ray == ray_id)
    matches = [i for i, key in zip(rows, _branches(res, rows, scene), strict=True)
               if res.seg_bounce[i] == bounce and key == branch]
    if not matches:
        return None
    a, b = res.seg_start[matches[0]], res.seg_end[matches[0]]
    if any(not np.array_equal(res.seg_start[i], a) or not np.array_equal(res.seg_end[i], b) for i in matches[1:]):
        return None
    return [float(v) for v in a + t * (b - a)]
