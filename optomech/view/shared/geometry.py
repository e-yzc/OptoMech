"""Glass profiles, meshes and catalog data for the inspector."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ... import mechanics
from ...engine.trace import TraceResult
from ...parts import catalog
from ...scene import POLARIZING_KINDS, Element, Scene, surface_sag, surface_sag_xy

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
    if el.type == "ideal_lens" and el.part:
        from ...mechanics.objectives import shoulder

        m = catalog.load_part(el.part)["mechanical"]
        datum = shoulder(el)
        rear, r = datum - m["thread_length"], m["thread_diameter"]/2
        profile = m.get("barrel_profile", [(0, m["diameter"]), (m["shoulder_to_nose"], m["diameter"])])
        return [[0., rear], [r, rear], [r, datum], *[[d/2, datum+z] for z, d in profile], [0., datum+m["shoulder_to_nose"]]]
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
    from ...scene import prism_corners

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
