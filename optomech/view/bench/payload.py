"""What the 3D inspector draws and inspects, built from a trace: the payload of /api/scene (`build_payload`), one
ray's path (`ray_path`, /api/ray), one ray's ghost segments (`ghost_path`, /api/ghosts), and the pieces they are made
of: drawn bodies and lens meshes, catalog record summaries, traced surface rows, and each ray's fate (`ray_status`,
from the segment columns the tracer recorded).

Pure functions of a Scene and its TraceResult: no HTTP, no files written. `view/server.py` serves them and re-exports every
name here.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict

import numpy as np

from ... import mechanics, wave
from ...analysis import report as analysis
from ...analysis.report import collision_check, summarize
from ...engine.trace import TraceResult
from ...parts import catalog, vendor
from ...scene import Scene
from ...scene.articulation import adjustment_limits
from ..shared.geometry import _BODY as _BODY
from ..shared.geometry import _clean as _clean
from ..shared.geometry import _depth as _depth
from ..shared.geometry import _lens_mesh as _lens_mesh
from ..shared.geometry import _polarization_of as _polarization_of
from ..shared.geometry import _prism_mesh as _prism_mesh
from ..shared.geometry import _profile as _profile
from ..shared.geometry import _radius as _radius
from ..shared.geometry import _record_file as _record_file
from ..shared.geometry import _span as _span
from ..shared.geometry import _surface_rows as _surface_rows
from ..shared.geometry import _wedge_mesh as _wedge_mesh
from ..shared.geometry import record_summary as record_summary
from .editing import editable_defaults
from .ray_details import SEGMENT_STATUS as SEGMENT_STATUS
from .ray_details import STOPS as STOPS
from .ray_details import _branches, _segment_fates
from .ray_details import _source_of as _source_of
from .ray_details import ray_path as ray_path
from .ray_details import ray_point as ray_point
from .ray_details import ray_status as ray_status
from .schematic import focal_offsets as focal_offsets
from .schematic import schematic_rays as schematic_rays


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


def names_in(text: str, name: str) -> bool:
    """Whether a diagnostic names this element, as a whole word ('L1' is not in 'L10')."""
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text) is not None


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


def ghost_payload(res: TraceResult, ids: np.ndarray, max_ghosts: int = 2000, *, packed: bool = False) -> dict:
    """Sample complete ghost trees for the displayed launch IDs."""
    ghosts: np.ndarray | list[list[float]] = np.empty((0, 7)) if packed else []
    ghost_info: list[list[int]] = []
    ghosts_drawn = None
    if res.ghost_segments:  # ghost rays of the same rays, drawn apart, up to max_ghosts segments
        from ..._native import native

        g = res.ghost_segments
        lines, info, total, drawn, rays, orders = native.viewer_ghosts(
            g["ray"], g["surface"], g["order"], g["start"], g["end"],
            np.ascontiguousarray(ids, dtype=np.int64), max(0, max_ghosts))
        ghosts = _display_rows(lines, packed)
        ghost_info = info.tolist()
        ghosts_drawn = {
            "segments": len(lines), "of": total, "left_out": total - len(lines), "cap": max_ghosts,
            "rays": [drawn, rays],
            "in_trace": int(g["ray"].size),  # every ghost segment traced, of all rays (drawn or not)
            # per ghost order: [segments drawn, segments of the drawn rays]
            "by_order": {str(order): list(counts) for order, counts in orders.items()},
        }
    return {
        "ghost_segments": ghosts,  # start (3), end (3), ghost order
        "ghost_info": ghost_info,  # per ghost segment: ray id, surface index
        "ghosts_drawn": ghosts_drawn,  # None without ghosts; else segments sent, of how many, left out, by order
    }


def ray_payload(scene: Scene, res: TraceResult, max_rays: int = 400, max_ghosts: int = 2000,
                *, schematic: bool = True, packed: bool = False) -> dict:
    """Ray layers without building the bench or report. Physical-only previews leave diagram layers empty."""
    from ..._native import native

    ids, m, segments, info = native.viewer_segments(
        res.seg_ray, res.seg_surface, res.seg_bounce, res.seg_start, res.seg_end,
        res.seg_wavelength_nm, max_rays, bool(res.seg_field.shape[0]))
    stops: dict[str, str] = {}
    seg_info = info.tolist()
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
    from ..._native import native

    spots = {}
    for name, hits in res.detector_hits.items():
        x, y, nm = native.viewer_spots(hits["x"], hits["y"], hits["wavelength_nm"], max_spot)
        spots[name] = {"x": x.tolist(), "y": y.tolist(), "wavelength_nm": nm.tolist()}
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
        if hits is None:
            continue
        x, y, rms, power = analysis.spot_summary(hits)
        if power <= 1e-300:
            continue
        row.update(power=analysis._power(power), centroid_mm=[analysis._r(x), analysis._r(y)],
                   rms_radius_mm=analysis._r(rms))
        # As in wave_report, coherent port power requires a resolved, single-direction field.
        if "beam_source" in hits and not analysis._both_directions(hits):
            groups = wave.groups(hits)
            if not analysis.field_limit(groups) and any(b.power > 1e-300 and wave.path_count(b) > 1 for b in groups):
                row["wave"] = {"port_power": analysis._power(wave.port_power(hits, groups)[0])}
    return {"detectors": detectors, "spots": _spots(res, 512), "launched_power": sum(s.power for s in scene.sources)}


def _shape_payload(s: mechanics.Shape, *, vendor: bool) -> dict:
    # A split plate takes a slice of a vendor body. Simplified previews only need the bore.
    # The catalog STEP represents a complete two-ended cord in a vendor demonstration pose.
    vendor = vendor and s.role not in ("fiber_plug", "fiber_cable")
    return {**asdict(s), "vendor": vendor and _has_body(s.part),
            **({"bore_z": sum((s.anchor[i] - s.center[i]) * v for i, v in enumerate(mechanics.frame(s)[2]))}
               if s.bore_radius else {})}


def mount_geometry(scene: Scene) -> dict:
    """A complete preview since placing one base can change another's hole or orientation."""
    from ...mechanics.primitives import primitive_collisions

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
    sent (`ghost_payload`); `ghosts_drawn` says how many were left out, and /api/ghosts gives one ray's in full."""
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
            "focal_offsets": focal_offsets(el, scene.sources[0].wavelength_nm) if scene.sources else None,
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
        # The complete vendor carrier includes a loose retaining ring removed for an objective or cell.
        "shapes": [_shape_payload(s, vendor=has_cad and not (
            s.role == "mount" and any(k in mech["assemblies"].get(s.owner, {}) for k in ("objective_adapter", "cell_fit")))) for s in mech["shapes"]],
    }
