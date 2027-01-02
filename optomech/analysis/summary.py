"""Compile the scene, detector and hardware reports for a trace."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import mechanics, wave
from ..engine.trace import TraceResult
from ..scene import Scene
from .detector_report import POLARIZER_CROSSED, POLARIZER_MIN_MET, _power, _r, ghost_report
from .diagnostics import PROFILE_BEAMLET_LIMIT, field_diagnostics, graded_filter_beamlets, wavelength_mismatches
from .field_quality import FieldReport, Preview
from .measures import (
    fields,
    lit,
)


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=-1)


def _power_balance(scene: Scene, res: TraceResult, diagnostics: list[str]) -> dict:
    """Ray bookkeeping across all orders. A negative interaction loss means a branch gained power."""
    from ..engine.trace_power import LOSS, PRUNED, TERMINAL

    events = res.power_events
    balance = {}
    for i, src in enumerate(scene.sources):
        own = events["source_slot"] == i
        power, mode = events["power"][own], events["mode"][own]
        terminal, loss, pruned = (float(power[mode == k].sum()) for k in (TERMINAL, LOSS, PRUNED))
        gain = abs(float(power[(mode == LOSS) & (power < 0)].sum()))
        residual = src.power - (terminal + loss + pruned)
        valid = abs(residual) <= 1e-9 * src.power and gain <= 1e-9 * src.power
        balance[src.name] = dict(launched=src.power, terminal=terminal, net_loss=loss, pruned=pruned,
                                 gain=gain, residual=residual, balanced=valid)
        if not valid:
            diagnostics.append(f"Ray power imbalance for '{src.name}': residual {residual:g}, "
                               f"gain {gain:g} on {src.power:g} launched.")
    return balance


def summarize(scene: Scene, res: TraceResult, use_vendor: bool = False, collisions: str = "cad",
              built: dict | None = None, prim: dict | None = None, *, reached: dict[str, set[str]] | None = None,
              diagnostic_targets: dict[int, dict] | None = None, interactive: bool = False,
              defer_collisions: bool = False, field_quality: str = "full", on_preview: Preview | None = None) -> dict:
    """The report of a trace. Collisions are checked against the models built from the catalog records, which
    are subject to the installed collision backend. use_vendor checks against vendor STEP bodies, and then needs
    every hardware body in the cache (CatalogError otherwise): it never mixes the two silently.

    collisions="primitives" checks them as upright boxes and cylinders instead (mechanics.primitive_collisions),
    without the CAD kernel: what a search that judges many designs runs. "cad" (the default) compares solids, and falls back to
    the primitives where the CAD kernel (the optional [cad] extra) is not installed; collision_bodies says so.
    "skipped" leaves collisions null while retaining the assembly and ray blocking diagnostics.

    built (mechanics.build of this scene) and prim (with collisions="primitives": mechanics.primitive_collisions of
    this scene and `built`, without keep-outs): where the caller has them already (from its own hardware
    checks), taken as they are instead of computed again. Neither is changed.
    With reached, use those source arrivals for wavelength warnings without launching another trace.
    A viewer can supply diagnostic_targets to collect links by diagnostic index without parsing text.
    Fast reports defer beam fits. Progressive calls on_preview with that report before finishing the fits."""
    from .._native import native
    from .report import collision_check, detector_report

    quality = FieldReport(field_quality, on_preview)
    if defer_collisions and (not interactive or use_vendor or collisions != "cad"):
        raise ValueError("Only interactive model checks may be deferred")
    if collisions not in ("cad", "primitives", "skipped"):
        raise ValueError(f"collisions must be 'cad', 'primitives' or 'skipped', not {collisions!r}")
    if collisions != "cad" and use_vendor:
        raise ValueError("vendor bodies are solids: use_vendor needs collisions='cad'")
    surfaces = scene.traced_surfaces
    launched = res.rays_launched
    diagnostics: list[str] = list(res.notes)
    if scene.has_thermal:
        diagnostics.append("Traced reference geometry only. Run optomech thermal to evaluate the temperature cases.")

    chief_mask = np.isin(res.seg_ray, list(res.chief_ray_ids.values()))
    chief_a, chief_b = res.seg_start[chief_mask], res.seg_end[chief_mask]

    total_power = sum(src.power for src in scene.sources)
    surface_indices: dict[str, list[int]] = {}
    edge_indices: dict[str, list[int]] = {}
    for i, surface in enumerate(surfaces):
        indices = edge_indices if surface.kind == "edge" else surface_indices
        indices.setdefault(surface.element, []).append(i)

    def share(power: float) -> str:
        """A power as a share of what the sources emit: rays of a Gaussian beam carry unequal power."""
        return f"{100 * power / total_power:.1f}% of the launched power"

    elements: dict[str, dict[str, Any]] = {}
    for el in scene.elements:
        idx = surface_indices.get(el.name, [])
        edges = edge_indices.get(el.name, [])
        edge = sum(res.surface_hits[i] for i in edges)
        rays_hit = max((res.surface_hits[i] for i in idx), default=0)
        clipped = max((res.surface_clipped[i] for i in idx), default=0)
        wrong = sum(res.surface_wrong_medium[i] for i in idx)
        stopped = max((res.surface_stopped[i] for i in idx), default=0)
        entry = elements[el.name] = {"type": el.type, "part": el.part, "rays_hit": rays_hit, "rays_clipped": clipped}
        if rays_hit and el.part == "BSN11" and len(el.surfaces) == 1:
            # Reference geometry from the catalog note, independent of the actual beam angle.
            diagnostics.append(
                f"'{el.name}' (BSN11) uses an ideal splitting plane. Its 5 mm fused silica substrate "
                "would shift the transmitted beam about 1.6 mm at 45 degrees and 780 nm. "
                "Set trace_substrate: true and give wedge_azimuth_deg for the thick edge of its 30 arcmin wedge.")
        if stopped:
            entry["rays_stopped_by_housing"] = stopped
            stopped_power = max(res.stopped_power[i] for i in idx)
            if diagnostic_targets is not None:
                diagnostic_targets[len(diagnostics)] = dict(element=el.name, summary=f"Housing stops {share(stopped_power)}")
            diagnostics.append(native.stop_message(el.name, "housing", stopped, stopped_power, total_power,
                                                   2 * el.surfaces[0].aperture_radius, bool(el.clear_aperture)))
        behind = sum(res.surface_from_behind[i] for i in idx) if res.surface_from_behind else 0
        if behind:
            entry["rays_from_behind"] = behind
            diagnostics.append(native.stop_message(el.name, "behind", behind, sum(res.from_behind_power[i] for i in idx),
                                                   total_power, 0, False))
        if edge:
            entry["rays_stopped_by_edge"] = edge
            edge_power = sum(res.hit_power[i] for i in edges)
            diagnostics.append(native.stop_message(el.name, "edge", edge, edge_power, total_power, el.diameter, False))
        # Light through an annulus' hole (an open iris) meets nothing there: counted apart, and not a miss.
        holed = [i for i in idx if (ap := surfaces[i].aperture) is not None and ap.shape == "annulus"]
        through = max((res.surface_through[i] for i in holed), default=0) if res.surface_through else 0
        if holed and res.surface_through:
            entry["rays_through_opening"] = through
            entry["power_through_opening"] = _r(max(res.through_power[i] for i in holed), 6)
        if rays_hit == 0 and through == 0:
            if diagnostic_targets is not None:
                diagnostic_targets[len(diagnostics)] = dict(element=el.name, summary="No rays reach this element")
            dist = None
            if chief_a.shape[0]:
                dist = float(_point_segment_distance(np.array(el.position, dtype=np.float64), chief_a, chief_b).min())
            diagnostics.append(native.missed_message(el.name, dist))
        if clipped:
            opening = el.aperture.describe()
            if el.aperture.shape == "rectangle" and el.type in ("detector", "beamsplitter"):
                opening = opening.replace("rectangle", "sensor" if el.type == "detector" else "splitting plane")
            if el.type == "prism":
                opening = "faces"
            diagnostics.append(native.clipped_message(el.name, opening, int(clipped),
                                                      max(res.clipped_power[i] for i in idx), total_power))
        if wrong:
            diagnostics.append(native.stop_message(el.name, "medium", wrong, 0, total_power, 0, False))
        gone = [q for q in res.evanescent if q["surface"] in idx]
        if gone:  # diffraction orders of a grating or phase plate that do not propagate
            entry["evanescent_orders"] = [
                {"order": int(q["order"]), "wavelength_nm": q["wavelength_nm"], "rays": q["rays"],
                 "power": _r(q["power"], 6)} for q in gone]
            for q in gone:
                diagnostics.append(
                    f"{q['rays']} rays ({share(q['power'])} in that order) meet '{el.name}' at "
                    f"{q['wavelength_nm']:g} nm where its order {int(q['order'])} does not propagate (the grating "
                    "equation gives a sine above 1: an evanescent order), and that light is lost. Use a lower order, "
                    "a longer period (fewer lines per mm), or turn it so the light meets it less steeply.")
        for k in (i for i in idx if surfaces[i].profile is not None):  # a graded filter: its profile vs the beamlets
            for q in graded_filter_beamlets(scene, res, k):
                if q["ratio"] > PROFILE_BEAMLET_LIMIT:
                    diagnostics.append(
                        f"The field after '{el.name}' is approximate: its transmission profile "
                        f"({surfaces[k].profile.describe()}) changes over {q['scale_mm']:.3g} mm, and the beamlets of "
                        f"'{q['source']}' there are at least {q['beamlet_radius_mm']:.3g} mm in radius (its beam "
                        f"{q['beam_radius_mm']:.3g} mm). Each beamlet takes the transmission at its own ray, so beam "
                        f"sizes and couplings after it are blurred (about {50 * q['ratio'] ** 2:.2g}% on a beam's "
                        f"size); the power is exact. Give '{q['source']}' about 'rays: {q['rays_needed']}'.")
        for q in res.polarizer_light:  # forward light (meeting it for the first time) that a polarizer all but stops
            if q["surface"] not in idx or q["met"] < POLARIZER_MIN_MET * total_power:
                continue
            passes = q["passed"] / q["met"]
            entry["forward_transmission"] = _r(passes, 6)
            if passes < POLARIZER_CROSSED:
                s = surfaces[q["surface"]]
                diagnostics.append(
                    f"Polarizer '{el.name}' passes {100 * passes:.3g}% of the light that first meets it "
                    f"({share(q['met'])}): that light is polarized across its transmission axis "
                    f"({s.pol_axis_deg:g} deg). Turn transmission_axis_deg toward the light's polarization (a "
                    "monitor before it gives pol_angle_deg), or turn the light with a waveplate before it.")

    detectors: dict[str, dict[str, Any]] = {}
    for el in scene.elements:
        if el.type not in ("detector", "monitor"):
            continue
        hits = res.detector_hits.get(el.name)
        by_source = {}
        fiber_paths = None
        if hits is not None and len(scene.sources) > 1:
            # Chief paths belong to one source. Fit each once for both the source and the combined report.
            if "chief_Q" in hits and lit(hits):
                fiber_paths = wave.paraxial.path_couplings(hits)
            starts = np.array([res.chief_ray_ids[src.name] for src in scene.sources], dtype=np.int64)
            groups = native.source_rows(hits["ray"], starts)
            for index, (src, m) in enumerate(zip(scene.sources, groups, strict=True)):
                if m.size:
                    own = None if fiber_paths is None else [p for p in fiber_paths if p["source"] == index]
                    by_source[src.name] = detector_report({k: v[m] for k, v in hits.items()}, fields(res),
                                                          fiber_paths=own, interactive=interactive, quality=quality)
        mixed = sum(not src.get("dark", False) for src in by_source.values()) > 1
        entry = detectors[el.name] = (detector_report(hits, fields(res), mixed_sources=mixed,
                                                      fiber_paths=fiber_paths, interactive=interactive, quality=quality)
                                      if hits is not None else {"rays": 0, "power": 0.0})
        if el.fiber_port:
            t = el.fiber_port.end.transmission
            for result in (entry, *by_source.values()):
                block = result.get("wave")
                if block and block.get("coupled_power") is not None:
                    block.update(facet_transmission=round(t, 9), guided_power=_power(t * block["coupled_power"]))
        if by_source:
            entry["by_source"] = by_source
            if mixed:
                entry["wavefront_rms_waves"] = entry["wavefront_reference"] = None
                if any("wavefront_by_path" in source for source in by_source.values()):
                    entry["power_basis"] = "ray_counted"
                    entry.setdefault("power_note", "Power counts rays without interference. See by_source for each "
                                                   "source's wavefronts.")
        if hits is not None:
            diagnostics.extend(field_diagnostics(hits, res, el.name, entry))
        if res.ghost_order:
            entry["ghosts"] = ghost_report(hits, res.ghost_hits.get(el.name), res.ghost_order, surfaces,
                                           detector=el.name if el.type == "detector" else "", diagnostics=diagnostics)
        if el.pixel_um and hits is not None:
            px = el.pixel_um / 1000
            entry["pixel_um"] = el.pixel_um
            for d in [entry, *entry.get("by_source", {}).values()]:
                if d.get("centroid_mm") is None:  # dark: rays arrive without power, nothing to place in pixels
                    continue
                d["centroid_px"] = [_r(v / px, 2) for v in d["centroid_mm"]]
                d["rms_radius_px"] = _r(d["rms_radius_mm"] / px, 2)

    chief_rays = {}
    for src_name, rid in res.chief_ray_ids.items():
        m = res.seg_ray == rid
        order = np.argsort(res.seg_bounce[m], kind="stable")
        events = []
        for a, b, s, bounce, body in zip(res.seg_start[m][order], res.seg_end[m][order], res.seg_surface[m][order],
                                         res.seg_bounce[m][order], res.seg_blocker[m][order]):
            events.append({
                "bounce": int(bounce),
                "from_mm": [_r(v, 4) for v in a],
                "to_mm": [_r(v, 4) for v in b],
                "hits": surfaces[int(s)].name if int(s) >= 0 else None,
                "stopped_by": res.blockers[int(body)]["what"] if int(body) >= 0 else None,
                "length_mm": _r(np.linalg.norm(b - a), 4) if int(s) != -1 else None,
            })
        chief_rays[src_name] = events

    mech = mechanics.build(scene) if built is None else built
    hardware_start = len(diagnostics)
    diagnostics += mech["diagnostics"]
    if diagnostic_targets is not None:
        for index in range(hardware_start, len(diagnostics)):
            diagnostic_targets[index] = {"hardware": True}
    if defer_collisions or collisions == "skipped":
        clash = {"collisions": None, "bodies": {"mode": "pending" if defer_collisions else "skipped"}}
    else:
        clash = collision_check(scene, mech, diagnostics, diagnostic_targets, use_vendor=use_vendor,
                                collisions=collisions, prim=prim)
    chief_segments = [
        (a.tolist(), b.tolist(), surfaces[int(s)].element if int(s) >= 0 else None)
        for a, b, s in zip(chief_a, chief_b, res.seg_surface[chief_mask])
    ]
    blocked = sorted((b for b in res.blockers if b["rays"]), key=lambda b: -b["power"])
    ports = [name for name, info in detectors.items() if "port_power" in info.get("wave", {})]
    for b in blocked:
        if b["power"] < 5e-4 * total_power and not b["chief_ray_of"]:
            continue  # the far edge of a Gaussian beam: its rays are many, their power is not
        if diagnostic_targets is not None:
            role = b["role"].replace("_", " ").capitalize()
            diagnostic_targets[len(diagnostics)] = dict(element=b["element"], role=b["role"], part=b["part"],
                                                         summary=f"{role} stops {share(b['power'])}",
                                                         rays=b["rays"], chief=bool(b["chief_ray_of"]))
        text = f"{b['rays']} rays ({share(b['power'])}) are stopped by {b['what']}."
        if ports:
            text += (f" This ray-counted share ignores interference. For fringe power at '{ports[0]}', "
                     "read wave.port_power. Measure the blocked beam with a forward-facing monitor "
                     "set to direction: forward before the obstruction.")
        at = [i for i, x in enumerate(res.blockers) if x is b][0]  # where its rays stop, if segments were kept
        stops = res.seg_end[res.seg_blocker == at] if len(res.seg_blocker) else np.zeros((0, 3))
        text += mechanics.blocked_advice(b, mech, float(np.median(stops[:, 2])) if len(stops) else None)
        if b["chief_ray_of"]:
            text += f" This includes the chief ray of {', '.join(repr(n) for n in dict.fromkeys(b['chief_ray_of']))}."
        diagnostics.append(text)
    if not res.blocking:  # without blocking in the trace, at least say where the chief ray would have been stopped
        diagnostics += mechanics.blocked_chief_rays(scene, mech["shapes"], chief_segments)

    band = wavelength_mismatches(scene, reached)
    diagnostics += [b["message"] for b in band]
    if res.total_internal_reflections:
        diagnostics.append(f"{res.total_internal_reflections} total internal reflections occurred.")
    if res.stopped_at_bounce_limit:
        diagnostics.append(f"{res.stopped_at_bounce_limit} rays were still bouncing at the bounce limit.")
    # The sources with a linewidth: their coherence length c / FWHM, which weighs how their paths interfere.
    linewidths = {src.name: {"linewidth_mhz": _r(src.linewidth_mhz, 6), "line_shape": src.line_shape,
                        "coherence_length_mm": _r(src.coherence_length_mm, 6)}
             for src in scene.sources if src.linewidth_mhz is not None}

    report = quality.finish({
        "scene": scene.name,
        "device": res.device,
        "dtype": res.dtype,
        "rays_launched": launched,
        **({"power_balance": _power_balance(scene, res, diagnostics)} if "source_slot" in res.power_events else {}),
        **({"ghost_order": res.ghost_order} if res.ghost_order else {}),
        # a scene that names no polarization, traced as unpolarized light where a source's paths meet at a detector
        **({"unpolarized_interference": res.unpolarized_interference} if res.unpolarized_interference else {}),
        **({"sources": linewidths} if linewidths else {}),
        "rays_escaped": res.escaped,
        "rays_blocked": sum(b["rays"] for b in blocked),
        "blocked": [{"element": b["element"], "role": b["role"], "part": b["part"],
                     **({"piece": b["piece"]} if "piece" in b else {}), "rays": b["rays"],
                     "power": _r(b["power"]), "power_basis": "ray_counted",
                     "chief_ray_of": b["chief_ray_of"]} for b in blocked],
        "detectors": detectors,
        "elements": elements,
        "chief_rays": chief_rays,
        "mechanics": {**{k: mech[k] for k in ("table", "assemblies", "unmounted", "cages") if k in mech},
                      "collision_bodies": clash["bodies"]},
        "collisions": clash["collisions"],
        "parts_list": mechanics.parts_list(scene),
        **({"obstacles": [o["name"] for o in scene.obstacles]} if scene.obstacles else {}),
        **({"wavelength_mismatches": [{k: v for k, v in b.items() if k != "message"} for b in band]} if band else {}),
        "diagnostics": diagnostics,
    })
    if scene.physical_field is not None and not interactive and field_quality != "fast":
        from .physical import physical_optics

        measured = physical_optics(scene, result=res, **scene.physical_field).report
        report["physical"] = measured
        diagnostics.extend(f"Physical field at '{measured['detector']}': {msg}" for msg in measured["diagnostics"])
    fc = {el.name: el.fiber_port.report() for el in scene.elements if el.fiber_port}
    fc.update({src.name: src.fiber_port.report() for src in scene.sources
               if src.fiber_port and src.spectral_parent in (None, src.name)})
    if fc:
        report["fiber_ports"] = fc
    from ..mechanics import objectives

    barrels = {el.name: objectives.report(el) for el in scene.elements if objectives.is_objective(el)}
    if barrels:
        report["objectives"] = barrels
    return report
