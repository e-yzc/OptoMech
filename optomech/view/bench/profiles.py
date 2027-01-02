"""Local transverse beam profiles for saved and draft detector or monitor traces."""

from __future__ import annotations

import numpy as np

from ... import wave
from ...analysis.irradiance import irradiance
from ...analysis.report import _power, field_limit, fields
from ...engine.trace import TraceResult, trace
from ...scene import Scene, SceneError
from ..shared.render import beam_hits, beam_report


def field_power_report(hits: dict, *, visibility: bool = False, groups: list[wave.Beamlets] | None = None) -> dict:
    """Measure power as in beam_report without fitting a beam or computing diagnostics."""
    if groups is None:
        groups = wave.groups(hits)
    direction = "forward" if (hits["dir"][hits["power"] > 0, 2] > 0).any() else "backward"
    ray_power = _power(hits["power"].sum())
    lit = [b for b in groups if b.power > 1e-300]
    if not lit:
        return {"power": ray_power, "wave": {}, "direction": direction}
    reason = field_limit(groups)
    if reason:
        return {"power": None, "wave": {"skipped": reason}, "direction": direction}
    paths = max(wave.path_count(b) for b in lit)
    if paths < 2:
        return {"power": ray_power, "wave": {}, "direction": direction}
    power = _power(wave.port_power(hits, groups)[0])
    info = {"port_power": power, "paths": paths}
    if visibility:
        info["visibility"] = round(float(wave.visibility(hits, groups)[0]), 4)
    return {"power": power, "ray_power": ray_power, "direction": direction, "wave": info}


def physical_profile(scene: Scene, detector: str, source: str | None, direction: str, *, preview: bool) -> dict:
    """Use the selected plane's physical grid, keeping solver metrics at native resolution."""
    from ...analysis.physical import physical_optics

    if not source:
        raise SceneError("Choose one Gaussian or collimated source for physical optics.")
    if direction != "forward":
        raise SceneError("Physical optics requires forward crossings.")
    selected = scene.with_direction(detector, direction, configure=True)
    spec = scene.physical_field or {}
    if spec.get("source") != source or spec.get("detector") != detector:
        spec = {}
    samples = spec.get("samples", 512)
    # The drawing trace may be capped or missing path links. Let the solver
    # record complete histories for the selected monitor crossing.
    result = physical_optics(selected, detector, source=source, width_mm=spec.get("width_mm"),
                             output_width_mm=spec.get("output_width_mm"), solver=spec.get("solver", "auto"),
                             samples=min(128, samples) if preview else samples, padding=spec.get("padding", 2))
    report = result.report
    power = report["power"]
    out = dict(model="physical", direction=direction, solver=report["model"], samples=report["samples"],
               power=power, peak_per_mm2=report["peak_irradiance"], diagnostics=report["diagnostics"],
               wave=dict(paths=len(report["paths"]) if "paths" in report else 1, beam_diameter_mm=report.get("d4sigma_mm"),
                         coupling=report.get("coupling"), coupled_power=report.get("coupled_power")))
    if power <= 1e-12 * report.get("incoherent_power", 0):
        return {**out, "dark": True, "message": "Too little light to normalize a physical profile reliably."}
    image = result.irradiance
    n = len(image)
    width = report["width_mm"]
    center = 0.
    # Bound the JSON payload and cached display even on a 2048² solver grid.
    block = (n + 511) // 512
    if block > 1:
        side = (n + block - 1) // block
        extra = side * block - n
        image = np.pad(image, (extra // 2, extra - extra // 2)).reshape(side, block, side, block).mean((1, 3))
        center = extra % 2 * width / (2 * n)
        width *= side * block / n
    return {**out, "size_mm": [width, width], "center_mm": [center, center],
            "image": (image / image.max()).round(7).tolist()}


def profile(scene: Scene, result: TraceResult, detector: str, source: str | None,
            direction: str, model: str, *, samples: int = 181) -> dict:
    """Return a peak-normalized grid with local coordinates and independent power measurements."""
    _, effective = scene.detector_direction(detector, direction)
    if model == "rays":
        # Fit the histogram to the recorded hits, including at small foci. Keep an
        # explicit aperture window for empty and degenerate (single-point) spots.
        window = {}
        hits = result.detector_hits.get(detector)
        if hits is not None:
            mask = hits["power"] > 0
            if effective != "both":
                mask &= hits["dir"][:, 2] > 0 if effective == "forward" else hits["dir"][:, 2] < 0
            if source in result.chief_ray_ids:
                first = result.chief_ray_ids[source]
                count = next(s.rays for s in scene.sources if s.name == source)
                mask &= (hits["ray"] >= first) & (hits["ray"] < first + count)
            if mask.any():
                xy = np.column_stack((hits["x"][mask], hits["y"][mask]))
                width = float(np.ptp(xy, axis=0).max()) * 1.1
                if width > 0:
                    window = {"center_mm": ((xy.max(axis=0) + xy.min(axis=0)) / 2).tolist(), "size_mm": [width, width]}
        grid = irradiance(scene, result, detector, source=source, direction=direction, bins=(49, 49), **window)
        peak = grid["peak_power_per_mm2"]
        image = np.asarray(grid["irradiance_per_mm2"])
        return {"model": model, "direction": effective, "power": grid["selected_power"],
                "peak_per_mm2": peak, "size_mm": grid["size_mm"], "center_mm": grid["center_mm"],
                "image": (image / (peak or 1)).tolist()}
    if model != "field":
        raise SceneError("Choose field or rays.")
    # As in the beam CLI, select the direction before assigning beamlets.
    selected = scene.with_direction(detector, direction)
    if selected is not scene:
        result = trace(selected, wave=True)
    hits = beam_hits(selected, result, detector, source)
    moving = samples < 181
    groups = fields(result).groups(hits)
    report = (field_power_report(hits, visibility=True, groups=groups) if moving
              else beam_report(hits, result, detector, source))
    out = {"model": model, **report}
    info = report["wave"]
    if "skipped" in info:
        return {**out, "message": info["skipped"]}
    if info.get("port_power", 1) <= report.get("ray_power", 0) * 1e-12:
        return {**out, "message": "Dark port. The field is too weak to normalize a profile reliably."}
    beam = groups[0]
    try:
        # A preview only needs the image window. Keep its position moments
        # distinct from the full measurement of the beam and its gradients.
        final = 32 if samples <= 65 else 64 if moving else 128
        mo = wave.moments(beam, final=final, grad=False)
        half = float(3.2 * np.sqrt(mo.x2).max())
        cx, cy = map(float, mo.centre)
        image = wave.intensity(beam, cx, cy, half, half, samples)
    except wave.FieldError as exc:
        return {**out, "message": str(exc)}
    if not np.isfinite(image).all() or not half > 0:
        return {**out, "message": "The field could not be resolved at this plane."}
    return {**out, "center_mm": [cx, cy], "size_mm": [2 * half, 2 * half], "image": image.round(7).tolist()}
