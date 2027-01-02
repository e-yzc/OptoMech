"""Compare plane powers in scene units. A monitor counts each crossing, including returns."""

from __future__ import annotations

import math

from ...analysis.irradiance import irradiance
from ...engine.trace import TraceResult, trace
from ...scene import Scene, SceneError
from ..shared.render import beam_hits
from .profiles import field_power_report


def throughput(scene: Scene, result: TraceResult, source: str | None = None, reference: str | None = None,
               direction: str = "both", model: str = "rays", *, moving: bool = False) -> dict:
    """Relative to launch or a plane. Moving and settled views use the same exact power."""
    if model not in ("rays", "field"):
        raise SceneError("Choose rays or field.")
    if direction not in ("both", "forward", "backward"):
        raise SceneError("Choose both, forward or backward.")
    sources = [s for s in scene.sources if source is None or s.name == source]
    if not sources:
        raise SceneError(f"Unknown source '{source}'.")
    if model == "field" and (source is None or not sources[0].wave):
        raise SceneError("Select a Gaussian source or a collimated source with diffraction enabled.")
    launched = sum(s.power for s in sources)
    if not math.isfinite(launched):
        raise SceneError("Combined launch power overflowed. Reduce source power.")

    planes = [e for e in scene.elements if e.type in ("detector", "monitor")]
    if reference is not None and not any(e.name == reference for e in planes):
        raise SceneError(f"'{reference}' is not a detector or monitor in this scene.")
    # Beamlets must be assigned after direction selection. Combine all overrides in one trace.
    selected = scene
    rows: list[dict] = []
    for plane in planes:
        _, effective = scene.detector_direction(plane.name, "both")
        if effective == "both" and direction != "both":
            effective = direction
            if model == "field":
                selected = selected.with_direction(plane.name, direction)
        rows.append({"name": plane.name, "type": plane.type, "direction": effective})
    if selected is not scene:
        result = trace(selected, wave=True)

    for row in rows:
        name = row["name"]
        if model == "rays":
            # A single bin reuses the profile's hit filters and includes all recorded power.
            grid = irradiance(scene, result, name, bins=(1, 1), source=source, direction=row["direction"])
            row["power"] = grid["selected_power"]
        else:
            try:
                hits = beam_hits(selected, result, name, source)
                report = field_power_report(hits)
                row["power"] = report["power"]
                row["direction"] = report["direction"]
                if report["power"] is None:
                    row["message"] = report["wave"]["skipped"]
            except SceneError as exc:
                message = str(exc)
                if "both directions" in message:
                    message = "Light crosses in both directions. Select forward or backward crossings."
                row.update(power=None, message=message)

    return relative_to({"model": model, "source": source, "direction": direction,
                        "launched_power": launched, "rows": rows}, reference)


def relative_to(reading: dict, reference: str | None) -> dict:
    """Change the reference without recomputing interference or modifying cached powers."""
    rows = [dict(row) for row in reading["rows"]]
    if reference is not None and not any(row["name"] == reference for row in rows):
        raise SceneError(f"'{reference}' is not a detector or monitor in this scene.")
    base = next((r["power"] for r in rows if r["name"] == reference), reading["launched_power"])
    for row in rows:
        power = row["power"]
        ratio = power / base if base and power is not None else None
        if ratio is not None and not math.isfinite(ratio):
            raise SceneError("Power ratio overflowed. Choose a stronger reference.")
        row.update(throughput=ratio, loss_db=-10 * math.log10(ratio) if ratio else None)
    return {**reading, "reference": reference, "reference_power": base, "rows": rows}
