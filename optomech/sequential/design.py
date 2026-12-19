"""Run a sequential design request and remeasure optimized prescriptions on the native bench."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from ..analysis.measures import measure
from ..engine.trace import trace
from ..scene import SceneError, prescription_from_dict, scene_from_dict, set_rays
from .bench import to_bench
from .model import Prescription
from .optiland import analyze


def prescription_data(spec: Prescription) -> dict:
    """Canonical YAML/JSON form with radii in the direction of propagation."""
    data = {"kind": "sequential", **asdict(spec)}
    data["wavelengths_nm"] = list(spec.wavelengths_nm)
    data["lenses"] = list(data["lenses"])
    for row in data["lenses"]:
        for key in ("r1", "r2"):
            if math.isinf(row[key]):
                row[key] = ".inf"
    if spec.optimize:
        data["optimize"]["variables"] = [
            {"of": name, "vary": attr, "bounds": [lo, hi]} for name, attr, lo, hi in spec.optimize.variables
        ]
    else:
        del data["optimize"]
    return data


def _native_spots(spec: Prescription) -> dict:
    """Refuse a design whose apparent gain could come from losing part of the pupil."""
    scene = scene_from_dict(to_bench(spec))
    rays = 8192
    set_rays(scene, rays)
    hits = trace(scene, record_segments=False, ghost_order=0).detector_hits.get(scene.elements[-1].name)
    rows = []
    for nm in spec.wavelengths_nm:
        mask = hits["wavelength_nm"] == nm if hits is not None else np.empty(0, dtype=bool)
        count = int(mask.sum())
        if hits is None or count != rays:
            raise SceneError(f"native image at {nm:g} nm received {count}/{rays} rays. "
                             "Reduce entrance_pupil_mm or check diameters and spacing before optimizing")
        spot = measure({k: v[mask] for k, v in hits.items()}, "rms_radius_mm")[0]
        rows.append({"wavelength_nm": nm, "rms_spot_radius_mm": float(spot)})
    return {"rays_per_wavelength": rays, "wavelengths": rows,
            "rms_spot_mm": math.sqrt(sum(row["rms_spot_radius_mm"] ** 2 for row in rows) / len(rows))}


def run_design(spec: Prescription, *, optimize: bool = False, imaging: bool = False,
               export_only: bool = False) -> tuple[Prescription, dict]:
    if export_only and (optimize or imaging):
        raise SceneError("export_only cannot be combined with optimization or imaging")
    report: dict = {"kind": "sequential", "name": spec.name, "entrance_pupil_mm": spec.entrance_pupil_mm}
    if optimize:
        from .autodiff import optimize as solve

        plan = spec.optimize
        if plan is None:
            raise SceneError("add optimize.variables with of, vary and bounds to the sequential prescription")
        candidate, result = solve(spec, list(plan.variables), max_iterations=plan.max_iterations)
        # Validate exactly what will be written, including glass edges and rim clearances.
        candidate = prescription_from_dict(prescription_data(candidate))
        before, after = _native_spots(spec), _native_spots(candidate)
        if after["rms_spot_mm"] > before["rms_spot_mm"] + 1e-10:
            raise SceneError(f"native RMS spot increased from {before['rms_spot_mm']:.8g} to "
                             f"{after['rms_spot_mm']:.8g} mm. Narrow the optimization bounds")
        report["optimization"] = {**result, "native_before": before, "native_after": after}
        spec = candidate
    report["image_gap_mm"] = spec.lenses[-1].gap_after
    if not export_only:
        report.update(analyze(spec))
    if imaging:
        from .imaging import analyze_image

        report["imaging"] = analyze_image(spec)
    return spec, report
