"""Native ordered tracing and export of centred prescriptions."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from ..scene import SceneError, _is_number
from .model import Prescription

if TYPE_CHECKING:
    from .exchange import System


def prescription_data(spec: Prescription | System) -> dict:
    """Canonical YAML/JSON form with radii in the direction of propagation."""
    if not isinstance(spec, Prescription):
        return spec.data()
    data = {"kind": "sequential", **asdict(spec)}
    if inputs := data.pop("_barrel_inputs"):
        data.update(json.loads(inputs))
    del data["_bench_json"], data["_study_json"]
    if spec._study_json is not None:
        data["tolerancing"] = json.loads(spec._study_json)
    if spec.fields_deg:
        data["fields_deg"] = [list(pair) for pair in spec.fields_deg]
        data["field_weights"] = list(spec.field_weights or (1.,) * len(spec.fields_deg))
    else:
        del data["fields_deg"], data["field_weights"]
    data["wavelengths_nm"] = list(spec.wavelengths_nm)
    data["lenses"] = list(data["lenses"])
    for row in data["lenses"]:
        for key in ("conic1", "conic2", "asphere1", "asphere2"):
            if not row[key]:
                del row[key]
            elif key.startswith("asphere"):
                row[key] = list(row[key])
        for key in ("r1", "r2"):
            if math.isinf(row[key]):
                row[key] = ".inf"
    if spec.optimize:
        if plan := data["optimize"].pop("thermal_json"):
            data["optimize"]["thermal"] = json.loads(plan)
        if spec.optimize.focal_constraint is None:
            del data["optimize"]["focal_constraint"]
        else:
            data["optimize"]["focal_constraint"]["bounds"] = list(spec.optimize.focal_constraint.bounds)
        data["optimize"]["variables"] = [
            {"of": name, "vary": attr, "bounds": [lo, hi]} for name, attr, lo, hi in spec.optimize.variables
        ]
        if spec.optimize.objectives:
            data["optimize"]["objectives"] = [
                {k: v for k, v in row.items() if v is not None} for row in data["optimize"]["objectives"]
            ]
        else:
            del data["optimize"]["objectives"]
    else:
        del data["optimize"]
    return data


def _barrel_report(spec: Prescription) -> dict:
    if not spec._barrel_inputs:
        return {}
    from .._native import native

    return {"barrel": json.loads(native.barrel_report(json.dumps(prescription_data(spec))))}


def normalize_fields(fields_deg) -> tuple[tuple[float, float], ...]:
    """Ordered horizontal and vertical angle pairs for geometric evaluation."""
    if not isinstance(fields_deg, (list, tuple)) or not fields_deg:
        raise SceneError("Give fields_deg as a nonempty sequence of field angles")
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
           any(not _is_number(a) or abs(a) >= 90 for a in pair) for pair in fields_deg):
        raise SceneError("Give field_deg as two angles strictly between -90 and 90 degrees")
    return tuple((float(x), float(y)) for x, y in fields_deg)


class PreparedPrescription:
    """Compile an ordered prescription once, with one index table per wavelength."""

    def __init__(self, spec: Prescription | System, *, rays: int = 200):
        import numpy as np

        from ..engine.packing import index_table
        from ..scene.sequential import validate_geometry

        if type(rays) is not int or not 1 <= rays <= 100_000_000:
            raise SceneError("rays must be an integer from 1 to 100000000 per wavelength")
        from .surfaces import SurfaceTrace

        self.rays = rays
        self.surface_trace: SurfaceTrace | None = None
        self.spec: Prescription | System = spec
        if not isinstance(spec, Prescription):
            self.surface_trace = SurfaceTrace(spec, rays)
            self.spec = self.surface_trace.system
            self.detector = "image"
            self.chief_ray_ids = self.surface_trace.chief_ray_ids
            return
        self._scene = scene = validate_geometry(spec)
        self.detector = scene.elements[-1].name
        self.chief_ray_ids = {s.name: i * rays for i, s in enumerate(scene.sources)}
        surfaces = scene.surfaces
        geometry = self._geometry(scene)
        # Preserve the compact five-column table for spherical prescriptions.
        profiles = None
        if any(f.conic or f.asphere for f in surfaces):
            profiles = np.zeros((len(surfaces), 2+max(len(f.asphere) for f in surfaces)))
            for row, face in zip(profiles, surfaces, strict=True):
                row[:2] = face.conic, len(face.asphere)
                row[2:2+len(face.asphere)] = face.asphere
        indices = index_table(surfaces, np.array(spec.wavelengths_nm))
        self._tables = {}
        for i, source in enumerate(scene.sources):
            source.rays = rays
            table = np.column_stack((geometry, indices[:, i, :2]))
            if profiles is not None:
                table = np.column_stack((table, profiles))
            table.flags.writeable = False
            self._tables[source.name] = table

    @property
    def scene(self):
        if self.surface_trace is not None:
            raise SceneError("a general surface table has no equivalent air-spaced bench")
        return self._scene

    def focus(self, bounds_mm, *, batch_size=65536):
        """Find the best signed image gap in bounds and verify the selected position."""
        from .exchange import System
        from .surfaces import SurfaceTrace

        if self.spec.optimize is not None:
            raise SceneError("choose either an optimize plan or focus_gap_mm")
        trace = self.surface_trace
        if isinstance(self.spec, Prescription):
            trace = SurfaceTrace(System.from_native(self.spec), self.rays)
        assert trace is not None
        solved, result = trace.focus(bounds_mm, batch_size=batch_size)
        checked = SurfaceTrace(solved, self.rays).trace(None, batch_size=batch_size,
                                                        detailed=False, geometry_only=False)
        variance = 0.0
        for field in checked.get("fields", [checked]):
            if not field["field_weight"]:
                continue
            rows = list(field["by_source"].values())
            if any(row["incident_power"] and row["hits"] != self.rays for row in rows):
                raise SceneError("selected focus loses required rays")
            # Recompute at the chosen plane to avoid cancellation near perfect focus.
            active = [row for row in rows if row["power"]]
            total = math.fsum(r["power"] for r in active)
            center = [math.fsum(r["power"] * r["centroid_mm"][i] for r in active) / total for i in range(2)]
            variance += field["field_weight"] * math.fsum(
                r["power"] * (r["rms_radius_mm"]**2 + math.dist(r["centroid_mm"], center)**2)
                for r in active
            ) / total
        result.update(rms_mm=math.sqrt(variance / math.fsum(solved.field_weights)),
                      valid=True, feasible=True, converged=True)
        if isinstance(self.spec, Prescription) and self.spec._study_json is not None:
            # Focus changes only the image gap. Retain the original lens names used by study targets.
            last = replace(self.spec.lenses[-1], gap_after=solved.surfaces[-2].thickness)
            solved = replace(self.spec, lenses=(*self.spec.lenses[:-1], last))
        return solved, result

    @staticmethod
    def _geometry(scene):
        return [(f.origin[0], f.curvature, f.aperture_radius) for f in scene.surfaces]

    def optimize(self, *, batch_size: int = 65536, fields_deg=None,
                 strategy: str = "active-set", callback=None, history: bool = False,
                 draft_rays: int | None = None) -> tuple[Prescription | System, dict]:
        """Solve a copy, optionally seeding from a smaller generated pupil.

        The callback and history describe the final solve only. With draft_rays,
        report["draft"] records the seed decision and any fallback reason.
        """
        from copy import deepcopy

        from .optimize import solve
        from .surface_optimize import solve as solve_surfaces

        if callback is not None and not callable(callback):
            raise SceneError("callback must be callable")
        if type(history) is not bool:
            raise SceneError("history must be a boolean")
        if isinstance(self.spec, Prescription) and self.spec.optimize and self.spec.optimize.thermal_json:
            from .._native import native, workers
            from ..geometric import _material, _part
            from ..scene.sequential import prescription_from_dict

            if callback is not None or history or draft_rays is not None or strategy != "active-set":
                raise SceneError("thermal design uses its own bounded search without callbacks, history or draft rays")
            fields = [] if fields_deg is None else normalize_fields(fields_deg)
            try:
                solved_json, summary = native.design_barrel(
                    json.dumps(prescription_data(self.spec)), _part, _material, self.rays, fields, workers())
            except ValueError as exc:
                raise SceneError(str(exc)) from None
            return prescription_from_dict(json.loads(solved_json)), json.loads(summary)
        events = []

        def observe(event):
            plan = self.spec.optimize
            if isinstance(plan, dict):
                bounds = [v["bounds"] for v in plan["variables"]]
            else:
                assert plan is not None
                bounds = [v[2:] for v in plan.variables]
            event["active_bounds"] = [i for i, (v, limits) in enumerate(zip(event["values"], bounds, strict=True))
                                      if v in limits]
            if history:
                events.append(deepcopy(event))
            if callback is not None:
                callback(deepcopy(event))

        listener = observe if history or callback is not None else None
        solver = solve_surfaces if self.surface_trace is not None else solve
        start = self
        if draft_rays is not None:
            from .warm_start import warm_start

            start, draft = warm_start(self, draft_rays, batch_size, fields_deg, strategy)
        solved, report = solver(start, batch_size, fields_deg, strategy, callback=listener)
        if fields_deg is not None and not isinstance(solved, Prescription):
            grid = normalize_fields(fields_deg)
            solved = replace(solved, fields_deg=[list(f) for f in grid], field_weights=[1.] * len(grid))
        if draft_rays is not None:
            report["draft"] = draft
        if history:
            report["history"] = events
        return solved, report

    def exit_pupil(self, wavelength_nm: float) -> dict:
        """Complex pupil field, sampled in 2D for a surface table or radially for singlets."""
        if self.surface_trace is not None:
            from .surface_imaging import exit_pupil as surface_pupil

            return surface_pupil(self, wavelength_nm)
        from .imaging import exit_pupil

        return exit_pupil(self, wavelength_nm)

    def imaging(self, *, samples: int = 128, defocus_mm=None, weights=None, field_deg=None) -> dict:
        """Scalar diffraction at the sensor. Optional field_deg gives horizontal and vertical incident angles."""
        if self.surface_trace is not None:
            from .surface_imaging import imaging as surface_imaging

            return surface_imaging(self, samples=samples, defocus_mm=defocus_mm, weights=weights, field_deg=field_deg)
        from .imaging import imaging

        return imaging(self, samples=samples, defocus_mm=defocus_mm, weights=weights, field_deg=field_deg)

    def _run(self, source, batch_size: int, detailed: bool = False, image: tuple | None = None,
             field_deg=(0., 0.), geometry_only=False):
        from .._native import native, workers

        if type(batch_size) is not int or batch_size < 1:
            raise SceneError("batch_size must be a positive integer")
        return native.ordered_trace(self._tables[source.name], source.position[0], self.spec.entrance_pupil_mm,
                                    source.power, source.wavelength_nm, self.rays, min(batch_size, self.rays),
                                    workers(), self.chief_ray_ids[source.name], detailed, image, field_deg,
                                    geometry_only)

    def trace_fields(self, fields_deg, *, batch_size: int = 65536, detailed: bool = False,
                     geometry_only: bool = False) -> dict:
        """Trace each (horizontal, vertical) field in degrees with the same pupil and lens tables."""
        if self.surface_trace is not None:
            return self.surface_trace.trace(fields_deg, batch_size=batch_size, detailed=detailed,
                                            geometry_only=geometry_only, multiple=True)
        angles = normalize_fields(fields_deg)
        if detailed and len(angles) * self.rays * len(self.scene.sources) > 5_000_000:
            raise SceneError("Detailed sequential output supports at most 5000000 rays across all fields")
        return {"kind": "sequential", "name": self.spec.name,
                "fields": [self.trace(batch_size=batch_size, detailed=detailed, field_deg=f,
                                      geometry_only=geometry_only) for f in angles]}

    def trace(self, *, batch_size: int = 65536, detailed: bool = False, field_deg=None,
              geometry_only: bool = False) -> dict:
        """Summarize each wavelength. Optional ray rows are in global launch order within each source.

        Columns are detector-local x, y (mm), local dx, dy, dz, power, OPL (mm), zero-based
        terminal surface, and status (0 detected, 1 clipped, 2 missed, 3 TIR, 4 aiming failed). For rejected
        rays only the terminal surface and status are meaningful. Geometry-only
        summaries weight each surviving ray equally and omit power and OPL.
        """
        if self.surface_trace is not None:
            return self.surface_trace.trace(None if field_deg is None else [field_deg], batch_size=batch_size,
                                            detailed=detailed, geometry_only=geometry_only)
        assert isinstance(self.spec, Prescription)
        if type(geometry_only) is not bool or (geometry_only and detailed):
            raise SceneError("geometry_only must be a boolean and requires summary output")
        if detailed and self.rays * len(self.scene.sources) > 5_000_000:
            raise SceneError("Detailed sequential output supports at most 5000000 rays across all wavelengths")
        if field_deg is None and self.spec.fields_deg:
            return self.trace_fields(self.spec.fields_deg, batch_size=batch_size, detailed=detailed,
                                     geometry_only=geometry_only)
        field = (0., 0.) if field_deg is None else normalize_fields([field_deg])[0]
        rows = {}
        for source in self.scene.sources:
            hits, clipped, missed, tir, power, x, y, rms, opl, _, data = self._run(
                source, batch_size, detailed, field_deg=field, geometry_only=geometry_only)
            block = {"wavelength_nm": source.wavelength_nm, "hits": hits, "clipped": clipped,
                     "missed": missed, "tir": tir, "power": power, "centroid_mm": [x, y] if power else None,
                     "rms_radius_mm": rms if power else None, "mean_opl_mm": opl if power else None}
            if geometry_only:
                block["power"] = block["mean_opl_mm"] = None
            if detailed:
                block["rays"] = data
            rows[source.name] = block
        report = {"kind": "sequential", "name": self.spec.name, "entrance_pupil_mm": self.spec.entrance_pupil_mm,
                  "image_gap_mm": self.spec.lenses[-1].gap_after, "rays_per_wavelength": self.rays, "by_source": rows}
        if isinstance(self.spec, Prescription):
            report.update(_barrel_report(self.spec))
        if geometry_only:
            report["geometry_only"] = True
        if field_deg is not None:
            from .._native import native

            report["field_deg"] = list(field)
            metrics = native.ordered_aberrations(list(self._tables.values()), self.scene.sources[0].position[0],
                                                  self.spec.entrance_pupil_mm, field)
            for row, data in zip(rows.values(), metrics, strict=True):
                row["aberrations"] = data
        if self.spec.optimize:
            report["warning"] = "Traced the fixed prescription. The optimize block was not applied."
        return report

    def accumulate_image(self, image: tuple, batch_size: int) -> float:
        """Supply detector pixels to the shared irradiance grid without storing hits."""
        if self.surface_trace is not None:
            return self.surface_trace.accumulate_image(image, batch_size)
        return math.fsum(self._run(source, batch_size, image=image)[-2] for source in self.scene.sources)

    def irradiance(self, *, batch_size: int = 65536, **options) -> dict:
        """Geometric power per mm² with the same window and filters as bench irradiance."""
        from ..analysis.irradiance import irradiance

        if self.surface_trace is not None:
            return self.surface_trace.irradiance(batch_size=batch_size, **options)
        return irradiance(self.scene, self, self.detector, batch_size=batch_size, **options)


def run_design(spec: Prescription | System, *, optimize: bool = False, imaging: bool = False,
               export_only: bool = False, rays: int = 200, batch_size: int = 65536, geometry_only: bool = False,
               samples: int = 128, defocus_mm=None, weights=None, field_deg=None, fields_deg=None,
               strategy: str | None = None, focus_gap_mm=None, configurations=None,
               aiming: str | None = None, draft_rays: int | None = None) -> tuple[Prescription | System, dict]:
    """Optimize when requested, then evaluate the chosen prescription."""
    if aiming is not None:
        if isinstance(spec, Prescription):
            if aiming != "paraxial":
                from .exchange import System

                if optimize and spec._study_json is not None:
                    raise SceneError("iterative focus cannot preserve a singlet tolerancing study. "
                                     "Use paraxial focus or provide a surface table with surface study targets")
                if spec.optimize:
                    raise SceneError("use surface YAML with surface variables to optimize with iterative aiming")
                spec = replace(System.from_native(spec), aiming=aiming)
        else:
            spec = replace(spec, aiming=aiming)
    if draft_rays is not None and (not optimize or focus_gap_mm is not None):
        raise SceneError("draft_rays requires optimization with a variable plan")
    if strategy is not None and not optimize:
        raise SceneError("Selecting a sequential strategy requires optimization")
    requested_image = imaging or defocus_mm is not None or weights is not None or field_deg is not None
    if type(geometry_only) is not bool or (geometry_only and (optimize or requested_image or export_only)):
        raise SceneError("geometry_only must be a boolean and requires a fixed trace without imaging or export_only")
    if configurations is not None:
        if optimize or export_only or requested_image or focus_gap_mm is not None:
            raise SceneError("configurations require a fixed geometric trace")
        return spec, trace_configurations(spec, configurations, rays=rays, batch_size=batch_size,
                                          geometry_only=geometry_only, fields_deg=fields_deg)
    if focus_gap_mm is not None:
        if not optimize or strategy or fields_deg is not None:
            raise SceneError("focus_gap_mm needs optimization with the prescription fields and no strategy")
    if export_only:
        if not isinstance(spec, Prescription):
            raise SceneError("bench export requires an air-spaced singlet prescription")
        if fields_deg is not None:
            raise SceneError("export_only cannot be combined with field tracing")
        if optimize or requested_image:
            raise SceneError("export_only cannot be combined with optimization or imaging")
        return spec, {"kind": "sequential", "name": spec.name, "entrance_pupil_mm": spec.entrance_pupil_mm,
                      "image_gap_mm": spec.lenses[-1].gap_after, **_barrel_report(spec)}
    prepared = PreparedPrescription(spec, rays=rays)
    if optimize:
        if focus_gap_mm is not None:
            spec, solution = prepared.focus(focus_gap_mm, batch_size=batch_size)
        else:
            spec, solution = prepared.optimize(batch_size=batch_size, fields_deg=fields_deg,
                                               strategy="active-set" if strategy is None else strategy, draft_rays=draft_rays)
        prepared = PreparedPrescription(spec, rays=rays)
    report = (prepared.trace(batch_size=batch_size, geometry_only=geometry_only) if fields_deg is None
              else prepared.trace_fields(fields_deg, batch_size=batch_size, geometry_only=geometry_only))
    if optimize:
        report.pop("warning", None)
        for row in report.get("fields", [report]):
            row.pop("warning", None)
        report["optimization"] = solution
    if requested_image:
        report["imaging"] = prepared.imaging(samples=samples, defocus_mm=defocus_mm, weights=weights, field_deg=field_deg)
    return spec, report


def trace_configurations(spec: Prescription | System, configurations: dict, *, rays: int = 200,
                         batch_size: int = 65536, geometry_only: bool = False, fields_deg=None) -> dict:
    """Trace named absolute surface overrides, each relative to the input prescription."""
    from .exchange import System

    if not isinstance(configurations, dict) or not configurations:
        raise SceneError("configurations must map nonempty names to surface changes")
    system = System.from_native(spec) if isinstance(spec, Prescription) else spec
    cases = {}
    for name, changes in configurations.items():
        if not isinstance(name, str) or not name.strip():
            raise SceneError("configuration names must be nonempty strings")
        try:
            prepared = PreparedPrescription(system.configured(changes), rays=rays)
            options: dict = dict(batch_size=batch_size, geometry_only=geometry_only)
            cases[name] = (prepared.trace(**options) if fields_deg is None
                           else prepared.trace_fields(fields_deg, **options))
        except SceneError as exc:
            raise SceneError(f"configuration {name!r}: {exc}") from None
    return {"kind": "sequential-configurations", "name": system.name, "configurations": cases}
