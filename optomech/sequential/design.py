"""Native ordered tracing and export of centred prescriptions."""

import math
from dataclasses import asdict

from ..scene import SceneError
from .model import Prescription


def prescription_data(spec: Prescription) -> dict:
    """Canonical YAML/JSON form with radii in the direction of propagation."""
    data = {"kind": "sequential", **asdict(spec)}
    del data["_bench_json"]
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
        if spec.optimize.objectives:
            data["optimize"]["objectives"] = [
                {k: v for k, v in row.items() if v is not None} for row in data["optimize"]["objectives"]
            ]
        else:
            del data["optimize"]["objectives"]
    else:
        del data["optimize"]
    return data


class PreparedPrescription:
    """Compile a validated coaxial prescription once, with one column of indices per wavelength."""

    def __init__(self, spec: Prescription, *, rays: int = 200):
        import numpy as np

        from ..engine.packing import index_table
        from ..scene.sequential import validate_geometry

        if type(rays) is not int or not 1 <= rays <= 100_000_000:
            raise SceneError("rays must be an integer from 1 to 100000000 per wavelength")
        self.spec = spec
        self.scene = scene = validate_geometry(spec)
        self.rays = rays
        self.detector = scene.elements[-1].name
        self.chief_ray_ids = {s.name: i * rays for i, s in enumerate(scene.sources)}
        surfaces = scene.surfaces
        geometry = self._geometry(scene)
        indices = index_table(surfaces, np.array(spec.wavelengths_nm))
        self._tables = {}
        for i, source in enumerate(scene.sources):
            source.rays = rays
            table = np.column_stack((geometry, indices[:, i, :2]))
            table.flags.writeable = False
            self._tables[source.name] = table

    @staticmethod
    def _geometry(scene):
        return [(f.origin[0], f.curvature, f.aperture_radius) for f in scene.surfaces]

    def optimize(self, *, batch_size: int = 65536) -> tuple[Prescription, dict]:
        """Return a new prescription and convergence report. The prepared input stays fixed."""
        from .optimize import solve

        return solve(self, batch_size)

    def exit_pupil(self, wavelength_nm: float) -> dict:
        """Radial complex field for unit incident amplitude, referenced to the axial image point."""
        from .imaging import exit_pupil

        return exit_pupil(self, wavelength_nm)

    def imaging(self, *, samples: int = 128, defocus_mm=None, weights=None, field_deg=None) -> dict:
        """Scalar diffraction at the sensor. Optional field_deg gives horizontal and vertical incident angles."""
        from .imaging import imaging

        return imaging(self, samples=samples, defocus_mm=defocus_mm, weights=weights, field_deg=field_deg)

    def _run(self, source, batch_size: int, detailed: bool = False, image: tuple | None = None):
        from .._native import native, workers

        if type(batch_size) is not int or batch_size < 1:
            raise SceneError("batch_size must be a positive integer")
        return native.ordered_trace(self._tables[source.name], source.position[0], self.spec.entrance_pupil_mm,
                                    source.power, source.wavelength_nm, self.rays, min(batch_size, self.rays),
                                    workers(), self.chief_ray_ids[source.name], detailed, image)

    def trace(self, *, batch_size: int = 65536, detailed: bool = False) -> dict:
        """Summarize each wavelength. Optional ray rows are in global launch order within each source.

        Columns are detector-local x, y (mm), local dx, dy, dz, power, OPL (mm), zero-based
        terminal surface, and status (0 detected, 1 clipped, 2 missed, 3 TIR). For rejected
        rays only the terminal surface and status are meaningful.
        """
        if detailed and self.rays * len(self.scene.sources) > 5_000_000:
            raise SceneError("Detailed sequential output supports at most 5000000 rays across all wavelengths")
        rows = {}
        for source in self.scene.sources:
            hits, clipped, missed, tir, power, x, y, rms, opl, _, data = self._run(source, batch_size, detailed)
            block = {"wavelength_nm": source.wavelength_nm, "hits": hits, "clipped": clipped,
                     "missed": missed, "tir": tir, "power": power, "centroid_mm": [x, y] if power else None,
                     "rms_radius_mm": rms if power else None, "mean_opl_mm": opl if power else None}
            if detailed:
                block["rays"] = data
            rows[source.name] = block
        report = {"kind": "sequential", "name": self.spec.name, "entrance_pupil_mm": self.spec.entrance_pupil_mm,
                  "image_gap_mm": self.spec.lenses[-1].gap_after, "rays_per_wavelength": self.rays, "by_source": rows}
        if self.spec.optimize:
            report["warning"] = "Traced the fixed prescription. The optimize block was not applied."
        return report

    def accumulate_image(self, image: tuple, batch_size: int) -> float:
        """Supply detector pixels to the shared irradiance grid without storing hits."""
        return math.fsum(self._run(source, batch_size, image=image)[-2] for source in self.scene.sources)

    def irradiance(self, *, batch_size: int = 65536, **options) -> dict:
        """Geometric power per mm² with the same window and filters as bench irradiance."""
        from ..analysis.irradiance import irradiance

        return irradiance(self.scene, self, self.detector, batch_size=batch_size, **options)


def run_design(spec: Prescription, *, optimize: bool = False, imaging: bool = False,
               export_only: bool = False, rays: int = 200, batch_size: int = 65536,
               samples: int = 128, defocus_mm=None, weights=None, field_deg=None) -> tuple[Prescription, dict]:
    """Optimize when requested, then evaluate the chosen prescription."""
    if export_only:
        if optimize or imaging or defocus_mm is not None or weights is not None or field_deg is not None:
            raise SceneError("export_only cannot be combined with optimization or imaging")
        return spec, {"kind": "sequential", "name": spec.name, "entrance_pupil_mm": spec.entrance_pupil_mm,
                      "image_gap_mm": spec.lenses[-1].gap_after}
    prepared = PreparedPrescription(spec, rays=rays)
    if optimize:
        spec, solution = prepared.optimize(batch_size=batch_size)
        prepared = PreparedPrescription(spec, rays=rays)
    report = prepared.trace(batch_size=batch_size)
    if optimize:
        report.pop("warning", None)
        report["optimization"] = solution
    if imaging or defocus_mm is not None or weights is not None or field_deg is not None:
        report["imaging"] = prepared.imaging(samples=samples, defocus_mm=defocus_mm, weights=weights, field_deg=field_deg)
    return spec, report
