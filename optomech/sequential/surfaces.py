"""Prepare arbitrary ordered interfaces for the native ray and pixel kernels."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

import numpy as np

from .._native import native, workers
from ..scene.model import Aperture, Element, Scene, Source, Surface
from ..scene.values import SceneError
from .exchange.materials import dispersion_report
from .exchange.model import Face, System


def _weight(face: Face, i: int) -> float:
    override = face.reflectance if face.mirror else face.transmittance
    if override is not None:
        return override
    if face.coating and face.coating.upper() != "FRESNEL":
        raise SceneError(f"surface {i}: coating {face.coating!r} needs a scalar power coefficient")
    return -1.0


def _index(face: Face, wavelength: float, i: int) -> float:
    try:
        n = face.index(wavelength)
        if not math.isfinite(n) or n <= 0:
            raise ValueError("invalid refractive index")
        return n
    except (ValueError, ArithmeticError, KeyError) as exc:
        raise SceneError(f"surface {i} at {wavelength:g} nm: {exc}") from None


def _launch_depth(face: Face, pupil: float) -> float:
    """Start before the most negative sag within the first clear aperture."""
    radius = face.semi_diameter or pupil / 2
    # The conic sag denominator is at least one wherever the surface is real.
    # Keeping only negative terms bounds the depth even for a nonmonotonic sag.
    try:
        # For separable biconics, x² + y² <= radius² bounds both terms together.
        depth = max(0.0, -1 / face.radius, -1 / (face.radius_y or math.inf)) * radius**2
        for order, coefficient in enumerate([face.a2, *face.asphere], 1):
            if coefficient < 0:
                depth -= coefficient * radius ** (2 * order)
        if math.isfinite(depth):
            return max(10.0, radius, depth + 1.0)
    except OverflowError:
        pass
    raise SceneError("first surface sag exceeds the supported launch range")


class SurfaceTrace:
    """An immutable snapshot of the surface geometry, with one index table per wavelength."""

    def __init__(self, system: System, rays: int, *, force_frames: bool = False):
        self.system = spec = replace(deepcopy(system))
        from .design import normalize_fields

        self.fields = normalize_fields(spec.fields_deg)
        self.rays = rays
        obj, image = spec.surfaces[0], spec.surfaces[-1]
        for i, face in ((0, obj), (len(spec.surfaces) - 1, image)):
            if (
                not math.isinf(face.radius)
                or face.conic
                or face.a2
                or face.asphere
                or face.mirror
                or face.coordinate_break
            ):
                raise SceneError(f"surface {i}: only plane object and image surfaces are supported")
            if face.coating or face.transmittance is not None or face.reflectance is not None:
                raise SceneError(f"surface {i}: a coating needs an optical interface")
        if obj.thickness <= 0 or obj.transformed or obj.semi_diameter is not None:
            raise SceneError("use a positive object distance or infinity and an unrestricted centered object")
        if image.material is not None or image.thickness:
            raise SceneError("the image plane must terminate the prescription")
        stops = [i for i, s in enumerate(spec.surfaces) if s.stop]
        if len(stops) != 1:
            raise SceneError("surface tracing requires an explicit aperture stop")
        self.stop = stops[0]
        self.iterative = spec.aiming == "iterative"
        stop_radius = spec.surfaces[self.stop].semi_diameter
        if self.iterative and spec.aiming_reference == "stop" and not stop_radius:
            raise SceneError("iterative aiming requires a finite semi_diameter on the stop")
        self.pupil = spec.entrance_pupil_mm
        if self.pupil is None:
            if self.stop != 1 or not stop_radius:
                raise SceneError("specify entrance_pupil_mm for this stop")
            self.pupil = 2 * stop_radius

        self.numbers = []
        frames = []
        rows = []
        vertex = 0.0
        transformed = False
        for i, (s, (position, rotation)) in enumerate(zip(spec.surfaces[1:], spec.frames(), strict=True), 1):
            if s.coordinate_break or s.transformed:
                if i <= self.stop and not self.iterative:
                    raise SceneError(f"surface {i}: coordinate changes must follow the aperture stop")
                transformed = True
            if not s.coordinate_break:
                if (s.asphere or s.a2) and s.semi_diameter is None:
                    raise SceneError(f"surface {i}: polynomial asphere needs a finite semi_diameter")
                frames.append([*position, *rotation.T.ravel()])
                self.numbers.append(i)
                rows.append(
                    [vertex, 1 / s.radius, s.semi_diameter or math.inf, 0.0, 0.0, s.conic, len(s.asphere), *s.asphere]
                )
            vertex += s.thickness
        self.frames = frames if transformed or force_frames else []
        self.image_frame = frames[-1]
        self.stop_index = self.numbers.index(self.stop)
        faces = [spec.surfaces[i] for i in self.numbers]
        self.shapes = [
            (1 / s.radius_y if s.radius_y is not None else None, s.conic_y, s.inner_radius,
             s.spider_vanes, s.spider_width, *s.spider_offset_mm)
            for s in faces
        ] if any(s.extended for s in faces) else []
        split = any(s.radius_y is not None for s in faces[:self.stop_index])
        self.a2 = [s.a2 for s in faces]
        self.mirror = [s.mirror for s in faces]
        self.throughput = [_weight(s, i) for i, s in zip(self.numbers, faces)]
        self.distance = obj.thickness
        self.launch = -_launch_depth(faces[0], self.pupil) if math.isinf(self.distance) else -self.distance
        width = max(map(len, rows))
        geometry = np.array([row + [0.0] * (width - len(row)) for row in rows], dtype=np.float64)
        self.tables = []
        self.pupils = []
        self.pupils_y = []
        for wavelength in spec.wavelengths_nm:
            table = geometry.copy()
            n = _index(obj, wavelength, 0)
            for row, i, face in zip(table, self.numbers, faces, strict=True):
                row[3] = n
                if not face.mirror and face is not image:
                    n = _index(face, wavelength, i)
                row[4] = n
            table.flags.writeable = False
            self.tables.append(table)
            try:
                self.pupils.append(native.ordered_pupil_z(table, self.stop_index, self.a2, self.mirror))
                if split:
                    meridian = table.copy()
                    for r, s in zip(meridian, faces, strict=True):
                        if s.radius_y is not None:
                            r[1] = 1 / s.radius_y
                    self.pupils_y.append(native.ordered_pupil_z(meridian, self.stop_index, self.a2, self.mirror))
            except ValueError as exc:
                raise SceneError(f"entrance pupil at {wavelength:g} nm: {exc}") from None
        total = math.fsum(spec.wavelength_weights)
        self.powers = [w / total for w in spec.wavelength_weights]
        self.chief_ray_ids = {f"source_{i + 1}": i * rays for i in range(len(self.tables))}
        self.aiming_radius_mm = stop_radius if spec.aiming_reference == "stop" else None
        if self.iterative:
            self._target_radius()

    def _target_radius(self):
        if self.aiming_radius_mm is None and self.system.aiming_reference == "marginal":
            try:
                self.aiming_radius_mm = native.ordered_stop_radius(
                    self.tables[self.system.primary - 1], self.stop_index, self.a2, self.mirror,
                    self.launch, self.distance, self.pupil, self.frames, self.shapes,
                )
            except ValueError as exc:
                raise SceneError(f"marginal aiming reference: {exc}") from None
        return self.aiming_radius_mm or 0.0

    def _points(self, i, field, xy):
        from .design import normalize_fields

        if type(i) is not int or not 0 <= i < len(self.tables):
            raise SceneError("expected a zero-based wavelength index")
        try:
            points = np.ascontiguousarray(xy, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise SceneError("expected numeric pupil coordinates") from exc
        if points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 5_000_000:
            raise SceneError("expected 1 to 5000000 normalized pupil coordinate pairs")
        return normalize_fields([field])[0], points

    def sample(self, i, field, xy):
        """Trace normalized pupil points in order with unit total incident power."""
        field, points = self._points(i, field, xy)
        return self.run(i, field, 65536, detailed=True, incident=1.0, samples=points)[-1]

    def aim(self, i, field, xy):
        """Solve normalized stop targets, independently of the configured trace mode.

        Entrance coordinates are offsets from the paraxial chief at the
        entrance pupil. The physical trace can still clip a converged ray.
        """
        field, points = self._points(i, field, xy)
        data = self.run(i, field, 65536, samples=points, aim_detail=True)
        statuses = np.array(
            ["success", "invalid_launch", "probe_failed", "singular", "stalled", "iteration_limit"], dtype=object
        )
        return dict(
            entrance_xy_mm=data[:, :2],
            stop_xy_mm=data[:, 2:4],
            residual_mm=data[:, 4],
            iterations=data[:, 5].astype(int),
            converged=data[:, 6] == 0,
            status=statuses[data[:, 6].astype(int)],
            initial_status=statuses[data[:, 7].astype(int)],
            first_failed_surface=np.array([0, *self.numbers])[data[:, 8].astype(int)],
            recovered=(data[:, 6] == 0) & (data[:, 7] != 0),
        )

    def run(
        self,
        i,
        field,
        batch_size,
        *,
        geometry_only=False,
        detailed=False,
        image=None,
        incident=None,
        samples=None,
        aim_detail=False,
        aim_stats=None,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise SceneError("batch_size must be a positive integer")
        power = self.powers[i] if incident is None else incident
        count = self.rays if samples is None else len(samples)
        iterative = self.iterative or aim_detail
        try:
            result = native.ordered_trace(
                self.tables[i],
                self.launch,
                self.pupil,
                power,
                self.system.wavelengths_nm[i],
                count,
                min(batch_size, count),
                workers(),
                i * self.rays,
                detailed,
                image,
                field,
                geometry_only,
                self.distance,
                self.stop_index,
                self.a2,
                self.mirror,
                self.throughput,
                self.frames,
                iterative,
                samples,
                aim_detail,
                shapes=self.shapes,
                aiming_radius=self._target_radius() if iterative else 0.0,
            )
        except ValueError as exc:
            raise SceneError(str(exc)) from None
        if iterative:
            result, failed, iterations, residual, data, recovered = result
            if aim_detail:
                return data
            if aim_stats is not None:
                aim_stats.update(
                    converged=count - failed,
                    recovered=recovered,
                    failed=failed,
                    max_iterations=iterations,
                    max_residual_mm=residual if failed < count else None,
                )
        return result

    def trace(self, fields, *, batch_size, detailed, geometry_only, multiple=False):
        from .design import normalize_fields

        if type(geometry_only) is not bool or (geometry_only and detailed):
            raise SceneError("geometry_only must be a boolean and requires summary output")
        from .surface_pupil import pupil_samples

        samples = pupil_samples(self.system.optimize, self.rays)
        angles = self.fields if fields is None else normalize_fields(fields)
        weights = self.system.field_weights if fields is None else [1.0] * len(angles)
        if detailed and len(angles) * len(self.tables) * self.rays > 5_000_000:
            raise SceneError("Detailed sequential output supports at most 5000000 rays across all fields")
        common = dict(
            kind="sequential-surfaces",
            name=self.system.name,
            entrance_pupil_mm=self.pupil,
            stop_surface=self.stop,
            aiming=self.system.aiming,
            primary=self.system.primary,
            surface_numbers=self.numbers,
            image_gap_mm=self.system.surfaces[-2].thickness,
            rays_per_wavelength=self.rays,
            object_distance_mm=None if math.isinf(self.distance) else self.distance,
            launch_z_mm=self.launch,
        )
        if self.system.image_fno is not None:
            common["image_fno"] = self.system.image_fno
        if self.system.import_warnings:
            common["import_warnings"] = list(self.system.import_warnings)
        if self.iterative:
            common["aiming_reference"] = self.system.aiming_reference
            common["aiming_radius_mm"] = self.aiming_radius_mm
        if dispersion := dispersion_report(self.system):
            common["dispersion"] = dispersion
        if geometry_only:
            common["geometry_only"] = True
        if self.system.optimize is not None:
            common["warning"] = "Traced the fixed prescription without running the optimizer."
            if samples is not None:
                common["pupil"] = deepcopy(self.system.optimize["pupil"])
        reports = []
        for field, weight in zip(angles, weights, strict=True):
            rows = {}
            for i, name in enumerate(self.chief_ray_ids):
                aim_stats = {}
                hits, clipped, missed, tir, power, x, y, rms, opl, _, data = self.run(
                    i, field, batch_size, detailed=detailed, geometry_only=geometry_only, aim_stats=aim_stats, samples=samples
                )
                row = dict(
                    wavelength_nm=self.system.wavelengths_nm[i],
                    incident_power=self.powers[i],
                    entrance_pupil_z_mm=self.pupils[i],
                    hits=hits,
                    clipped=clipped,
                    missed=missed,
                    tir=tir,
                    power=None if geometry_only else power,
                    centroid_mm=[x, y] if power else None,
                    rms_radius_mm=rms if power else None,
                    mean_opl_mm=opl if power and not geometry_only else None,
                )
                if self.pupils_y:
                    row["entrance_pupil_z_xy_mm"] = [self.pupils[i], self.pupils_y[i]]
                if detailed:
                    row["rays"] = data
                if aim_stats:
                    row["aiming"] = aim_stats
                rows[name] = row
            reports.append(dict(**common, field_deg=list(field), field_weight=weight, by_source=rows))
        if multiple or len(reports) > 1:
            return dict(**common, fields=reports)
        return reports[0]

    def accumulate_image(self, image: tuple, batch_size: int) -> float:
        # The detector-only scene numbers its sensor zero. The ordered table includes the optics.
        image = (len(self.numbers) - 1, *image[1:])
        total = math.fsum(self.system.field_weights)
        return math.fsum(
            self.run(i, f, batch_size, image=image, incident=p * w / total)[-2]
            for f, w in zip(self.fields, self.system.field_weights)
            if w
            for i, p in enumerate(self.powers)
            if p
        )

    def irradiance(self, *, batch_size, **options):
        """Use the common detector grid with the actual local sensor axes and weighted field mix."""
        from ..analysis.irradiance import irradiance

        aperture = self.system.surfaces[-1].semi_diameter
        if not aperture and options.get("size_mm") is None:
            raise SceneError("choose size_mm for an unbounded image plane")
        origin, axes = self.image_frame[:3], self.image_frame[3:]
        frame = tuple(tuple(axes[i : i + 3]) for i in range(0, 9, 3))
        radius = aperture or self.pupil / 2
        face = Surface(
            "image", "image", "detector", tuple(origin), frame, radius, aperture=Aperture("circle", (radius,))
        )
        detector = Element("image", "detector", face.origin, face.frame[2], None, [face])
        sources = [
            Source(
                name,
                "collimated",
                (0.0, 0.0, self.launch),
                face.frame,
                self.system.wavelengths_nm[i],
                self.rays,
                self.powers[i],
            )
            for i, name in enumerate(self.chief_ray_ids)
        ]
        sensor = Scene(self.system.name, sources, [detector])
        report = irradiance(sensor, self, "image", batch_size=batch_size, **options)
        report.update(fields_deg=[list(f) for f in self.fields], field_weights=self.system.field_weights)
        return report

    def focus(self, bounds_mm, *, batch_size=65536):
        """Minimize field-weighted polychromatic RMS over a planar sensor's signed last gap.

        Translating the sensor by d adds d*(dx/dz,dy/dz) to each hit.
        Subtracting the field centroid leaves a quadratic in d. A bounded
        minimum is exact for a fixed ray set. Refuse clipping or changed hits.
        """
        from ..scene.values import _is_number

        if (
            not isinstance(bounds_mm, (list, tuple))
            or len(bounds_mm) != 2
            or not all(_is_number(v) for v in bounds_mm)
            or bounds_mm[0] >= bounds_mm[1]
        ):
            raise SceneError("give two increasing finite bounds for the image gap in mm")
        spec = self.system
        last, image = spec.surfaces[-2:]
        if self.frames or image.semi_diameter is not None or image.spider_vanes:
            raise SceneError("image-gap optimization needs an axial, unrestricted image plane")
        lo, hi = bounds_mm
        if not lo <= last.thickness <= hi or lo * hi <= 0:
            raise SceneError("image-gap bounds must contain the initial gap and keep its sign")
        if self.rays * len(self.tables) > 5_000_000:
            raise SceneError("focus supports up to 5000000 rays per field")
        moments = np.zeros(3)
        for field, weight in zip(self.fields, spec.field_weights):
            if not weight:
                continue
            samples = []
            for i, power in enumerate(self.powers):
                if not power:
                    continue
                block = self.run(i, field, batch_size, detailed=True)
                if block[0] != self.rays:
                    raise SceneError("focus requires all weighted rays to reach the image")
                samples.append(block[-1])
            rays = np.concatenate(samples)
            w = rays[:, 5]
            if not w.sum() or np.any(np.abs(rays[:, 4]) < 1e-12):
                raise SceneError("focus requires nonzero power and non-grazing image rays")
            w = w / w.sum()
            x = rays[:, :2]
            slope = rays[:, 2:4] / rays[:, 4:5]
            x = x - w @ x
            slope -= w @ slope
            moments += weight * np.array([np.sum(w[:, None] * v) for v in (x * x, x * slope, slope * slope)])
        a, b, c = moments / math.fsum(spec.field_weights)
        if not np.isfinite(moments).all() or c <= 1e-28:
            raise SceneError("image gap has no measurable focus sensitivity")
        gap = float(np.clip(last.thickness - b / c, lo, hi))
        solved = spec.configured({len(spec.surfaces) - 2: {"thickness": gap}})
        return solved, dict(
            strategy="analytic-focus",
            initial_gap_mm=last.thickness,
            gap_mm=gap,
            bounds_mm=list(bounds_mm),
            at_bound=gap in (lo, hi),
            initial_rms_mm=math.sqrt(a),
        )
