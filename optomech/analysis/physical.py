"""Coherent scalar fields along optical routes recovered from ray histories.

The grid travels in a transverse frame reflected with the beam at each fold.
Apply masks at their own planes. Never rescale the surviving light to ray power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._native import native, workers
from ..engine.trace import TraceResult, trace
from ..scene import Scene, SceneError, _is_number
from ..scene.model import Element, Source
from ..wave.angular import AngularGrid
from ..wave.launch import gaussian_beam
from ..wave.physical_fiber import fiber_overlap
from ..wave.physical_path import PathStep, discover
from .physical_transfer import _apply, _coordinates, _follow, _register


@dataclass
class PhysicalResult:
    """Complex amplitude in sqrt(power)/mm. Rows increase along y, columns along x."""

    components: tuple[np.ndarray, ...]
    x_mm: np.ndarray
    report: dict
    unresolved: bool = False

    @property
    def field(self) -> np.ndarray:
        """A single complex grid, or a stack of mutually incoherent grids for mixed orientations."""
        return self.components[0] if len(self.components) == 1 else np.stack(self.components)

    @property
    def irradiance(self) -> np.ndarray:
        return _irradiance(self.components)


def _irradiance(components: tuple[np.ndarray, ...]) -> np.ndarray:
    intensity = np.abs(components[0])**2
    for component in components[1:]:
        intensity += np.abs(component)**2
    return intensity


def _launch(src: Source, grid: AngularGrid) -> np.ndarray:
    if src.type == "gaussian":
        wavelength, _, _, w, curvature = gaussian_beam(src)
        field = native.scalar_launch(grid.samples, grid.pitch_mm, src.power, w,
                                     math.pi * curvature / wavelength, True, workers())
        if 2 * w * abs(curvature) * grid.pitch_mm >= wavelength / 2:
            grid.unresolved = True
            grid.diagnostics.append("Source wavefront may be undersampled. Increase samples at fixed width_mm.")
    else:
        radius = src.diameter / 2
        field = native.scalar_launch(grid.samples, grid.pitch_mm, src.power, radius, 0., False, workers())
        if grid.width_mm < src.diameter:
            raise SceneError("width_mm must contain the whole collimated source")
    if abs(grid.power(field) - src.power) > .01 * src.power:
        raise SceneError("Source power on the grid differs by over 1%. Check width_mm and samples.")
    return field


def _relay_candidate(scene: Scene, src: Source, target: Element) -> bool:
    """Keep automatic selection independent of the preview sample count."""
    if src.type != "gaussian" or target.mode_field is None:
        return False
    lenses = [el for el in scene.elements if el.type == "lens"]
    if len(lenses) not in (1, 2) or any(el.type not in ("lens", "monitor", "detector") for el in scene.elements):
        return False
    axis = np.asarray(src.frame[2])
    stop = np.dot(np.asarray(target.position) - src.position, axis)
    _, _, rayleigh, radius, _ = gaussian_beam(src)
    for el in lenses:
        delta = np.asarray(el.position) - src.position
        if (np.linalg.norm(np.cross(delta, axis)) > 1e-8 or abs(np.dot(el.axis, axis)) < 1 - 1e-12
                or not any(s.curvature for s in el.surfaces)
                or not 0 < delta @ axis < stop):
            return False
    # Fewer than eight samples per mode on a default 512-point pupil.
    if len(lenses) == 1:
        mfd = target.mode_field.diameter_mm(src.wavelength_nm)[0]
        return bool(2 * radius > 64 * mfd and 4 * radius < lenses[0].diameter)
    nearest = min(np.dot(np.asarray(s.origin) - src.position, axis) for el in lenses for s in el.surfaces)
    return bool(not src.waist_position and nearest >= 10 * rayleigh
                and max(el.diameter for el in lenses) > 64 * src.waist_diameter)


def _gaussian_windows(src: Source, routes: list[list[PathStep]]) -> list[float] | None:
    """Estimate four beam diameters at launch and every arrival plane."""
    if src.type != "gaussian" or len(routes) != 1:
        return None
    lam, _, zr, radius, _ = gaussian_beam(src)
    q = complex(-src.waist_position, zr)
    widths = [8 * radius]
    for step in routes[0]:
        face = step.surface
        if face.curvature or face.kind not in ("ideal", "mirror", "filter", "absorber", "detector", "monitor"):
            return None
        q += step.distance_mm
        widths.append(8 * math.sqrt(-lam / (math.pi * (1 / q).imag)))
        if face.kind == "ideal":
            q = 1 / (1 / q - 1 / face.focal_length)
    return widths


def _intermediate_windows(widths: list[float], route: list[PathStep], grid: AngularGrid) -> list[float] | None:
    """Reserve narrow grids for well separated waists on a single, clear Gaussian route."""
    wide = max(widths)
    if min(widths[:-1]) * 4 >= max(widths[:-1]):
        return None
    # Changing grid implies Fresnel quadrature. Keep similar widths on
    # angular spectrum and decline short, undersampled or high-angle legs.
    planned = [w if 4*w < wide else wide for w in widths]
    names = set()
    lam = grid.wavelength_nm * 1e-6
    for i, step in enumerate(route):
        face = step.surface
        if (step.element.name in names or face.aperture or face.aperture_radius < widths[i+1]/2
                or np.linalg.norm(step.offset_mm) > 1e-9):
            return None
        names.add(step.element.name)
        a, b = planned[i:i+2]
        if a != b:
            z = step.distance_mm
            if (z <= 0 or max(a, b)**2 > grid.samples * lam * z
                    or math.tau * ((a+b)/2)**4 > .8 * lam * z**3):
                return None
    return planned


def physical_optics(scene: Scene, detector: str, *, source: str, width_mm: float | None = None, samples: int = 512,
                    padding: int = 2, result: TraceResult | None = None, solver: str = "auto",
                    output_width_mm: float | None = None, plane_widths_mm: dict[str, float] | None = None,
                    tolerance: float | None = None, max_samples: int | None = None) -> PhysicalResult:
    """Sample the analytic source and combine the fields at the selected port.

    With tolerance, increase the grid until successive powers, mode overlap,
    beam sizes and centroid stabilize. Compare the same optical prescription
    at every level. This tests discretization, not the underlying model.
    """
    if tolerance is None:
        if max_samples is not None:
            raise SceneError("max_samples requires a physical convergence tolerance")
    else:
        if not _is_number(tolerance) or not 0 < tolerance < 1:
            raise SceneError("Physical tolerance must be a number between zero and one")
        if type(padding) is not int or padding < 1 or type(samples) is not int or samples < 8:
            raise SceneError("Physical refinement needs integer samples >= 8 and positive integer padding")
        limit = 2048 // padding if max_samples is None else max_samples
        if type(limit) is not int or not samples < limit <= 2048 // padding:
            raise SceneError("max_samples must exceed samples and max_samples * padding must be at most 2048")
        if result is None:
            result = trace(scene, wave=False, record_paths=True)
        refinement = native.PhysicalRefinement(tolerance, limit)
        while True:
            image = physical_optics(scene, detector, source=source, width_mm=width_mm, samples=samples,
                                    padding=padding, result=result, solver=solver,
                                    output_width_mm=output_width_mm, plane_widths_mm=plane_widths_mm)
            samples = refinement.step(image.report, image.unresolved)
            if not samples:
                image.unresolved |= not image.report["convergence"]["converged"]
                return image
            del image
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None:
        raise SceneError(f"Unknown physical source '{source}'")
    if solver not in ("auto", "angular_spectrum", "scaled", "surface", "mesh"):
        raise SceneError("Choose auto, angular_spectrum, scaled, surface or mesh for solver")
    if plane_widths_mm is not None:
        from ..wave.scaled import check_planes

        check_planes(plane_widths_mm, solver, output_width_mm, samples, src.wavelength_nm, padding)
        if plane_widths_mm:
            solver = "scaled"
    target, _ = scene.detector_direction(detector, "forward")
    automatic = solver == "auto" and width_mm is None and output_width_mm is None
    if result is None:
        result = trace(scene, wave=False, record_paths=True)
    geometry = discover(scene, result, source, detector)
    if solver in ("auto", "surface") and geometry.needs_mesh(shaped=solver == "surface" or width_mm is None):
        solver = "mesh"
    if solver == "auto":
        solver = "scaled" if output_width_mm is not None else "angular_spectrum"
        if (width_mm is None or output_width_mm is not None) and _relay_candidate(scene, src, target):
            solver = "surface"
    if solver == "angular_spectrum" and output_width_mm is not None:
        raise SceneError("Use scaled, surface or mesh for an independent output_width_mm")
    infer_width = width_mm is None
    if width_mm is None:
        if solver in ("surface", "mesh"):
            width_mm = 1.1 * max((e.diameter for e, _, _ in geometry.paths[0][:-1]), default=0.)
        elif src.type == "gaussian":
            width_mm = 8 * gaussian_beam(src)[3]
        else:
            width_mm = 2 * src.diameter
    grid = AngularGrid(width_mm, samples, src.wavelength_nm, padding)
    if output_width_mm is not None:
        AngularGrid(output_width_mm, samples, src.wavelength_nm, padding)
    if solver in ("surface", "mesh"):
        from ..wave.relay import mount_bores, surface_relay

        bores = mount_bores(scene)
        if solver == "mesh":
            from ..wave.mesh import mesh_relay

            faces = geometry.mesh_faces(width_mm, bores)
            point = (src.type == "gaussian" and not src.waist_position
                     and len({s.element for s in faces[:-1]}) > 1
                     and math.dist(src.position, faces[0].origin) >= 10 * gaussian_beam(src)[2])
            initial = None if point else _launch(src, grid)
            out, focus, metadata = mesh_relay(faces, src, target, grid, bores, output_width_mm, initial)
            basis = np.asarray(faces[-1].frame[:2])
            end = PathStep(target, faces[-1], math.dist(faces[-2].origin, target.position),
                           np.asarray(target.axis), np.zeros(3))
        else:
            routes = geometry.steps(width_mm, bores)
            if len(routes) != 1:
                raise SceneError("Surface propagation requires a single centred relay")
            steps = routes[0]
            basis = np.asarray(src.frame[:2])
            initial = None if len({s.element.name for s in steps[:-1]}) == 2 else _launch(src, grid)
            out, focus, metadata = surface_relay(steps, src, grid, bores, output_width_mm, initial)
            end = steps[-1]
        x, y = _coordinates(end, basis, out)
        _apply(focus, out, end.surface, end.element.aperture, x, y, 1., False)
        received = out.power(focus)
        metadata["path"].append(dict(element=detector, kind=end.surface.kind, distance_mm=end.distance_mm,
                                     incident_power=metadata.pop("focus_power"), power=received))
        return _finish(src, end, out, (focus,), basis, metadata.pop("sampled_power"), received,
                       received, metadata, solver)
    # A field can expand over any leg. Check hardware and passive stops
    # against the widest requested window before propagating any branch.
    if plane_widths_mm:
        assert output_width_mm is not None
        routes = geometry.steps(max(width_mm, output_width_mm, *plane_widths_mm.values()))
        missing = plane_widths_mm.keys() - {step.element.name for route in routes for step in route[:-1]}
        if missing or detector in plane_widths_mm:
            raise SceneError(f"Expected an intermediate element on the physical path: {sorted(missing or [detector])}")
    else:
        routes = geometry.steps(width_mm)
    widths = _gaussian_windows(src, routes) if not plane_widths_mm and (infer_width or solver == "scaled") else None
    planned = None
    if widths and infer_width and output_width_mm is None and (automatic or solver == "scaled"):
        if src.waist_diameter > 50 * src.wavelength_nm * 1e-6:
            planned = _intermediate_windows(widths, routes[0], grid)
    if planned:
        routes = geometry.steps(max(planned))
        plane_widths_mm = {step.element.name: planned[i+1] for i, step in enumerate(routes[0][:-1])}
        grid = AngularGrid(planned[0], samples, src.wavelength_nm, padding)
        width_mm, output_width_mm = planned[0], planned[-1]
        solver = "scaled"
    elif (widths and automatic and src.waist_diameter > 50 * src.wavelength_nm * 1e-6
          and (max(widths[:-1]) > 4 * widths[-1] or widths[-1] > 4 * max(widths[:-1]))):
        solver = "scaled"
    if widths and infer_width and not planned:
        width_mm = max(widths[:-1]) if solver == "scaled" else max(widths)
        if width_mm > grid.width_mm:
            routes = geometry.steps(width_mm)
            grid = AngularGrid(width_mm, samples, src.wavelength_nm, padding)
    initial = _launch(src, grid)
    output = None
    if solver == "scaled":
        if output_width_mm is None:
            if not widths:
                raise SceneError("Give output_width_mm for this scaled propagation")
            output_width_mm = widths[-1]
        output = AngularGrid(output_width_mm, samples, src.wavelength_nm, padding)
    launch = grid.power(initial)
    field, basis, path = _follow(routes[0], initial, grid, src, output, plane_widths_mm, adaptive=bool(planned))
    end = routes[0][-1]
    paths = [path]
    channels = {0: field}
    for route in routes[1:]:
        if np.linalg.norm(route[-1].offset_mm - end.offset_mm) > 1e-9:
            raise SceneError("Coherent path grids must share a common centre at the detector")
        contribution, frame, branch = _follow(route, initial, grid, src, output, plane_widths_mm)
        channel, aligned = _register(contribution, frame, basis)
        if channel in channels:
            channels[channel] += aligned
        else:
            channels[channel] = aligned
        paths.append(branch)
    reference = math.fsum(p[-1]["power"] for p in paths)
    components = tuple(channels.values())
    if output is not None:
        grid = output
    power = math.fsum(grid.power(c) for c in components)
    if len(paths) > 1 and power > launch * (1 + 1e-6):
        raise SceneError("Coherent port power exceeds the sampled launch. Check path geometry and sampling.")
    details: dict = dict(path=path)
    if len(paths) > 1:
        details = dict(paths=paths, incoherent_power=reference, interference_power=power - reference,
                       field_components=len(components))
    if output is not None:
        details["input_width_mm"] = width_mm
    return _finish(src, end, grid, components, basis, launch, power, reference, details, solver)


def _finish(src: Source, end: PathStep, grid: AngularGrid, components: tuple[np.ndarray, ...], basis: np.ndarray,
            launch: float, power: float, reference: float, details: dict, solver: str) -> PhysicalResult:
    if np.linalg.norm(end.offset_mm) > 1e-9:
        details["detector_center_mm"] = (-basis @ end.offset_mm).tolist()
    if end.element.mode_field is not None:
        x, y = _coordinates(end, basis, grid)
        details.update(fiber_overlap(components, grid, end.element, x, y, reference_power=reference))
    if "reciprocal_power" in details and "coupled_power" in details:
        difference = abs(details["reciprocal_power"] - details["coupled_power"])
        details["overlap_disagreement"] = difference
        if difference > max(1e-4 * power, .005 * details["coupled_power"]):
            grid.diagnostics.append("Pupil and focal overlaps disagree. Refine both grids.")
            details["coupling_error"] = grid.diagnostics[-1]
            details.pop("coupling", None)
            details.pop("coupled_power")
    if "coupling_error" in details:
        details.pop("reciprocal_power", None)
    intensity = _irradiance(components)
    total = float(intensity.sum())
    metrics = {}
    if total and power > 1e-12 * reference:
        profiles = np.stack((intensity.sum(axis=0), intensity.sum(axis=1))) / total
        centroid = profiles @ grid.x
        widths = 4 * np.sqrt(np.sum(profiles * (grid.x - centroid[:, None])**2, axis=1))
        metrics = dict(centroid_mm=centroid.tolist(), d4sigma_mm=widths.tolist())
        if min(widths) < 6 * grid.pitch_mm:
            grid.diagnostics.append("Spot spans fewer than six pixels. Increase samples and check convergence.")
    report = dict(model=solver, solver=solver, source=src.name, detector=end.element.name, wavelength_nm=src.wavelength_nm,
                  width_mm=grid.width_mm, samples=grid.samples, pitch_mm=grid.pitch_mm, padding=grid.padding,
                  x_axis_world=basis[0].tolist(), y_axis_world=basis[1].tolist(),
                  input_power=src.power, sampled_power=launch, power=power,
                  peak_irradiance=float(intensity.max()), **metrics, **details,
                  diagnostics=list(dict.fromkeys(grid.diagnostics)))
    return PhysicalResult(components, grid.x, report, grid.unresolved)
