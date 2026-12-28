"""Recover a single scalar optical path from the non-sequential trace."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..scene import Element, Scene, SceneError, Source

if TYPE_CHECKING:
    from ..engine.trace import TraceResult


@dataclass(frozen=True)
class PathStep:
    element: Element
    distance_mm: float
    axis: np.ndarray  # incoming grid normal
    offset_mm: np.ndarray  # grid centre minus element centre, in world coordinates


def _route(scene: Scene, result: TraceResult, src: Source, detector: str) -> list[Element]:
    """Use a surviving ray, since a stop can absorb the chief. Splits cannot precede the target."""
    hits = result.detector_hits.get(detector)
    first = result.chief_ray_ids[src.name]
    if hits is not None:
        lit = (hits["ray"] >= first) & (hits["ray"] < first + src.rays) & (hits["power"] > 0)
    if hits is None or not lit.any():
        raise SceneError(f"No illuminated ray from '{src.name}' reaches '{detector}' to define a physical path")
    if (hits["dir"][lit, 2] <= 0).any():
        raise SceneError(f"'{detector}' needs only forward crossings. Set direction: forward on the monitor")
    keys = hits.get("optical_path", hits["path"])[lit]
    if (keys != keys[0]).any():
        raise SceneError(f"'{detector}' receives multiple optical paths from '{src.name}'. Choose a single path")

    elements = {el.name: el for el in scene.elements}
    surfaces = scene.traced_surfaces
    route: list[Element] = []
    rows = np.flatnonzero(result.seg_ray == hits["ray"][lit].min())
    for i in rows:
        k = result.seg_surface[i]
        if k < 0:
            break
        if k >= len(surfaces) or result.seg_wavelength_nm[i] != src.wavelength_nm:
            raise SceneError("Trace does not match this scene. Retrace before physical propagation")
        el = elements[surfaces[k].element]
        if not surfaces[k].curvature and not surfaces[k].asphere and abs(
            (result.seg_end[i] - surfaces[k].origin) @ surfaces[k].frame[2]
        ) > 1e-7:
            raise SceneError(f"Trace does not match the plane of '{el.name}'. Retrace the scene")
        if el.name == detector:
            if np.dot(result.seg_end[i] - result.seg_start[i], el.axis) > 0:
                return [*route, el]
            continue
        if el.type == "monitor":  # passive readouts must not introduce extra grid cropping
            continue
        face = surfaces[k]
        if not (len(el.surfaces) == 1 and (
            el.type == "ideal_lens"
            or el.type == "mirror" and not face.curvature and not face.asphere
            or el.type == "phase_plate" and face.kind == "phase" and len(face.orders) == 1
            or el.type == "filter" and face.kind == "filter"
        )):
            raise SceneError(f"Physical propagation does not support '{el.name}' ({el.type}, {face.kind}) on this path")
        route.append(el)
    raise SceneError(f"No continuous ray history to '{detector}'. Trace with full segments")


def _screens(scene: Scene, start: np.ndarray, axis: np.ndarray, length: float, radius: float,
             previous: Element | None, target: Element) -> list[tuple[float, Element, np.ndarray]]:
    """An iris leaves no hit on a transmitted ray. Find all finite stops across this grid leg.

    Bound the square grid by its circumscribed circle. Refuse other optics across
    the leg even if the surviving ray misses them, e.g. a partly covered pupil.
    """
    screens = []
    for el in scene.elements:
        if el is previous or el is target or el.type == "monitor":
            continue
        delta = np.asarray(el.position) - start
        z = float(delta @ axis)
        offset = z * axis - delta
        normal = np.asarray(el.axis)
        sine = float(np.linalg.norm(np.cross(normal, axis)))
        reach = max(el.outer_radius, el.surfaces[0].stop_radius)
        if np.linalg.norm(offset) > radius + reach:
            continue
        if len(el.surfaces) == 1 and not el.surfaces[0].curvature and not el.surfaces[0].asphere:
            # A planar face spans at most reach * sine along this leg.
            if z + reach * sine < 0 or z - reach * sine > length:
                continue
            # Also test the grid's extent normal to the face (important near a fold).
            a, b = float(delta @ normal), float((delta - length * axis) @ normal)
            if min(a, b) > radius * sine or max(a, b) < -radius * sine:
                continue
        elif z < -reach or z > length + reach:
            continue
        if el.type != "block" or sine > 1e-9:
            raise SceneError(f"'{el.name}' may intercept the physical grid before '{target.name}'. "
                             "Only perpendicular blocks can cross a free propagation step")
        if not 0 < z < length:
            raise SceneError(f"Separate block '{el.name}' from the adjoining optical plane")
        screens.append((z, el, offset))
    return sorted(screens, key=lambda item: item[0])


def physical_path(scene: Scene, result: TraceResult, source: str, detector: str, *, width_mm: float) -> list[PathStep]:
    """A traced path in air, keeping the grid normal along the source axis and folding it at flat mirrors."""
    scene.detector_direction(detector, "forward")
    src = next((s for s in scene.sources if s.name == source), None)
    if (src is None or src.type not in ("gaussian", "collimated") or src.medium not in (None, "air", 1.0)
            or src.given is not None or src.bundle is not None or src.preview_pupil is not None or src.aim is not None):
        raise SceneError(f"'{source}' must be a Gaussian or collimated source in air")
    if scene.polarized or src.linewidth_mhz is not None or src.spectral_parent is not None:
        raise SceneError("Physical propagation needs a scalar, monochromatic source without polarization or linewidth")
    if result.segment_recording is not True or not result.blocking:
        raise SceneError("Physical propagation needs a trace with full segments and hardware blocking")
    if (source not in result.chief_ray_ids or result.rays_launched != sum(s.rays for s in scene.sources)
            or len(result.surface_hits) != len(scene.traced_surfaces)):
        raise SceneError("Trace does not match this scene. Retrace before physical propagation")
    if scene.obstacles or scene.extra_blockers or scene.trace_blockers is not None:
        raise SceneError("Physical propagation cannot model custom hardware blockers or obstacles. Use planar blocks")
    route = _route(scene, result, src, detector)
    first = result.chief_ray_ids[source]
    blocked = result.seg_end[(result.seg_surface == -2) & (result.seg_ray >= first)
                             & (result.seg_ray < first + src.rays) & (result.seg_power > 0)]
    start, axis = np.asarray(src.position), np.asarray(src.frame[2])
    radius = width_mm / math.sqrt(2)
    steps: list[PathStep] = []
    previous = None
    for el in route:
        delta = np.asarray(el.position) - start
        length = float(delta @ axis)
        normal = np.asarray(el.axis)
        if length <= 0 or np.linalg.norm(length * axis - delta) > 1e-8:
            raise SceneError(f"'{el.name}' must be centred on the forward physical path")
        if el.type == "mirror" and abs(normal @ axis) < 1e-9:
            raise SceneError(f"'{el.name}' cannot fold the physical grid at grazing incidence")
        if el.type != "mirror" and np.linalg.norm(np.cross(normal, axis)) > 1e-9:
            raise SceneError(f"'{el.name}' must be perpendicular to the physical path")
        if blocked.size:
            # Hardware met only beyond a selected monitor does not clip its incoming field.
            z = (blocked - start) @ axis
            near = np.linalg.norm(blocked - start - z[:, None] * axis, axis=1) <= radius
            if (near & (z >= 0) & (z <= length)).any():
                raise SceneError(f"Hardware blocks rays ahead of '{el.name}'. Physical propagation needs a clear path")
        prev_z = 0.
        for z, stop, offset in _screens(scene, start, axis, length, radius, previous, el):
            steps.append(PathStep(stop, z - prev_z, axis, offset))
            prev_z = z
        steps.append(PathStep(el, length - prev_z, axis, np.zeros(3)))
        start, previous = np.asarray(el.position), el
        if el.type == "mirror":
            axis = axis - 2 * (axis @ normal) * normal
    return steps
