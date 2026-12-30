"""Recover illuminated scalar optical paths from the non-sequential trace."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..engine import kernels as K
from ..scene import Element, Scene, SceneError, Source, Spectrum, Surface

if TYPE_CHECKING:
    from ..engine.trace import TraceResult


@dataclass(frozen=True)
class PathStep:
    element: Element
    surface: Surface
    distance_mm: float
    axis: np.ndarray  # incoming grid normal
    offset_mm: np.ndarray  # grid centre minus surface vertex, in world coordinates
    reflected: bool = False


def _chains(result: TraceResult, src: Source, target: Element, target_index: int,
            selected: np.ndarray) -> Iterator[list[int]]:
    """Follow a surviving ray for each incoming path. The chief may have hit a stop."""
    hits = result.detector_hits.get(target.name)
    first = result.chief_ray_ids[src.name]
    if hits is not None:
        lit = (hits["ray"] >= first) & (hits["ray"] < first + src.rays) & (hits["power"] > 0)
    if hits is None or not lit.any():
        raise SceneError(f"No illuminated ray from '{src.name}' reaches '{target.name}' to define a physical path")
    if (hits["dir"][lit, 2] <= 0).any():
        raise SceneError(f"'{target.name}' needs only forward crossings. Set direction: forward on the monitor")

    rows = np.flatnonzero(selected & (result.seg_surface == target_index) &
                          ((result.seg_status == K.DETECTED) | (result.seg_status == K.MONITORED)))
    rows = rows[(result.seg_end[rows] - result.seg_start[rows]) @ target.axis > 0]
    arrivals = result.route_census[2] if result.route_census is not None else len(rows)
    if arrivals != lit.sum() or not len(rows):
        raise SceneError(f"Inconsistent ray history to '{target.name}'. Retrace the scene")
    links = result.segment_links
    if not links:
        if np.any(selected & ((result.seg_status == K.SPLIT) | (result.seg_status == K.DIFFRACTED))):
            raise SceneError("Physical propagation through a split needs trace(scene, record_paths=True)")
        keys = hits.get("optical_path", hits["path"])[lit]
        if (keys != keys[0]).any():
            raise SceneError(f"'{target.name}' receives multiple optical paths. Retrace with record_paths=True")
        i = rows[0]
        yield np.flatnonzero(result.seg_ray[:i + 1] == result.seg_ray[i]).tolist()
        return

    # Segment IDs are ordered but can have gaps from ghosts and other scenes in a batch.
    _, indices = np.unique(links["path"][rows], return_index=True)
    for row in rows[indices]:
        chain = [row]
        while (parent := links["parent"][row]) >= 0:
            row = np.searchsorted(links["id"], parent)
            if row >= chain[-1] or links["id"][row] != parent:
                raise SceneError("Incomplete optical path. Retrace with record_paths=True")
            chain.append(row)
        if links["wrong_medium"][chain].any():
            raise SceneError("A ray crossed an unexpected medium on the physical path")
        yield chain[::-1]


def _routes(scene: Scene, result: TraceResult, src: Source, target: Element,
            selected: np.ndarray, legs: list[int] | None = None) -> list[tuple[tuple[int, bool], ...]]:
    """Identify branches by their actual faces and reflection choices, ignoring passive monitors
    and the two automatic polarization copies used by the ray tracer at interference ports.
    """
    elements = {el.name: el for el in scene.elements}
    surfaces = scene.traced_surfaces
    target_index = next(i for i, s in enumerate(surfaces) if s.element == target.name)
    routes: dict[tuple[tuple[int, bool], ...], None] = {}
    parents = None
    for chain in _chains(result, src, target, target_index, selected):
        route: list[tuple[int, bool]] = []
        for j, i in enumerate(chain):
            k = result.seg_surface[i]
            if k < 0 or k >= len(surfaces) or result.seg_wavelength_nm[i] != src.wavelength_nm:
                raise SceneError("Trace does not match this scene. Retrace before physical propagation")
            face = surfaces[k]
            el = elements[face.element]
            normal = face.frame[2]
            if not face.curvature and not face.asphere and not face.curvature_y and abs(
                (result.seg_end[i] - face.origin) @ normal
            ) > 1e-7:
                raise SceneError(f"Trace does not match the plane of '{el.name}'. Retrace the scene")
            if j == len(chain) - 1:
                route.append((k, False))
                break
            if el.type == "monitor":
                continue
            reflected = face.kind == "mirror"
            if len(el.surfaces) == 1 and face.kind == "split" and not face.curvature and face.film is None:
                # The primary and its child share a ray ID. Distinguish them by which side
                # of the splitter the next segment enters, even on a return crossing.
                nxt = chain[j + 1]
                inc = result.seg_end[i] - result.seg_start[i]
                reflected = bool((inc @ normal) * ((result.seg_end[nxt] - result.seg_start[nxt]) @ normal) < 0)
                if not result.segment_links or result.seg_status[i] != K.SPLIT:
                    raise SceneError(f"Missing split history at '{el.name}'. Retrace with record_paths=True")
                if parents is None:
                    # IDs may be sparse across a batch. Bound memory by this scene's segment count.
                    parents = np.sort(result.segment_links["parent"])
                event = result.segment_links["id"][i]
                if parents.searchsorted(event, "right") - parents.searchsorted(event) < 2:
                    refl = face.reflectance
                    if isinstance(refl, Spectrum):
                        angle = math.degrees(math.acos(min(1., abs(inc @ normal) / np.linalg.norm(inc))))
                        refl = float(refl.at_angle(src.wavelength_nm, angle)[0])
                    if refl > 0:
                        raise SceneError(f"Missing reflection at '{el.name}'. Retrace with min_child_power=0")
            elif not (el.type == "lens" and face.kind == "refract" or
                      len(el.surfaces) == 1 and (el.type in ("ideal_lens", "mirror")
                      or el.type == "phase_plate" and face.kind == "phase" and len(face.orders) == 1
                      or el.type == "filter" and face.kind == "filter")):
                raise SceneError(f"Physical propagation does not support '{el.name}' ({el.type}, {face.kind}) on this path")
            route.append((k, reflected))
        if legs is not None and not legs:
            # One surviving ray supplies the actual 3D spans, even if the chief was lost.
            legs.extend(i for i in chain if surfaces[result.seg_surface[i]].kind != "monitor" or i == chain[-1])
        key = tuple(route)
        if key in routes:
            continue
        # The first difference must be two outputs of the same splitter. A partial
        # optic bypass cannot be treated as a second copy of the whole launch.
        for other in routes:
            for a, b in zip(key, other):
                if a != b:
                    if a[0] != b[0] or surfaces[a[0]].kind != "split":
                        raise SceneError(f"'{target.name}' receives multiple optical paths without a common splitter")
                    break
        if len(routes) >= 32:
            raise SceneError("Physical propagation supports at most 32 coherent paths to a detector")
        routes[key] = None
    return list(routes)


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


def discover(scene: Scene, result: TraceResult, source: str, detector: str) -> Routes:
    """Recover the illuminated paths once for solver selection and grid checks."""
    legs: list[int] = []
    target, _ = scene.detector_direction(detector, "forward")
    src = next((s for s in scene.sources if s.name == source), None)
    if (src is None or src.type not in ("gaussian", "collimated") or src.medium not in (None, "air", 1.0)
            or src.given is not None or src.bundle is not None or src.preview_pupil is not None or src.aim is not None):
        raise SceneError(f"'{source}' must be a Gaussian or collimated source in air")
    if scene.polarized or src.linewidth_mhz is not None or src.spectral_parent is not None:
        raise SceneError("Physical propagation needs a scalar, monochromatic source without polarization or linewidth")
    compact = result.route_census is not None and result.route_census[:2] == (source, detector)
    if not result.blocking or (result.segment_recording is not True and not compact):
        raise SceneError("Physical propagation needs a trace with full segments and hardware blocking")
    if (source not in result.chief_ray_ids or result.rays_launched != sum(s.rays for s in scene.sources)
            or len(result.surface_hits) != len(scene.traced_surfaces)):
        raise SceneError("Trace does not match this scene. Retrace before physical propagation")
    if scene.obstacles or scene.extra_blockers or scene.trace_blockers is not None:
        raise SceneError("Physical propagation cannot model custom hardware blockers or obstacles. Use planar blocks")
    first = result.chief_ray_ids[source]
    selected = (result.seg_ray >= first) & (result.seg_ray < first + src.rays) & (result.seg_power > 0)
    if result.stopped_at_bounce_limit and np.any(selected & (result.seg_status == K.SPLIT)):
        unfinished = np.isin(result.seg_status, (K.CONTINUES, K.MONITORED, K.SPLIT, K.GHOST, K.DIFFRACTED))
        if np.any(selected & unfinished & (result.seg_bounce == result.seg_bounce.max())):
            raise SceneError("A split path is incomplete. Retrace with a larger max_bounces")
    routes = _routes(scene, result, src, target, selected, legs)
    surfaces = scene.traced_surfaces
    stopped = selected & (result.seg_surface == -2)
    elements = {el.name: el for el in scene.elements}
    paths = [[(elements[surfaces[k].element], surfaces[k], reflected) for k, reflected in route] for route in routes]
    return Routes(scene, result, src, paths, legs, stopped)


@dataclass
class Routes:
    scene: Scene
    result: TraceResult
    src: Source
    paths: list[list[tuple[Element, Surface, bool]]]
    legs: list[int]
    stopped: np.ndarray

    def _blocked(self, bores: dict[str, float] | None) -> np.ndarray:
        stopped = self.stopped
        if bores and len(self.paths) == 1:
            owners = {el.name for el, _, _ in self.paths[0]}
            for i, blocker in enumerate(self.result.blockers):
                if blocker["role"] == "mount" and blocker["element"] in bores and blocker["element"] in owners:
                    stopped = stopped & (self.result.seg_blocker != i)
        return self.result.seg_end[stopped]

    def steps(self, width_mm: float, bores: dict[str, float] | None = None) -> list[list[PathStep]]:
        blocked = self._blocked(bores)
        return [_steps(self.scene, self.src, route, blocked, width_mm) for route in self.paths]

    def needs_mesh(self, *, shaped: bool) -> bool:
        """Decide in the local path frame so a flat fold preserves axial symmetry."""
        src, paths = self.src, self.paths
        if len(paths) != 1 or len(paths[0]) < 2:
            return False
        if any(face.kind not in ("mirror", "refract") for _, face, _ in paths[0][:-1]):
            return False
        start, axis = np.asarray(src.position), np.asarray(src.frame[2])
        for el, face, reflected in paths[0]:
            normal = np.asarray(face.frame[2])
            if el.type in ("monitor", "detector"):
                return bool(np.linalg.norm(np.cross(normal, axis)) > 1e-9)
            if (np.linalg.norm(np.cross(np.asarray(face.origin) - start, axis)) > 1e-8
                    or (shaped and (face.cylinder or face.curvature_y is not None or face.aperture))):
                return True
            flat = reflected and not face.curvature and not face.asphere
            if not flat and np.linalg.norm(np.cross(normal, axis)) > 1e-9:
                return True
            if reflected:
                axis = axis - 2 * (axis @ normal) * normal
            start = np.asarray(face.origin)
        return False

    def mesh_faces(self, width_mm: float, bores: dict[str, float]) -> list[Surface]:
        """Recover a single lens and mirror route, including its receiving plane."""
        scene, src, paths = self.scene, self.src, self.paths
        blocked = self._blocked(bores)
        if len(paths) != 1 or len(paths[0]) < 2:
            raise SceneError("Pupil transport needs one illuminated route through lenses or mirrors")
        route = paths[0]
        start = np.asarray(src.position)
        previous = None
        radius = width_mm / math.sqrt(2)
        for i, (el, face, _) in enumerate(route):
            if i < len(route) - 1 and face.kind not in ("refract", "mirror"):
                raise SceneError(f"Pupil transport does not support '{face.name}' ({face.kind})")
            end = self.result.seg_end[self.legs[i]]
            length = float(np.linalg.norm(end - start))
            if not length:
                raise SceneError(f"Coincident physical surfaces at '{face.name}'")
            axis = (end - start) / length
            if face.kind == "refract" and el is not previous:
                faces = el.surfaces if axis @ el.axis > 0 else el.surfaces[::-1]
                if any(i + j >= len(route) or route[i + j][1] is not f for j, f in enumerate(faces)):
                    raise SceneError(f"Pupil transport needs all faces of '{el.name}' in transmission order")
            if _screens(scene, start, axis, length, radius, previous, el):
                raise SceneError(f"Pupil transport cannot omit a block before '{face.name}'")
            if blocked.size:
                z = (blocked - start) @ axis
                near = np.linalg.norm(blocked - start - z[:, None] * axis, axis=1) <= radius
                if (near & (z >= 0) & (z <= length)).any():
                    raise SceneError(f"Hardware blocks rays ahead of '{face.name}'. Physical propagation needs a clear path")
            start, previous = end, el
        return [face for _, face, _ in route]


def physical_paths(scene: Scene, result: TraceResult, source: str, detector: str, *, width_mm: float,
                   bores: dict[str, float] | None = None) -> list[list[PathStep]]:
    """Recover forward routes through centred optics, one step per surface vertex plane."""
    return discover(scene, result, source, detector).steps(width_mm, bores)


def _steps(scene: Scene, src: Source, route: list[tuple[Element, Surface, bool]],
           blocked: np.ndarray, width_mm: float) -> list[PathStep]:
    start, axis = np.asarray(src.position), np.asarray(src.frame[2])
    radius = width_mm / math.sqrt(2)
    steps: list[PathStep] = []
    previous = None
    for i, (el, face, reflected) in enumerate(route):
        delta = np.asarray(face.origin) - start
        length = float(delta @ axis)
        offset = length * axis - delta
        normal = np.asarray(face.frame[2])
        if length <= 0 or (el.type not in ("detector", "monitor") and np.linalg.norm(offset) > 1e-8):
            raise SceneError(f"'{face.name}' must be centred on the forward physical path")
        if abs(normal @ axis) < 1e-9:
            raise SceneError(f"'{face.name}' cannot bend the physical grid at grazing incidence")
        folded = face.kind == "split" or (face.kind == "mirror" and not face.curvature and not face.asphere)
        if not folded and np.linalg.norm(np.cross(normal, axis)) > 1e-9:
            raise SceneError(f"'{face.name}' must be perpendicular to the physical path")
        if face.kind == "refract" and el is not previous:
            faces = el.surfaces if normal @ axis > 0 else el.surfaces[::-1]
            if any(i + j >= len(route) or route[i + j][1] is not f for j, f in enumerate(faces)):
                raise SceneError(f"Physical propagation needs all faces of '{el.name}' in transmission order")
        if blocked.size:
            # Hardware met only beyond a selected monitor does not clip its incoming field.
            z = (blocked - start) @ axis
            near = np.linalg.norm(blocked - start - z[:, None] * axis, axis=1) <= radius
            if (near & (z >= 0) & (z <= length)).any():
                raise SceneError(f"Hardware blocks rays ahead of '{face.name}'. Physical propagation needs a clear path")
        prev_z = 0.
        for z, stop, shift in _screens(scene, start, axis, length, radius, previous, el):
            steps.append(PathStep(stop, stop.surfaces[0], z - prev_z, axis, shift))
            prev_z = z
        steps.append(PathStep(el, face, length - prev_z, axis, offset, reflected))
        start, previous = np.asarray(face.origin), el
        if reflected:
            axis = axis - 2 * (axis @ normal) * normal
    return steps


def physical_path(scene: Scene, result: TraceResult, source: str, detector: str, *, width_mm: float) -> list[PathStep]:
    """Select an unambiguous single path."""
    paths = physical_paths(scene, result, source, detector, width_mm=width_mm)
    if len(paths) != 1:
        raise SceneError(f"'{detector}' receives multiple optical paths")
    return paths[0]
