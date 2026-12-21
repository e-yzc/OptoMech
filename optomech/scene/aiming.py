"""Geometry-dependent launch directions to explicit coordinates on a named plane."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..geometry import Frame
from .values import SceneError

if TYPE_CHECKING:
    from ..engine.trace import TraceResult
    from ..rays import HitResult
    from .model import Scene, Source, Surface

AimSolver = Callable[["Scene", np.ndarray, np.ndarray], ArrayLike]


class UnreachableAim(SceneError):
    """The declared route has no forward solution at this placement."""


@dataclass(frozen=True, eq=False)
class PupilAim:
    """One target plane, local XY in mm per launch row, and named encounters in travel order.

    The optional Python solver receives the current scene, world launch origins and world target points.
    It returns one world direction per launch. Automatic aiming supports planar mirrors and direct paths.
    """

    target: str
    coordinates: ArrayLike
    via: tuple[str, ...] = ()
    solver: AimSolver | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.via, (list, tuple)) or not all(isinstance(n, str) and n for n in self.via):
            raise SceneError("pupil aim 'via' must list nonempty surface names in travel order")
        if not isinstance(self.target, str) or not self.target:
            raise SceneError("pupil aim 'target' must be a nonempty surface name")
        if self.solver is not None and not callable(self.solver):
            raise SceneError("pupil aim solver must be callable")
        try:
            xy = np.asarray(self.coordinates)
        except (ValueError, TypeError) as exc:
            raise SceneError("pupil aim coordinates must be a finite (rays, 2) array in mm") from exc
        if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or xy.dtype.kind not in "iuf"
                or not np.isfinite(xy).all()):
            raise SceneError("pupil aim coordinates must be a finite (rays, 2) array in mm")
        xy = xy.astype(float, copy=True)
        xy.flags.writeable = False
        object.__setattr__(self, "coordinates", xy)
        object.__setattr__(self, "via", tuple(self.via))


@dataclass(frozen=True)
class AimSolution:
    directions: np.ndarray  # world unit vectors, NaN for invalid rows
    valid: np.ndarray
    requested_xy: np.ndarray
    path: tuple[str, ...]  # actual surface names, including the target plane


@dataclass(frozen=True)
class AimAudit:
    """Requested coordinates, signed errors in mm, and actual path results aligned to launch rows."""

    requested_xy: np.ndarray
    error_xy: np.ndarray
    valid: np.ndarray
    reason: np.ndarray
    hits: HitResult

    @property
    def measured_xy(self) -> np.ndarray:
        return self.hits.local[:, :2]


def _plane(surface: Surface) -> bool:
    return not (surface.curvature or surface.curvature_y or surface.asphere or surface.kind == "edge")


def aim_path(scene: Scene, source: Source) -> tuple[Surface, ...]:
    """Resolve and validate the declared path against the current scene's optical surfaces."""
    aim = source.aim
    if aim is None:
        raise SceneError(f"source '{source.name}' has no pupil aim")
    if source.type != "rays" or source.given is None or len(np.asarray(aim.coordinates)) != len(source.given):
        raise SceneError(f"source '{source.name}': pupil aim needs one coordinate per explicit launch row")
    by_name: dict[str, list[Surface]] = {}
    for s in scene.surfaces:
        by_name.setdefault(s.name, []).append(s)
    path = []
    for name in (*aim.via, aim.target):
        found = by_name.get(name, ())
        if len(found) != 1:
            raise SceneError(f"source '{source.name}': pupil aim needs a unique surface named '{name}'")
        path.append(found[0])
    if not _plane(path[-1]):
        raise SceneError(f"source '{source.name}': pupil aim target '{aim.target}' must be planar")
    for s in path[:-1]:
        if aim.solver is None and (s.kind != "mirror" or not _plane(s)):
            raise SceneError(f"source '{source.name}': automatic pupil aim requires planar mirrors; '{s.name}' "
                             "needs a Python solver")
    return tuple(path)


def _unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.max(np.abs(v), axis=1)
    valid = np.isfinite(v).all(axis=1) & (scale > 0)
    scaled = v / np.where(valid, scale, 1)[:, None]
    lengths = np.linalg.norm(scaled, axis=1)
    return scaled / np.where(valid, lengths, 1)[:, None], valid


def resolve_aim(scene: Scene, source: Source, origins: ArrayLike) -> AimSolution:
    """Compute launch directions for the current geometry. Finite apertures are checked by the actual trace."""
    path = aim_path(scene, source)
    aim = source.aim
    assert aim is not None
    starts = np.asarray(origins, dtype=float)
    if starts.shape != (source.rays, 3) or not np.isfinite(starts).all():
        raise SceneError(f"source '{source.name}': pupil aim origins need finite world XYZ for each launch")
    xy = np.asarray(aim.coordinates)[:source.rays]
    target = Frame.from_surface(path[-1]).point_to_world(np.column_stack((xy, np.zeros(len(xy)))))
    if aim.solver is not None:
        directions = np.asarray(aim.solver(scene, starts.copy(), target.copy()), dtype=float)
        if directions.shape != starts.shape:
            raise SceneError(f"source '{source.name}': pupil aim solver must return one world XYZ direction per ray")
        directions, valid = _unit(directions)
    else:
        virtual = target.copy()
        for s in reversed(path[:-1]):
            n = np.asarray(s.frame[2])
            virtual -= 2 * ((virtual - s.origin) @ n)[:, None] * n
        directions, valid = _unit(virtual - starts)
        points, rays = starts.copy(), directions.copy()
        for s in path:
            n = np.asarray(s.frame[2])
            normal = rays @ n
            crosses = np.abs(normal) > 1e-12
            distance = ((s.origin - points) @ n) / np.where(crosses, normal, 1)
            valid &= crosses & (distance > 1e-9)
            points += np.where(valid, distance, 0)[:, None] * rays
            rays -= 2 * normal[:, None] * n
    directions[~valid] = np.nan
    return AimSolution(directions, valid, xy, tuple(s.name for s in path))


def audit_aim(scene: Scene, result: TraceResult, source: str, *, tolerance_mm: float = 1e-7) -> AimAudit:
    """Check a unique crossing on the exact declared path. Trace with ``record_paths=True`` first.

    ``hits`` preserves launch IDs, branching, and loss details. An unrecorded or ambiguous crossing has NaN error.
    """
    from ..rays import hits

    if not np.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise SceneError("pupil aim audit tolerance must be finite and nonnegative in mm")
    members = [s for s in scene.sources if source in (s.name, s.bundle_name)]
    if not members:
        raise SceneError(f"unknown pupil aim source '{source}'")
    path = tuple((s.element, s.name) for s in aim_path(scene, members[0]))
    if any(tuple((s.element, s.name) for s in aim_path(scene, member)) != path for member in members[1:]):
        raise SceneError(f"source '{source}' has multiple pupil aim paths; audit the wavelength sources separately")
    element, face = path[-1]
    observed = hits(scene, result, element, face=face, source=source, path=path, occurrence=None)
    requested = np.empty_like(observed.local[:, :2])
    for member in members:
        assert member.aim is not None
        row = observed.launch_ids - result.chief_ray_ids[member.name]
        belongs = (row >= 0) & (row < member.rays)
        requested[belongs] = np.asarray(member.aim.coordinates)[row[belongs]]
    error = observed.local[:, :2] - requested
    valid = observed.valid & (np.linalg.norm(error, axis=1) <= tolerance_mm)
    reason = observed.reason.copy()
    reason[observed.valid & ~valid] = "target_error"
    return AimAudit(requested, error, valid, reason, observed)
