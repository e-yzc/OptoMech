"""Launch-aligned results and recorded ray encounters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .groups import grouped_hits

if TYPE_CHECKING:
    from .groups import FieldStats


Face = str | int
Encounter = str | tuple[str, Face]


@dataclass(frozen=True)
class LaunchRows:
    launch_ids: np.ndarray  # legacy integer IDs in the trace
    launch_rows: np.ndarray  # row within the bundle or legacy source
    source: np.ndarray
    ray_ids: np.ndarray
    field_ids: np.ndarray
    pupil_ids: np.ndarray
    chief: np.ndarray
    launch_power: np.ndarray
    launch_wavelength_nm: np.ndarray


@dataclass(frozen=True)
class HitEvents:
    """Individual accepted encounters, with incident unit directions. Join using launch_ids."""

    launch_ids: np.ndarray
    world: np.ndarray
    local: np.ndarray
    power: np.ndarray
    medium: np.ndarray
    wavelength_nm: np.ndarray
    surface: np.ndarray
    occurrence: np.ndarray
    path: np.ndarray
    segment_ids: np.ndarray
    ghost_order: np.ndarray
    direction_world: np.ndarray
    direction_local: np.ndarray


@dataclass(frozen=True)
class LossEvents:
    """Recorded final event of each unsuccessful branch, including clipped and stopped rays."""

    launch_ids: np.ndarray
    segment_ids: np.ndarray
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray


@dataclass(frozen=True)
class HitResult(LaunchRows):
    """One aligned row per launch, plus an event table preserving all selected encounters.

    An aligned row is valid when exactly one selected event belongs to it. Rows with zero or multiple events
    have NaN coordinates, directions and power. Use `events` to inspect individual split or repeated crossings.
    """

    valid: np.ndarray
    world: np.ndarray
    local: np.ndarray
    power: np.ndarray
    medium: np.ndarray
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray
    events: HitEvents
    losses: LossEvents
    direction_world: np.ndarray
    direction_local: np.ndarray

    def grouped(self, weighting: str = "power", *, group_by: str = "field") -> tuple[FieldStats, ...]:
        return grouped_hits(self, weighting=weighting, group_by=group_by)


@dataclass(frozen=True)
class PathResult(LaunchRows):
    """Existence of an ordered path for each launch. Multiple matching branches count once in coverage."""

    valid: np.ndarray
    coverage: float
    meets_minimum: bool
    reason: np.ndarray
    first_blocker: np.ndarray
    first_clipped: np.ndarray
    segment_ids: np.ndarray
    events: HitEvents
    losses: LossEvents
