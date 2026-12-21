"""Coverage and geometric spot statistics of launch-aligned hits."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..scene import SceneError

if TYPE_CHECKING:
    from .queries import HitResult


@dataclass(frozen=True)
class FieldStats:
    """A group measured in the requested face's local x, y coordinates, in mm."""

    source: str
    field: Hashable | None
    centroid: tuple[float, float] | None
    rms_radius_mm: float | None
    chief: tuple[float, float] | None
    valid_count: int
    expected_count: int
    coverage: float
    throughput: float | None


def grouped_hits(hits: HitResult, weighting: str = "power", *, group_by: str = "field") -> tuple[FieldStats, ...]:
    """Measure each (source, field) or each source, including groups with no hits.

    A missing or ambiguous row contributes to expected_count only. Spots use valid
    hits, weighed equally with ``uniform`` or by their incident optical power with
    ``power``. The chief position is available when exactly one chief was designated
    for the group and it arrived. Throughput is incident power over launch power.
    """
    if weighting not in ("power", "uniform"):
        raise SceneError("hit weighting must be 'power' or 'uniform'")
    if group_by not in ("field", "source"):
        raise SceneError("hits must be grouped by 'field' or 'source'")
    groups: dict[tuple[str, Hashable | None], list[int]] = {}
    fields = hits.field_ids if group_by == "field" else (None for _ in hits.source)
    for i, key in enumerate(zip(hits.source, fields)):
        groups.setdefault(key, []).append(i)
    out = []
    for (source, field), indices in groups.items():
        rows = np.asarray(indices, dtype=np.intp)
        valid = rows[hits.valid[rows]]
        xy, power = hits.local[valid, :2], hits.power[valid]
        launch_power = float(hits.launch_power[rows].sum())
        incident = float(power.sum())
        throughput = incident / launch_power if launch_power > 0 else None
        centroid, rms = None, None
        if valid.size and (weighting == "uniform" or incident > 0):
            weights = power if weighting == "power" else None
            center = np.average(xy, axis=0, weights=weights)
            centroid = (float(center[0]), float(center[1]))
            rms = float(np.sqrt(np.average(((xy - center) ** 2).sum(axis=1), weights=weights)))
        chief_rows = rows[hits.chief[rows]]
        chief = None
        if len(chief_rows) == 1 and hits.valid[chief_rows[0]]:
            x, y = hits.local[chief_rows[0], :2]
            chief = (float(x), float(y))
        out.append(FieldStats(source, field, centroid, rms, chief, int(valid.size), len(rows),
                              valid.size / len(rows), throughput))
    return tuple(out)
