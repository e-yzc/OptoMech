"""Opt-in trace bookkeeping for terminal and deliberately untraced ray flux."""

from dataclasses import dataclass

import numpy as np

from .._native import native
from ..scene.model import Vec
from . import kernels as K

# A trace event is either a terminal interaction, the remaining specified loss
# at an interaction, or positive flux left untraced by resolution limits.
TERMINAL, LOSS, PRUNED = range(3)
_ABS_FORWARD = K.DIFFRACTED + 1
_ABS_BACKWARD, _LOSS_POSITIVE, _LOSS_NEGATIVE, _PRUNED_FLUX = range(_ABS_FORWARD+1, _ABS_FORWARD+5)
_FLUX_COUNT = _PRUNED_FLUX + 1


@dataclass(frozen=True)
class PlaneProbe:
    origin_mm: Vec
    normal: Vec
    radius_mm: float
    extent_mm: float
    direction: int  # both: 0; forward: 1; backward: -1


def tally_planes(table, starts, roles, entry, ray, order, power, pos, direction, hit, distance, escape_length, out):
    """Count finite-plane crossings from actual launch rays without recording their segments."""
    table = np.ascontiguousarray(table, dtype=np.float64)
    native.tally_planes(table, starts, roles, entry, ray, order, power, pos, direction, hit, distance, escape_length, out)


class PowerSummary:
    """Accumulate custody by source, order, destination and terminal approach in native loops."""

    def __init__(self, roles, starts, geometry, normal, targets, orders):
        self.roles, self.starts, self.geometry = roles, starts, geometry
        # Normals are a strided slice of the surface frames. Pack them once for all bounces.
        self.normal = np.ascontiguousarray(normal)
        self.values = np.zeros((roles.size, starts.shape[1], orders, targets+1, _FLUX_COUNT), dtype=np.float64)

    def bounce(self, entry, ray, wavelength, order, status, surface, last, power, position, direction,
               keep, new_power, parent, child_power, child_order, made):
        native.flux_bounce(self.starts, self.roles, self.geometry, self.normal, entry, ray, order, status, surface, last, power,
               direction, keep, new_power, parent, child_power, child_order, made, self.values)

    def unresolved(self, entry, ray, wavelength, order, last, power, position, direction):
        native.flux_unresolved(self.starts, self.roles, entry, ray, order, last, power, self.values)

    def split(self, entries: int) -> list[dict[str, np.ndarray]]:
        output: list[dict[str, np.ndarray]] = [{} for _ in range(entries)]
        for e, values in enumerate(self.values):
            source, order, target, codes = np.nonzero(values)
            if not source.size:
                continue
            forward, backward = codes == _ABS_FORWARD, codes == _ABS_BACKWARD
            status = np.where(forward | backward, K.ABSORBED, codes)
            loss = (codes == _LOSS_POSITIVE) | (codes == _LOSS_NEGATIVE)
            mode = np.where(loss, LOSS, np.where(codes == _PRUNED_FLUX, PRUNED, TERMINAL))
            output[e] = {"source_slot": source, "order": order, "surface": target-1,
                         "last": target-1, "status": status, "mode": mode,
                         "approach": forward.astype(np.int8)-backward.astype(np.int8),
                         "power": values[source, order, target, codes]}
        return output


class PowerEvents:
    """Collect only events from actual launch rays, in separate batch columns."""

    def __init__(self, roles: np.ndarray):
        self.roles = roles
        self.chunks: list[tuple] = []

    def add(self, mode, entry, ray, wavelength, order, status, surface, last, power, position, direction):
        use = (self.roles[entry] == 0) & (power != 0)
        if use.any():
            self.chunks.append((entry[use], ray[use], wavelength[use], order[use], status[use], surface[use], last[use],
                                power[use], position[use], direction[use], np.full(np.count_nonzero(use), mode, dtype=np.int8)))

    def bounce(self, entry, ray, wavelength, order, status, surface, last, power, position, direction,
               keep, new_power, parent, child_power, child_order, made):
        stop = np.flatnonzero(~keep)
        self.add(TERMINAL, entry[stop], ray[stop], wavelength[stop], order[stop], status[stop], surface[stop], last[stop],
                 power[stop], position[stop], direction[stop])
        missing = np.bincount(parent, child_power, minlength=power.size)
        # Use all proposed children, including those cutoff-pruned. Pruned
        # children are booked separately at their own ghost order.
        remaining = power-new_power-missing
        residual = np.flatnonzero(keep & (np.abs(remaining) > np.abs(power)*1e-12))
        self.add(LOSS, entry[residual], ray[residual], wavelength[residual], order[residual], status[residual],
                 surface[residual], last[residual], remaining[residual], position[residual], direction[residual])
        drop = np.flatnonzero(~made & (child_power > 0))
        if drop.size:
            row = parent[drop]
            self.add(PRUNED, entry[row], ray[row], wavelength[row], child_order[drop], status[row], surface[row],
                     last[row], child_power[drop], position[row], direction[row])

    def unresolved(self, entry, ray, wavelength, order, last, power, position, direction):
        n = entry.size
        self.add(PRUNED, entry, ray, wavelength, order, np.full(n, -1), np.full(n, -1), last, power, position, direction)

    def split(self, entries: int) -> list[dict[str, np.ndarray]]:
        output: list[dict[str, np.ndarray]] = [{} for _ in range(entries)]
        if not self.chunks:
            return output
        columns = [np.concatenate(v) for v in zip(*self.chunks, strict=True)]
        names = ("ray", "wavelength_nm", "order", "status", "surface", "last", "power", "position_mm", "direction", "mode")
        entry = columns[0]
        by_entry = np.argsort(entry, kind="stable")
        cuts = np.searchsorted(entry[by_entry], np.arange(entries+1))
        for e in range(entries):
            rows = by_entry[cuts[e]:cuts[e+1]]
            if rows.size:
                output[e] = {key: column[rows] for key, column in zip(names, columns[1:], strict=True)}
        return output
