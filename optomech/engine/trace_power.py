"""Opt-in trace bookkeeping for terminal and deliberately untraced ray flux."""

from dataclasses import dataclass

import numpy as np

from .. import _jit as nb
from .._native import backend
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
    ext = backend()
    if ext is None:
        kernel = _tally_planes
    else:
        kernel = ext.tally_planes
        # PlaneProbe coordinates and radii can all be supplied as integers.
        table = np.ascontiguousarray(table, dtype=np.float64)
    kernel(table, starts, roles, entry, ray, order, power, pos, direction, hit, distance, escape_length, out)


@nb.njit(cache=True)
def _tally_planes(table, starts, roles, entry, ray, order, power, pos, direction, hit, distance, escape_length, out):
    for i in range(entry.size):
        e = entry[i]
        if roles[e] != 0:
            continue
        horizon = distance[i] if hit[i] >= 0 else escape_length
        for j in range(table.shape[0]):
            x, y, z, nx, ny, nz, radius, extent, side = table[j]
            px, py, pz = pos[i, 0]-x, pos[i, 1]-y, pos[i, 2]-z
            dx, dy, dz = direction[i]
            start = px*nx+py*ny+pz*nz
            rate = dx*nx+dy*ny+dz*nz
            end = start+rate*horizon
            if not ((start < -1e-9 and end >= -1e-9) or (start > 1e-9 and end <= 1e-9)):
                continue
            t = -start/rate
            rx, ry, rz = px+t*dx, py+t*dy, pz+t*dz
            radial_sq = rx*rx+ry*ry+rz*rz
            if radial_sq > extent*extent:
                continue
            s = np.searchsorted(starts[e], ray[i], side="right")-1
            allowed = radial_sq <= radius*radius and (side == 0 or side*rate > 0)
            out[e, s, j, order[i], 0 if allowed else 1] += power[i]


@nb.njit(cache=True)
def _flux_bounce(starts, roles, geometry, normal, entry, ray, order, status, surface, last, power, direction,
                 keep, new_power, parent, child_power, child_order, made, out):
    child_sum = np.bincount(parent, child_power, power.size)
    for row in range(entry.size):
        e = entry[row]
        if roles[e] != 0:
            continue
        terminal = not keep[row]
        amount = power[row] if terminal else power[row]-new_power[row]-child_sum[row]
        if abs(amount) <= abs(power[row])*1e-12:
            continue
        k = surface[row]
        j = status[row]
        if terminal:
            if j == K.ESCAPED:
                k = last[row]
            elif j == K.ABSORBED:
                nx, ny, nz = normal[geometry[e], k]
                dx, dy, dz = direction[row]
                facing = nx*dx+ny*dy+nz*dz
                if facing > 0:
                    j = _ABS_FORWARD
                elif facing < 0:
                    j = _ABS_BACKWARD
        else:
            j = _LOSS_POSITIVE if amount > 0 else _LOSS_NEGATIVE
        s = np.searchsorted(starts[e], ray[row], side="right")-1
        out[e, s, order[row], k+1, j] += amount
    for kid in range(parent.size):
        if made[kid] or child_power[kid] <= 0:
            continue
        row = parent[kid]
        e = entry[row]
        if roles[e] == 0:
            s = np.searchsorted(starts[e], ray[row], side="right")-1
            out[e, s, child_order[kid], surface[row]+1, _PRUNED_FLUX] += child_power[kid]


@nb.njit(cache=True)
def _flux_unresolved(starts, roles, entry, ray, order, last, power, out):
    for row in range(entry.size):
        e = entry[row]
        if roles[e] == 0:
            s = np.searchsorted(starts[e], ray[row], side="right")-1
            out[e, s, order[row], last[row]+1, _PRUNED_FLUX] += power[row]


class PowerSummary:
    """Accumulate custody by source, order, destination and terminal approach in native loops."""

    def __init__(self, roles, starts, geometry, normal, targets, orders):
        self.roles, self.starts, self.geometry = roles, starts, geometry
        # Normals are a strided slice of the surface frames. Pack them once for all bounces.
        self.normal = np.ascontiguousarray(normal)
        self.values = np.zeros((roles.size, starts.shape[1], orders, targets+1, _FLUX_COUNT), dtype=np.float64)

    def bounce(self, entry, ray, wavelength, order, status, surface, last, power, position, direction,
               keep, new_power, parent, child_power, child_order, made):
        ext = backend()
        kernel = _flux_bounce if ext is None else ext.flux_bounce
        kernel(self.starts, self.roles, self.geometry, self.normal, entry, ray, order, status, surface, last, power,
               direction, keep, new_power, parent, child_power, child_order, made, self.values)

    def unresolved(self, entry, ray, wavelength, order, last, power, position, direction):
        ext = backend()
        kernel = _flux_unresolved if ext is None else ext.flux_unresolved
        kernel(self.starts, self.roles, entry, ray, order, last, power, self.values)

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
