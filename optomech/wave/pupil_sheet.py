"""Transport connected pupil sheets to a common observation plane."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..scene import SceneError, _is_number
from .angular import AngularGrid
from .mesh_map import jacobian, remap


@dataclass
class _Sheet:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    opl: np.ndarray
    transmission: np.ndarray
    area: np.ndarray
    z: float
    pitch: float

    def phase(self, lam: float, weight: np.ndarray) -> np.ndarray:
        # The eikonal is unwrapped. An apparently smooth complex field alone
        # cannot reveal a slope aliased by a whole wavelength per sample.
        lit = self.valid & (weight > 1e-4 * weight.max())
        for i in (0, 1):
            mask = lit[1:] & lit[:-1] if i == 0 else lit[:, 1:] & lit[:, :-1]
            if np.any(mask & (np.abs(np.diff(self.opl, axis=i)) >= .5 * lam)):
                raise SceneError("Pupil phase exceeds Nyquist. Increase samples or check the image plane.")
        return np.exp(1j * (math.tau / lam) * self.opl)


def _forward(sheet: _Sheet, amplitude: np.ndarray, grid: AngularGrid) -> tuple[np.ndarray, float]:
    """Transport differential power and reconstruct the envelope on a uniform plane."""
    lam = grid.wavelength_nm * 1e-6
    weight = abs(amplitude)**2 * sheet.transmission
    expected = float(weight.sum() * sheet.pitch**2)
    scale = np.divide(sheet.transmission, sheet.area, out=np.zeros_like(weight), where=sheet.valid)
    field = amplitude * np.sqrt(scale) * sheet.phase(lam, weight)
    sampled = remap(sheet.x, sheet.y, sheet.valid, field, grid.x, opl=sheet.opl,
                    live=weight > 1e-4 * weight.max(), half_wave=.5*lam)
    if expected:
        error = abs(grid.power(sampled) / expected - 1)
        if error > .001:
            grid.diagnostics.append(f"2D pupil mapping changes power by {error:.2%}. Check width_mm and samples.")
        if error > .01:
            grid.unresolved = True
    return sampled, expected


def _islands(valid: np.ndarray) -> Iterable[np.ndarray]:
    """Flood complete horizontal runs. Raster triangles always share axial edges."""
    pending = valid.copy()
    rows, cols = pending.shape
    while pending.any():
        mask = np.zeros_like(valid)
        stack = [divmod(int(pending.argmax()), cols)]
        while stack:
            i, j = stack.pop()
            if not pending[i, j]:
                continue
            row = pending[i]
            left = j + 1 - int(np.argmin(row[j::-1])) if not row[:j].all() else 0
            right = j + int(np.argmin(row[j:])) if not row[j:].all() else cols
            row[left:right] = False
            mask[i, left:right] = True
            for k in (i-1, i+1):
                if 0 <= k < rows:
                    run = pending[k, left:right]
                    starts = np.flatnonzero(run & ~np.r_[False, run[:-1]])
                    stack.extend((k, left + int(col)) for col in starts)
        yield mask


@dataclass(frozen=True)
class PupilSheet:
    """A calibrated ray mesh on a common transverse plane in air.

    x_mm and y_mm locate each sample in the plane. amplitude is a real,
    nonnegative input density amplitude (sqrt(power)/mm), including losses
    but before geometric area correction. pitch_mm is its input pitch.
    opl_mm is unwrapped and includes all relative phase offsets. To recover
    a folded footprint supply forward unit directions in this plane's frame
    and the unobstructed distance back to a regular pupil in propagate_sheets.
    """

    x_mm: np.ndarray
    y_mm: np.ndarray
    valid: np.ndarray
    amplitude: np.ndarray
    opl_mm: np.ndarray
    pitch_mm: float
    directions: np.ndarray | None = None

    def _fields(self, grid: AngularGrid, back: float) -> Iterable[np.ndarray]:
        if any(np.iscomplexobj(v) for v in (self.x_mm, self.y_mm, self.amplitude, self.opl_mm)):
            raise SceneError("Provide a real amplitude and put the phase in opl_mm")
        x, y, a, opl = (np.asarray(v, dtype=float) for v in (self.x_mm, self.y_mm, self.amplitude, self.opl_mm))
        valid = np.asarray(self.valid, dtype=bool)
        if (valid.ndim != 2 or any(v.shape != valid.shape or not np.isfinite(v[valid]).all()
                                  for v in (x, y, a, opl)) or np.any(a[valid] < 0)):
            raise SceneError("Use matching finite pupil arrays with non-negative amplitudes")
        if back:
            if self.directions is None or np.iscomplexobj(self.directions):
                raise SceneError("Backprojection requires forward unit directions for each pupil sample")
            d = np.asarray(self.directions, dtype=float)
            if (d.shape != (*valid.shape, 3) or not np.isfinite(d[valid]).all()
                    or np.any(d[..., 2][valid] <= 1e-8)
                    or np.any(abs(np.linalg.norm(d[valid], axis=1)-1) > 1e-9)):
                raise SceneError("Use forward unit pupil directions shaped (rows, columns, 3)")
            # Undo only the geometric flight in clear air. Diffraction then
            # accounts for the phase through *all* folds on that interval.
            length = np.divide(back, d[..., 2], out=np.zeros_like(opl), where=valid)
            x, y, opl = x-length*d[..., 0], y-length*d[..., 1], opl-length
        try:
            yield self._deposit(grid, x, y, a, opl, valid)
        except SceneError as exc:
            if not str(exc).startswith(("Overlapping pupil", "Folded pupil")):
                raise
            islands = iter(_islands(valid))
            first = next(islands)
            if np.array_equal(first, valid):
                raise
            yield self._deposit(grid, x, y, a, opl, first)
            for island in islands:
                yield self._deposit(grid, x, y, a, opl, island)

    def _deposit(self, grid: AngularGrid, x: np.ndarray, y: np.ndarray, a: np.ndarray, opl: np.ndarray,
                 valid: np.ndarray) -> np.ndarray:
        area = jacobian(x, y, valid, self.pitch_mm)
        if np.any(valid & (area <= 0) & (a > 0)):
            raise SceneError("Unresolved illuminated pupil cells. Refine the pre-focus mesh.")
        a = np.where(valid, a, 0.)
        opl = np.where(valid, opl, 0.)
        sheet = _Sheet(x, y, valid, opl, valid.astype(float), area, 0., self.pitch_mm)
        field, _ = _forward(sheet, a, grid)
        return field


def propagate_sheets(sheets: Iterable[PupilSheet], grid: AngularGrid, distance_mm: float,
                     *, output: AngularGrid | None = None, clear_air_mm: float = 0.) -> np.ndarray:
    """Superpose registered coherent sheets before diffracting through a caustic.

    distance_mm is measured from the supplied plane. With clear_air_mm,
    project each ray back that distance to a known regular plane before
    applying diffraction. This requires geometric OPL without any extra
    caustic phase for that interval. The input grid covers the earlier plane.
    """
    if not _is_number(clear_air_mm) or clear_air_mm < 0 or not _is_number(distance_mm) or distance_mm < 0:
        raise SceneError("Use nonnegative finite propagation and clear-air distances")
    if clear_air_mm:
        distance_mm += clear_air_mm
    total = np.zeros((grid.samples, grid.samples), complex)
    correction = np.zeros_like(total)
    seen = False
    for sheet in sheets:
        for field in sheet._fields(grid, clear_air_mm):
            seen = True
            term = field - correction
            result = total + term
            correction = (result-total)-term
            total = result
    if not seen:
        raise SceneError("Provide at least one pupil sheet")
    if output is None:
        return grid.propagate(total, distance_mm)
    from .scaled import scaled_fresnel

    if output is not grid:
        output.diagnostics.extend(grid.diagnostics)
    return scaled_fresnel(total, grid, output, distance_mm)
