"""Geometric irradiance from ordinary detector or monitor hits in the sensor's local frame.

Each crossing carries ray power, so obliquity already enters through the projected footprint.
There is no cosine weight, phase sum or ghost light. A pixel spans its full rectangular area
even where the active aperture cuts it. Rows increase along local y, columns along local x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..engine.trace import TraceResult, stream_image, trace
from ..scene import Element, Scene, SceneError

MAX_BINS = 1_048_576  # 8 MiB of float64 before converting to a JSON-compatible list
MAX_AXIS = 16_384  # also bounds row-list overhead for a very narrow map
MAX_PIXELS = 16_777_216  # raw array only, no JSON list


def _finite(value) -> bool:
    try:
        return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _pair(values, name: str) -> tuple[float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 2 or not all(_finite(v) for v in values):
        raise SceneError(f"{name} needs two finite numbers in mm")
    return float(values[0]), float(values[1])


def _edges(center: float, size: float, count: int) -> np.ndarray:
    low, high = center - size / 2, center + size / 2
    if math.isfinite(high - low) and low < high:
        edges = np.linspace(low, high, count + 1)
        if (np.diff(edges) > 0).all():
            return edges
    raise SceneError("irradiance window cannot resolve individual bins. Increase size_mm or reduce center_mm")


def _pixel_window(el: Element, roi) -> tuple[int, int, int, int, int, int]:
    """Map a native rectangular ROI to the grid whose centre coincides with the sensor axis."""
    if el.pixel_um is None or el.aperture.shape != "rectangle":
        raise SceneError(f"'{el.name}' needs a rectangular sensor with pixel_um for pixel_roi")
    if not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(v) is not int for v in roi):
        raise SceneError("pixel_roi needs four integers [left, bottom, columns, rows]")
    left, bottom, nx, ny = roi
    counts = [2 * radius * 1000 / el.pixel_um for radius in el.aperture.size]
    if any(not math.isfinite(n) or n > 2**52 or round(n) < 1 or abs(n - round(n)) > 1e-7 for n in counts):
        raise SceneError(f"'{el.name}' size must span whole pixels of {el.pixel_um:g} um for pixel_roi")
    columns, rows = map(round, counts)
    if min(left, bottom) < 0 or min(nx, ny) < 1 or left + nx > columns or bottom + ny > rows:
        raise SceneError(f"pixel_roi must lie inside '{el.name}' ({columns} by {rows} pixels, origin lower left)")
    return left, bottom, nx, ny, columns, rows


def _pixel_edges(first: int, count: int, total: int, radius: float) -> np.ndarray:
    # Use global pixel indices so adjacent tiles share the exact same boundary even after rounding.
    return (np.arange(count + 1, dtype=np.float64) + first - total / 2) / (total / 2) * radius


@dataclass(frozen=True)
class Irradiance:
    """Native sensor array with row zero at the bottom."""

    values: np.ndarray
    pixel_um: float

    def summary(self) -> dict:
        rows, cols = self.values.shape
        return {"model": "geometric", "pixel_um": self.pixel_um, "size_px": [cols, rows],
                "peak_power_per_mm2": float(self.values.max()),
                "power": float(self.values.sum()) * (self.pixel_um / 1000) ** 2}


class ImageTrace(Protocol):
    """Prepared transport with a direct native pixel consumer."""

    @property
    def chief_ray_ids(self) -> dict[str, int]: ...

    def accumulate_image(self, image: tuple, batch_size: int, /) -> float: ...


def _source_range(scene, result, source):
    names = list(result.chief_ray_ids) if result is not None else [s.name for s in scene.sources]
    if source is not None and (not isinstance(source, str) or source not in names):
        raise SceneError(f"unknown source {source!r}. Choose one of {names}")
    first = 0
    for src in scene.sources:
        if src.name == source:
            if result is not None:
                first = result.chief_ray_ids[source]
            return first, first + src.rays
        first += src.rays
    return 0, first


def sensor_irradiance(scene: Scene, result: TraceResult | ImageTrace | None, detector: str,
                      source: str | None = None, *, batch_size: int = 65536, blocking: bool = True) -> Irradiance:
    """Cover the full sensor with centred pixels, padding partial outer pixels symmetrically."""
    el, effective = scene.detector_direction(detector, "both")
    if el.type != "detector" or el.pixel_um is None:
        raise SceneError(f"'{detector}' needs a detector with pixel_um")
    interval = _source_range(scene, result, source)
    pitch = el.pixel_um / 1000
    radii = np.abs(el.aperture.outline()).max(axis=0)
    axes = []
    pixels = 1
    for r in radii:
        count = 2 * float(r) / pitch if pitch else math.inf
        if not math.isfinite(count) or count > MAX_PIXELS or not 0 < pitch * pitch < math.inf:
            raise SceneError(f"'{detector}': choose a practical pixel_um for at most {MAX_PIXELS} pixels")
        whole = round(count) >= 1 and abs(count - round(count)) <= 1e-7
        n = round(count) if whole else math.ceil(count)
        pixels *= n
        if pixels > MAX_PIXELS:
            raise SceneError(f"'{detector}' exceeds {MAX_PIXELS} pixels. Increase pixel_um or reduce sensor size")
        axes.append((n, float(r) if whole else n * pitch / 2))
    x, y = [_pixel_edges(0, n, n, radius) for n, radius in axes]
    image, *_ = _bin(scene, result, detector, interval, None, effective, x, y, True, True, pitch * pitch,
                     batch_size, blocking)
    return Irradiance(image, el.pixel_um)


def _bin(scene, result, detector, interval, wavelength_nm, effective, x_edges, y_edges, include_right, include_top,
         area, batch_size, blocking):
    if type(batch_size) is not int or not 1 <= batch_size <= 2**31 - 1:
        raise SceneError("batch_size must be a positive integer up to 2147483647")
    ny, nx = len(y_edges) - 1, len(x_edges) - 1
    image = np.zeros((ny, nx), dtype=np.float64)
    first, stop = interval
    notes = []
    excluded = 0.0
    surface = next(i for i, s in enumerate(scene.traced_surfaces) if s.name == detector)
    direction = {"both": 0, "forward": 1, "backward": -1}[effective]
    request = (surface, first, stop, wavelength_nm or 0., direction, x_edges, y_edges,
               include_right, include_top, image)
    if not isinstance(result, TraceResult):
        if result is None:
            scene = scene.without_couplings()
            amount = stream_image(scene, request, batch_size, blocking)
            if amount is None:
                result = trace(scene, block=blocking, wave=False, record_segments=False)
                notes = result.notes
            else:
                excluded = amount
        else:
            excluded = result.accumulate_image(request, batch_size)
    if isinstance(result, TraceResult) and (hits := result.detector_hits.get(detector)) is not None:
        from .._native import native

        excluded = native.bin_power(hits["x"], hits["y"], hits["power"], hits["ray"], hits["wavelength_nm"],
                                    hits["dir"], request)
    binned = float(image.sum())
    with np.errstate(over="ignore"):
        image /= area
    peak = float(image.max())
    if not math.isfinite(peak) or not math.isfinite(binned + excluded):
        raise SceneError(f"irradiance at '{detector}' overflowed. Increase size_mm or reduce source power")
    return image, binned, excluded, peak, notes


def irradiance(
    scene: Scene,
    result: TraceResult | ImageTrace | None,
    detector: str,
    *,
    bins: tuple[int, int] | list[int] | None = None,
    pixel_roi: tuple[int, int, int, int] | list[int] | None = None,
    size_mm: tuple[float, float] | list[float] | None = None,
    center_mm: tuple[float, float] | list[float] | None = None,
    source: str | None = None,
    wavelength_nm: float | None = None,
    direction: str = "both",
    batch_size: int = 65536,
    blocking: bool = True,
) -> dict:
    """Bin power per mm² on a [columns, rows] grid of [width, height] mm around local [x, y].

    Pass None as result to accumulate the image directly during transport. Implicit
    geometric launches use at most batch_size rays per chunk before polarization copies.
    Wave sources and angular film tables use the full driver for polarization and coatings.
    By default the window encloses the active aperture symmetrically about the axis. Direction
    refers to travel along the detector normal. Selecting both retains the scene's own restriction.
    Excluded power is the share outside the window after all three hit filters have been applied.
    """
    el, effective = scene.detector_direction(detector, direction)
    face = el.surfaces[0]
    interval = _source_range(scene, result, source)
    if wavelength_nm is not None:
        waves = sorted({s.wavelength_nm for s in scene.sources if source is None or s.name == source})
        if not _finite(wavelength_nm) or wavelength_nm not in waves:
            raise SceneError(f"wavelength_nm must match a selected source exactly. Choose one of {waves}")

    metadata = {}
    include_right = include_top = True
    if pixel_roi is not None:
        if bins is not None or size_mm is not None or center_mm is not None:
            raise SceneError("pixel_roi already specifies the grid. Drop bins, size_mm and center_mm")
        left, bottom, nx, ny, columns, rows = _pixel_window(el, pixel_roi)
        bins = nx, ny
        metadata = {"pixel_roi": list(pixel_roi), "sensor_pixels": [columns, rows]}
        include_right, include_top = left + nx == columns, bottom + ny == rows
    if bins is None:
        bins = (64, 64)
    if (not isinstance(bins, (list, tuple)) or len(bins) != 2
            or not all(type(n) is int and 1 <= n <= MAX_AXIS for n in bins)):
        raise SceneError(f"bins needs [columns, rows], each an integer from 1 to {MAX_AXIS}")
    nx, ny = bins
    if nx * ny > MAX_BINS:
        raise SceneError(f"{nx} by {ny} bins exceeds {MAX_BINS} pixels. Reduce bins")
    if pixel_roi is None:
        if size_mm is None:
            size_mm = (2 * np.max(np.abs(el.aperture.outline()), axis=0)).tolist()
        width, height = _pair(size_mm, "size_mm")
        cx, cy = _pair((0., 0.) if center_mm is None else center_mm, "center_mm")
        dx, dy = width / nx, height / ny
        x_edges, y_edges = _edges(cx, width, nx), _edges(cy, height, ny)
    else:
        assert el.pixel_um is not None
        dx = dy = el.pixel_um / 1000
        width, height = nx * dx, ny * dy
        cx, cy = (left + (nx - columns) / 2) * dx, (bottom + (ny - rows) / 2) * dy
        x_edges = _pixel_edges(left, nx, columns, el.aperture.size[0])
        y_edges = _pixel_edges(bottom, ny, rows, el.aperture.size[1])
    area = dx * dy
    if min(dx, dy) <= 0 or not 0 < area < math.inf:
        raise SceneError("size_mm needs positive width and height with a finite, nonzero pixel area")

    image, binned, excluded, peak, notes = _bin(scene, result, detector, interval, wavelength_nm, effective,
                                                x_edges, y_edges, include_right, include_top, area, batch_size, blocking)
    if result is None:
        metadata["diagnostics"] = notes
    x_axis, y_axis, normal = face.frame
    return {
        **metadata, "model": "geometric", "detector": detector, "source": source, "wavelength_nm": wavelength_nm,
        "direction": direction, "effective_direction": effective,
        "frame": {"origin_mm": list(face.origin), "x_axis": list(x_axis), "y_axis": list(y_axis),
                  "normal": list(normal)},
        "bins": [nx, ny], "size_mm": [width, height], "center_mm": [cx, cy], "pixel_size_mm": [dx, dy],
        "selected_power": binned + excluded, "binned_power": binned, "excluded_power": excluded,
        "peak_power_per_mm2": peak, "irradiance_per_mm2": image.tolist(),
    }
