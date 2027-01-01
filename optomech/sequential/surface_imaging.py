"""Scalar diffraction for ordered ray tables, in the local image frame.

Follow each ray back from the image to a sphere centred on the chosen
image point. Its optical path there supplies phase. Projected coordinates
on that sphere divided by radius and in-medium wavelength are the spatial
frequencies conjugate to displacement on the sensor.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

from .._native import native
from ..scene import SceneError, _is_number
from ..wave.mesh_map import jacobian, remap
from .imaging import _diffraction, _transfer
from .surfaces import SurfaceTrace


def _chief(ray, offset):
    if ray[8] or abs(ray[4]) < 1e-10:
        raise SceneError("The chief ray misses or grazes the image plane")
    return ray[:2] + offset * ray[2:4] / ray[4]


def _radius(trace, i, origin, offset):
    """Image the stop centre using a paraxial ray of unit initial slope."""
    table = trace.tables[i]
    if not trace.frames:
        height, slope = 0.0, 1.0
        for j in range(trace.stop_index + 1, len(table)):
            height += slope * (table[j, 0] - table[j - 1, 0])
            ratio = -1.0 if trace.mirror[j] else table[j, 3] / table[j, 4]
            slope = ratio * slope + (ratio - 1) * (table[j, 1] + 2 * trace.a2[j]) * height
        if abs(slope) > 1e-12:
            return math.hypot(*origin, height / slope + offset)
    # A tilted system has no unique axial pupil. Use the last optical
    # vertex as the reference point, also for an infinite exit pupil.
    frames = list(trace.system.frames())
    vertex = frames[trace.numbers[-2] - 1][0]
    image, rotation = frames[-1]
    return float(np.linalg.norm(image + rotation @ [*origin, offset] - vertex))


def reference_sphere(trace, i, rays, *, offset=0.0, origin=None, chief=0):
    """Piston-free OPD and local XYZ (mm) for valid rows, chief first by default."""
    if origin is None:
        origin = _chief(rays[chief], offset)
    radius = _radius(trace, i, origin, offset)
    if not math.isfinite(radius) or radius <= 1e-10:
        raise SceneError("No finite reference sphere at this image position")
    delta = np.empty((len(rays), 3))
    delta[:, :2] = rays[:, :2] - origin
    delta[:, 2] = -offset
    direction = rays[:, 2:5]
    along = np.sum(delta * direction, axis=1)
    perpendicular = delta - along[:, None] * direction
    transverse_sq = np.sum(perpendicular**2, axis=1)
    if not np.all(transverse_sq < radius**2):
        raise SceneError("Some rays miss the reference sphere. Check focus and field angle.")
    # Stable form for distance from sensor back to sphere, plus the common
    # radius. Avoid subtracting two large lengths near diffraction focus.
    chord = np.sqrt(radius**2 - transverse_sq)
    correction = -along + transverse_sq / (radius + chord)
    opd = rays[:, 6] - rays[chief, 6] + trace.tables[i][-1, 3] * (correction - correction[chief])
    xyz = perpendicular - chord[:, None] * direction
    return opd, xyz, radius


def _unrestricted(prepared):
    trace = prepared.surface_trace
    trace.system.require_basic_faces("surface diffraction")
    if trace.system.surfaces[-1].semi_diameter is None:
        return trace
    # An image-plane field stop crops a formed image. It cannot vignette
    # the upstream pupil. Compute the optical PSF before detector cropping.
    spec = trace.system.configured({trace.numbers[-1]: {"semi_diameter": None}})
    return SurfaceTrace(spec, prepared.rays)


@dataclass
class _Bundle:
    index: int
    rays: np.ndarray
    mask: np.ndarray
    pitch: float
    chief: int


def _bundle(trace, i, field, samples):
    # Keep the chief exactly on a mesh node, even for an even FFT size.
    m = 2 * (samples // 2) + 1
    # Integer coordinates keep diametrically opposite rim points paired
    # even when the normalized mesh step is not exactly representable.
    axis = np.arange(m) - m // 2
    x, y = np.meshgrid(axis, axis)
    disk = x * x + y * y <= (m // 2) ** 2
    xy = np.column_stack((x[disk], y[disk])) / (m // 2)
    rays = trace.sample(i, field, xy)
    if np.any(rays[:, 8] == 4):
        raise SceneError("Iterative aiming failed on the diffraction pupil")
    mid = len(rays) // 2
    _chief(rays[mid], 0.0)
    valid = (rays[:, 8] == 0) & (rays[:, 5] > 0)
    if not valid[mid] or np.count_nonzero(valid) < 16:
        raise SceneError("Diffraction needs a transmitted chief and at least 16 illuminated pupil samples")
    if np.any(rays[valid, 4] * rays[mid, 4] <= 0):
        raise SceneError("The pupil contains rays crossing opposite sides of the sensor")
    disk[disk] = valid
    return _Bundle(i, rays[valid], disk, 2.0 / (m - 1), int(np.count_nonzero(valid[:mid])))


@dataclass
class _Pupil:
    u: np.ndarray
    v: np.ndarray
    opd: np.ndarray
    field: np.ndarray
    valid: np.ndarray
    radius: float
    wave: float
    step: float
    power: float
    flux: np.ndarray


def _project(trace, bundle, origin, offset):
    i, rays, mask = bundle.index, bundle.rays, bundle.mask
    opd, xyz, radius = reference_sphere(trace, i, rays, origin=origin, offset=offset, chief=bundle.chief)
    wave = trace.system.wavelengths_nm[i] * 1e-6
    grid = np.zeros((*mask.shape, 4))
    grid[mask] = np.column_stack((xyz[:, :2], opd, rays[:, 5]))
    u, v, path, power = np.moveaxis(grid, -1, 0)
    area = jacobian(u, v, mask, bundle.pitch)
    valid = area > 0
    step = 0.0
    for line, live in ((path, valid), (path.T, valid.T)):
        neighbors = np.diff(line, axis=0)[live[1:] & live[:-1]]
        step = max(step, float(np.max(np.abs(neighbors), initial=0)) / wave)
    if step >= 0.45:
        raise SceneError("Pupil phase undersampled. Increase samples or move the image closer to focus.")
    field = np.zeros(mask.shape, dtype=complex)
    amplitude = np.sqrt(power[valid] / (area[valid] * bundle.pitch**2))
    field[valid] = amplitude * np.exp(2j * np.pi / wave * path[valid])
    # Isolated rim nodes carry incident flux even when a transverse
    # derivative cannot be formed there. Include them in total power
    # and let the raster quadrature check measure their omission.
    return _Pupil(u, v, path, field, valid, radius, wave, step, float(power.sum()), power[valid])


def exit_pupil(prepared, wavelength_nm):
    """Two-dimensional complex pupil and coordinates at the first specified field."""
    trace = _unrestricted(prepared)
    if not _is_number(wavelength_nm) or wavelength_nm not in trace.system.wavelengths_nm:
        raise SceneError("Choose a wavelength from the prescription")
    i = trace.system.wavelengths_nm.index(wavelength_nm)
    bundle = _bundle(trace, i, trace.fields[0], 256)
    pupil = _project(trace, bundle, bundle.rays[bundle.chief, :2], 0.0)
    return dict(
        x_mm=pupil.u,
        y_mm=pupil.v,
        radius_mm=np.hypot(pupil.u, pupil.v),
        field=pupil.field,
        opd_mm=pupil.opd,
        valid=pupil.valid,
        image_distance_mm=pupil.radius,
        field_deg=list(trace.fields[0]),
    )


def _report(psf, pixel, ideal, full):
    try:
        report = json.loads(native.ordered_transfer(psf, pixel, float(psf.max() / ideal), full))
    except ValueError as exc:
        raise SceneError(str(exc)) from None
    report["sagittal_mtf"] = _transfer(psf.T, pixel)["mtf"]
    return report


def _plane(trace, bundles, weights, n, rotation, offset, full):
    if not trace.frames:
        gap = trace.system.surfaces[-2].thickness
        if (gap + offset) * gap <= 0:
            raise SceneError("Image plane must remain beyond the last surface")
    primary = trace.system.primary - 1
    ref = next((b for b in bundles if b.index == primary), bundles[0])
    origin = _chief(ref.rays[ref.chief], offset)
    sheets = []
    bandwidth = 0.0
    for bundle in bundles:
        p = _project(trace, bundle, origin, offset)
        scale = trace.tables[bundle.index][-1, 3] / (p.wave * p.radius)
        mid = len(p.u) // 2
        # Removing a constant angular carrier has no effect on intensity.
        x = (p.u - p.u[mid, mid]) * scale
        y = (p.v - p.v[mid, mid]) * scale
        extent = float(np.hypot(x[p.valid], y[p.valid]).max())
        bandwidth = max(bandwidth, extent)
        sheets.append((p, x, y, extent))
    # Incoherent OTF support is twice the pupil radius. Sample beyond
    # Nyquist on a common physical grid for every active wavelength.
    pixel = 1 / (4.5 * bandwidth)
    df = 1 / (n * pixel)
    axis = (np.arange(n) - n // 2) * df
    psf = np.zeros((n, n))
    ideal = 0.0
    sources = {}
    for bundle, (p, x, y, extent) in zip(bundles, sheets, strict=True):
        i = bundle.index
        if extent / df < 5:
            raise SceneError("Pupil diameter undersampled. Increase samples.")
        tx, ty = rotation
        field = remap(
            tx * x + ty * y, -ty * x + tx * y, p.valid, p.field, axis, opl=p.opd, live=p.valid, half_wave=0.5 * p.wave
        )
        pitch = df * p.wave * p.radius / trace.tables[i][-1, 3]
        error = abs(float(np.sum(abs(field) ** 2)) * pitch**2 / p.power - 1)
        if not error <= 0.12:
            raise SceneError("Pupil power quadrature undersampled. Increase samples.")
        image, peak = _diffraction(field)
        incident = weights[i] * p.power
        factor = incident / (float(image.sum()) * pixel**2)
        psf += image * factor
        ideal += peak * factor
        if full:
            row = _report(image, pixel, peak, False)
            paths = p.opd[p.valid] / p.wave
            flux = p.flux
            mean = np.average(paths, weights=flux)
            row.update(
                wavelength_nm=trace.system.wavelengths_nm[i],
                power=incident,
                chief_image_mm=_chief(bundle.rays[bundle.chief], offset).tolist(),
                pupil_power_error=error,
                max_waves_per_sample=p.step,
                opd_rms_waves=float(np.sqrt(np.average((paths - mean) ** 2, weights=flux))),
                opd_pv_waves=float(np.ptp(paths)),
                reference_radius_mm=p.radius,
            )
            sources[f"source_{i + 1}"] = row
    report = _report(psf, pixel, ideal, full)
    report["reference_image_mm"] = origin.tolist()
    if full:
        report.update(by_source=sources, psf_per_mm2=psf.tolist())
    return report


def imaging(prepared, *, samples=128, defocus_mm=None, weights=None, field_deg=None):
    """Focal PSF and incoherent OTF, before cropping by the sensor."""
    from .design import normalize_fields

    trace = _unrestricted(prepared)
    field = trace.fields[0] if field_deg is None else normalize_fields([field_deg])[0]
    if type(samples) is not int or not 32 <= samples <= 1024:
        raise SceneError("samples must be an integer from 32 to 1024")
    offsets = [] if defocus_mm is None else defocus_mm
    if not isinstance(offsets, (list, tuple)) or len(offsets) > 25 or any(not _is_number(v) for v in offsets):
        raise SceneError("defocus_mm must be a list of up to 25 finite offsets")
    if weights is None:
        weights = trace.system.wavelength_weights
    if (
        not isinstance(weights, (list, tuple))
        or len(weights) != len(trace.tables)
        or any(not _is_number(v) or v < 0 for v in weights)
        or not any(weights)
    ):
        raise SceneError("Provide one non-negative weight per wavelength with positive total")
    total = math.fsum(weights)
    weights = [w / total for w in weights]
    if sum(w > 0 for w in weights) * (samples + 1) ** 2 > 4_500_000:
        raise SceneError("Reduce grid size or number of active wavelengths")
    bundles = [_bundle(trace, i, field, samples) for i, w in enumerate(weights) if w]
    tx, ty = map(math.tan, map(math.radians, field))
    length = math.hypot(tx, ty)
    tangent = (tx / length, ty / length) if length else (1.0, 0.0)
    report = _plane(trace, bundles, weights, samples, tangent, 0.0, True)
    report.update(
        model="scalar_surface_sphere",
        samples=samples,
        weights=weights,
        field_deg=list(field),
        tangential_axis=list(tangent),
        sagittal_axis=[-tangent[1], tangent[0]],
        before_sensor_crop=True,
        through_focus=[
            dict(defocus_mm=d, **_plane(trace, bundles, weights, samples, tangent, d, False)) for d in offsets
        ],
    )
    return report
