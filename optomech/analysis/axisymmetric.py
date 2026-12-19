"""Experimental scalar fibre coupling from a centred lens's angular spectrum.

Each sunflower sample represents an annulus. A ray hitting the fibre plane at x
with transverse direction p has angular phase k (OPL - p.x). Propagate each angular
component to every requested axial offset before projecting onto the Fourier
transform of the Gaussian mode. No beamlets, fit or separation of aberration orders.
"""

from __future__ import annotations

import math

import numpy as np

from ..engine.trace import trace
from ..scene import Scene, SceneError
from .diffraction import _backend


def _scan(directions, path_mm, powers, wavelength_mm, mode_radius_mm, offsets_mm):
    """Project on a radially sampled direction-cosine disk, with area pi d(|p|²)."""
    h = _backend()
    k = 2 * math.pi / wavelength_mm
    p = directions[:, :2]
    t = np.sum(p*p, axis=1)
    if t[0] > 1e-18 or np.any(np.diff(t) <= 0) or np.any(directions[:, 2] <= 0):
        raise SceneError("angular pupil must be centred, forward and monotone in launch radius")
    if t[-1] > .35**2:
        raise SceneError("angular pupil exceeds NA 0.35. Use a resolved field for this high-angle beam")
    # The launch weights already give half weight to the innermost and outermost ray.
    area = math.pi * np.gradient(t)
    area[[0, -1]] *= .5
    grid = h.CartesianGrid(h.UnstructuredCoords([p[:, 0], p[:, 1]]), weights=area)
    # Fourier transform of exp(-r²/w²) has 1/e amplitude radius lambda/(pi w).
    angular_radius = wavelength_mm / (math.pi * mode_radius_mm)
    if np.max(np.diff(t)) > .1 * angular_radius**2:
        raise SceneError("increase source rays to resolve the fibre mode in the angular pupil")
    mode = h.make_gaussian_fiber_mode(2 * angular_radius)
    injector = h.SingleModeFiberInjection(grid, mode)
    # HCIPy normalizes on the finite disk. Restore the fraction of the full Gaussian in that disk.
    captured = -math.expm1(-2 * t[-1] / angular_radius**2)
    amplitude = np.sqrt(powers / area)
    power = float(powers.sum())
    rows = []
    for dz in offsets_mm:
        phase = k * (path_mm - path_mm[0] + dz * (directions[:, 2] - 1))
        step = float(np.max(np.abs(np.diff(phase))))
        if not step < math.pi:
            raise SceneError(f"at offset {dz:g} mm angular phase changes {step:.3g} rad per ring. "
                             "Increase source rays to resolve the phase below pi")
        field = h.Field(amplitude * np.exp(1j * phase), grid)
        coupled = float(injector.forward(h.Wavefront(field, wavelength_mm)).total_power) * captured
        rows.append(dict(offset_mm=float(dz), coupling=coupled/power, coupled_power=coupled, max_phase_step_rad=step))
    return rows


def fiber_scan(scene: Scene, detector: str, source: str, offsets_mm=(0.,)) -> dict:
    """Virtual axial fibre scan after a single rotationally symmetric lens in air."""
    if (not isinstance(offsets_mm, (list, tuple)) or not 1 <= len(offsets_mm) <= 501
            or not all(isinstance(z, (int, float)) and not isinstance(z, bool) and math.isfinite(z) for z in offsets_mm)):
        raise SceneError("offsets_mm needs 1 to 501 finite axial displacements in mm")
    el, _ = scene.detector_direction(detector, "forward")
    if el.mode_field is None:
        raise SceneError(f"'{detector}' needs fiber or mode_field_diameter")
    src = next((s for s in scene.sources if s.name == source), None)
    if (src is None or src.type != "gaussian" or src.waist_position != 0 or src.medium is not None
            or scene.polarized or src.linewidth_mhz is not None):
        raise SceneError(f"'{source}' needs a scalar monochromatic Gaussian launched at its waist in air")
    if not 128 <= src.rays <= 100000:
        raise SceneError(f"'{source}' needs 128 to 100000 rays for an angular scan")
    lenses = [e for e in scene.elements if e.type == "lens"]
    if len(lenses) != 1 or len(scene.elements) != 2:
        raise SceneError("fiber_scan supports one physical lens and one fibre detector only")
    lens = lenses[0]
    if any(s.aperture is not None or s.cylinder or s.curvature_y is not None for s in lens.surfaces):
        raise SceneError(f"'{lens.name}' must be a rotationally symmetric round lens")
    axis = np.array(src.frame[2])
    for element in (lens, el):
        delta = np.subtract(element.position, src.position)
        if np.linalg.norm(np.cross(axis, delta)) > 1e-8 or np.linalg.norm(np.cross(axis, element.axis)) > 1e-10:
            raise SceneError(f"'{element.name}' must be centred and coaxial with '{source}'")
    vertices = [float(np.dot(np.subtract(s.origin, src.position), axis)) for s in lens.surfaces]
    z = float(np.dot(np.subtract(el.position, src.position), axis))
    lam = src.wavelength_nm * 1e-6
    zr = math.pi * (src.waist_diameter/2)**2 / lam
    if min(vertices) <= 0 or max(vertices) >= z + min(0., *offsets_mm) or np.dot(axis, el.axis) < 0:
        raise SceneError(f"place '{lens.name}' after the source and all forward-facing fibre planes after the lens")
    if max(vertices) > .05 * zr:
        raise SceneError(f"'{source}' must be collimated at the lens (within 5% of its Rayleigh range)")
    result = trace(scene.without_couplings(), wave=False, record_segments=False)
    hits = result.detector_hits.get(detector)
    if hits is None:
        raise SceneError(f"no light reaches '{detector}'")
    first = result.chief_ray_ids[source]
    indices = np.flatnonzero((hits["ray"] >= first) & (hits["ray"] < first + src.rays))
    indices = indices[np.argsort(hits["ray"][indices])]
    if (not np.array_equal(hits["ray"][indices], np.arange(first, first+src.rays))
            or np.unique(hits["path"][indices]).size != 1 or np.any(hits["power"][indices] <= 0)
            or any(result.surface_wrong_medium)):
        raise SceneError(f"'{detector}' must receive all {src.rays} rays of '{source}' on one unclipped path")
    directions = hits["dir"][indices]
    xy = np.stack((hits["x"][indices], hits["y"][indices]), axis=1)
    path = hits["opl"][indices] - np.sum(directions[:, :2] * xy, axis=1)
    radius = float(hits["mode_radius_mm"][indices[0]])
    powers = hits["power"][indices]
    rows = _scan(directions, path, powers, lam, radius, offsets_mm)
    return dict(model="scalar axisymmetric angular spectrum", backend="HCIPy", version=_backend().__version__,
                detector=detector, source=source, rays=src.rays, wavelength_nm=src.wavelength_nm,
                mfd_um=2000*radius, received_power=float(powers.sum()), samples=rows,
                best=max(rows, key=lambda row: row["coupling"]), diagnostics=result.notes)
