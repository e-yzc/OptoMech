"""Scalar field-angle imaging for centred prescriptions using the shared 2D transport."""

import math

import numpy as np

from ..scene import SceneError
from ..wave.angular import AngularGrid
from ..wave.mesh import _project
from ..wave.mesh_map import remap
from ..wave.mesh_trace import trace_mesh
from .imaging import _diffraction, _report, _transfer


def _pupil(prepared, source, direction, n):
    """A tilted plane wave through a circular stop in the first vertex plane.

    Rotational symmetry lets us trace in the tangential (world y) and
    sagittal (world z) frame. Every launch has the same axial coordinate.
    Phase at that plane depends on transverse position.
    """
    faces = list(prepared.scene.surfaces[:-1])
    frame = np.asarray(source.frame)
    base = np.asarray(faces[-1].origin)
    launch = np.asarray(source.position)
    # Centre the chief ray on the first vertex at every field angle.
    launch = direction*(launch @ frame[2])/(direction @ frame[2])
    hit, ray, _, _, valid = trace_mesh(faces, launch, direction, source.wavelength_nm)
    if not valid.item() or ray[0, 0, 0] <= 0:
        raise SceneError("The chief ray misses the exit pupil. Reduce the field angle.")
    chief = (hit[0, 0]-base) @ frame.T
    slope = ray[0, 0, 1]/ray[0, 0, 0]
    radius = prepared.spec.entrance_pupil_mm/2
    # Odd mesh includes the chief ray. The image FFT has separate padding.
    m = (n//2)*2 + 1
    grid = AngularGrid(2*radius, m, source.wavelength_nm, 1)
    u = grid.x
    aperture = np.hypot(u[:, None], u) <= radius
    origins = launch + u[:, None]*frame[0] + u[:, None, None]*frame[1]
    sheet = _project(faces, origins, direction, grid.pitch_mm, base, frame, grid, aperture=aperture)
    sheet.opl += u*(direction @ frame[0])
    sheet.opl -= sheet.opl[m//2, m//2]
    center = float(chief[0]+(sheet.z-chief[2])*slope)
    sheet.x -= center
    extent = float(np.max(np.hypot(sheet.x[sheet.valid], sheet.y[sheet.valid])))
    fraction = sheet.transmission.sum()/np.count_nonzero(aperture)
    return sheet, center, slope, extent, fraction


def _plane(pupils, distance, axis, tangent, *, full):
    # Remove a sphere centred on one reference chief, preserving lateral
    # colour. Recentring each wavelength separately would conceal it.
    ref, _, centre, slope, _, _ = pupils[len(pupils)//2]
    origin = centre+(distance-ref.z)*slope
    if any(distance <= sheet.z for sheet, *_ in pupils):
        raise SceneError("The sensor must lie beyond the exit pupil")
    pixel = min(s.wavelength_nm*1e-6*(distance-p.z)/(4.5*r) for p, s, _, _, r, _ in pupils)
    radius = np.hypot(axis[:, None], axis)
    psf = np.zeros_like(radius)
    sources = {}
    ideal = 0.
    n = len(axis)
    for sheet, source, center, slope, extent, power in pupils:
        wl = source.wavelength_nm*1e-6
        z = distance-sheet.z
        pitch = wl*z/(n*pixel)
        r2 = (sheet.x+center-origin)**2 + sheet.y**2
        opd = sheet.opl + r2/(np.sqrt(z*z+r2)+z)
        valid = sheet.valid
        if np.max(r2[valid]) > (.2*z)**2:
            raise SceneError("The exit cone exceeds the small-angle focal transform")
        step = 0.
        for i in (0, 1):
            active = (valid[1:] & valid[:-1]) if i == 0 else (valid[:, 1:] & valid[:, :-1])
            ds = np.hypot(np.diff(sheet.x, axis=i)[active], np.diff(sheet.y, axis=i)[active])
            difference = np.abs(np.diff(opd, axis=i)[active])
            step = max(step, float(np.max(difference*np.maximum(1., pitch/ds))/wl))
        if step >= .4 or 2*extent/pitch < 12:
            raise SceneError(f"Off-axis pupil undersampled at {source.wavelength_nm:g} nm. Increase samples.")
        amplitude = np.sqrt(np.divide(sheet.transmission, sheet.area, where=valid, out=np.zeros_like(opd)))
        pupil = remap(sheet.x, sheet.y, valid, amplitude*np.exp(2j*np.pi/wl*opd), axis*pitch)
        if not np.any(pupil):
            raise SceneError("Empty off-axis pupil grid. Increase samples.")
        mapped = np.vdot(pupil, pupil).real*pitch**2
        incident = sheet.transmission.sum()*sheet.pitch**2
        error = abs(mapped/incident-1.)
        if error > .1:
            raise SceneError("Off-axis pupil quadrature loses accuracy at the aperture. Increase samples.")
        image, peak = _diffraction(pupil)
        scale = power/(image.sum()*pixel**2)
        psf += image*scale
        ideal += peak*scale
        if full:
            waves = opd[valid]/wl
            weights = sheet.transmission[valid]
            rms = math.sqrt(np.average((waves-np.average(waves, weights=weights))**2, weights=weights))
            sources[source.name] = {
                "wavelength_nm": source.wavelength_nm, "power": float(power),
                "chief_image_mm": (tangent*(center+z*slope)).tolist(),
                "pupil_power_error": float(error),
                "opd_rms_waves": rms, "opd_pv_waves": float(np.ptp(waves)),
                "max_waves_per_sample": step, "strehl": float(image.max()/peak),
                "sagittal_mtf": _transfer(image.T, pixel)["mtf"], **_transfer(image, pixel)}
    result = _report(psf, pixel, psf.max()/ideal, sources, radius, full)
    result.update(reference_image_mm=(tangent*origin).tolist(), sagittal_mtf=_transfer(psf.T, pixel)["mtf"])
    return result


def off_axis(prepared, n, offsets, weights, field_deg):
    slopes = np.tan(np.radians(field_deg))
    tilt = math.hypot(*slopes)
    if not 0 < tilt <= .2:
        raise SceneError("Field slope outside the small-angle focal transform")
    tangent = slopes/tilt
    direction = np.array([1., tilt, 0.])/math.hypot(1., tilt)
    sources = [s for s, w in zip(prepared.scene.sources, weights, strict=True) if w]
    if len(sources)*(n+1)**2 > 4_500_000:
        raise SceneError("Reduce the grid or the number of wavelengths for off-axis imaging")
    pupils = []
    for source, weight in zip(prepared.scene.sources, weights, strict=True):
        if weight:
            p, center, slope, extent, fraction = _pupil(prepared, source, direction, n)
            pupils.append((p, source, center, slope, extent, weight*fraction))
    distance = prepared.spec.lenses[-1].gap_after
    axis = np.arange(n)-n//2
    return {"model": "scalar_off_axis", "samples": n, "weights": weights, "field_deg": list(field_deg),
            "tangential_axis": tangent.tolist(), "sagittal_axis": [-float(tangent[1]), float(tangent[0])],
            **_plane(pupils, distance, axis, tangent, full=True),
            "through_focus": [{"defocus_mm": d, **_plane(pupils, distance+d, axis, tangent, full=False)}
                              for d in offsets]}
