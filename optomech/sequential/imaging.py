"""Scalar incoherent imaging from meridional transport and a reference sphere."""

import math
from dataclasses import replace
from io import BytesIO

import numpy as np

from ..scene import SceneError, _is_number
from ..wave.fft import transform
from ..wave.surface_transport import pupil_map


def _transport(prepared, wavelength_nm):
    faces = list(prepared.scene.surfaces[:-1])
    entrance = prepared.spec.entrance_pupil_mm/2
    faces[0] = replace(faces[0], aperture_radius=min(faces[0].aperture_radius, entrance))
    return pupil_map(faces, np.array([1., 0., 0.]), math.inf, wavelength_nm)


def _reference(p, z, wl):
    r = p.radius_mm
    opd = p.opl_mm-p.opl_mm[0] + r*r/(np.hypot(z, r)+z)
    if np.max(np.abs(np.diff(opd))) >= .4*wl:
        raise SceneError("Exit pupil phase exceeds the resolution of the radial map")
    return opd, p.amplitude*np.exp((2j*np.pi/wl)*opd)


def exit_pupil(prepared, wavelength_nm):
    if not _is_number(wavelength_nm) or wavelength_nm not in prepared.spec.wavelengths_nm:
        raise SceneError("Choose a wavelength from the prescription")
    p = _transport(prepared, wavelength_nm)
    z = prepared.spec.lenses[-1].gap_after-p.distance_mm
    if z <= 0:
        raise SceneError("The image plane must lie after the exit pupil")
    opd, field = _reference(p, z, wavelength_nm*1e-6)
    return {"radius_mm": p.radius_mm, "opd_mm": opd, "field": field, "image_distance_mm": z}


def _diffraction(field):
    """PSF on a centred grid and peak of the same pupil with its phase removed."""
    ideal = np.abs(field).sum()**2
    intensity = np.fft.fftshift(np.abs(transform(field))**2)
    return intensity, ideal


def _transfer(intensity, pixel):
    """Positive horizontal slice of the incoherent transfer function including DC."""
    n = len(intensity)
    otf = transform(np.ascontiguousarray(np.fft.ifftshift(intensity), dtype=complex))[0, :n//2+1]
    otf /= otf[0]
    return {"frequency_lp_mm": (np.arange(len(otf))/(pixel*n)).tolist(),
            "otf": {"real": otf.real.tolist(), "imag": otf.imag.tolist()}, "mtf": np.abs(otf).tolist()}


def _plane(pupils, distance, n, *, full):
    # In the small-angle focal transform, dx * pixel = lambda * z / N.
    # Pad each exit pupil by at least 2.25 so the OTF support fits inside Nyquist.
    if any(distance <= p.distance_mm for _, p, _ in pupils):
        raise SceneError("The image plane must lie after the exit pupil")
    pixel = min(s.wavelength_nm*1e-6*(distance-p.distance_mm)/(4.5*p.radius_mm[-1]) for s, p, _ in pupils)
    axis = np.arange(n)-n//2
    radius = np.hypot(axis[:, None], axis[None, :])
    psf = np.zeros_like(radius)
    ideal = centre = 0.
    sources = {}
    for source, p, power in pupils:
        wl = source.wavelength_nm*1e-6
        z = distance-p.distance_mm
        dx = wl*z/(pixel*n)
        r = p.radius_mm
        opd, field = _reference(p, z, wl)
        step = float(np.max(np.abs(np.diff(opd)/np.diff(r)))*dx/wl)
        if step >= .4 or 2*r[-1]/dx < 12:
            raise SceneError(f"Exit pupil undersampled at {source.wavelength_nm:g} nm. Increase samples "
                             "or reduce the defocus range.")
        grid = radius*dx
        amplitude = np.interp(grid, r, p.amplitude, right=0)
        phase = (2j*np.pi/wl)*np.interp(grid, r, opd)
        image, peak = _diffraction(amplitude*np.exp(phase))
        scale = power/(image.sum()*pixel**2)
        # Radial integration avoids the pixelated aperture edge in on-axis Strehl.
        area = np.pi*r*r
        normal = power / (np.trapezoid(p.amplitude**2, area)*(wl*z)**2)
        reference = normal*np.trapezoid(p.amplitude, area)**2
        actual = normal*abs(np.trapezoid(field, area))**2
        ideal += reference
        centre += actual
        psf += image*scale
        if full:
            sources[source.name] = {"wavelength_nm": source.wavelength_nm, "power": float(power),
                                    "strehl": float(actual/reference), "exit_radius_mm": float(r[-1]),
                                    "sampled_strehl": float(image[n//2, n//2]/peak),
                                    "max_waves_per_sample": step, **_transfer(image, pixel)}
    return _report(psf, pixel, centre/ideal, sources, radius, full)


def _report(psf, pixel, strehl, sources, radius, full):
    result = {"pixel_mm": float(pixel), "power": float(psf.sum()*pixel**2),
              "strehl": float(strehl), **_transfer(psf, pixel)}
    if full:
        bins = np.bincount(np.ceil(radius).astype(int).ravel(), weights=psf.ravel())
        result["encircled_energy"] = {"radius_mm": (np.arange(len(bins))*pixel).tolist(),
                                      "fraction": (bins.cumsum()/bins.sum()).tolist()}
        result["psf_per_mm2"] = psf.tolist()
        result["by_source"] = sources
    return result


def imaging(prepared, *, samples=128, defocus_mm=None, weights=None, field_deg=None):
    """Uniform plane waves, unpolarized Fresnel transmission and incoherent spectral mixing."""
    if type(samples) is not int or not 32 <= samples <= 1024:
        raise SceneError("samples must be an integer from 32 to 1024")
    offsets = [] if defocus_mm is None else defocus_mm
    if (not isinstance(offsets, (list, tuple)) or len(offsets) > 25 or
            any(not _is_number(v) for v in offsets)):
        raise SceneError("defocus_mm must be a list of up to 25 finite offsets")
    sources = prepared.scene.sources
    if weights is None:
        weights = [s.power for s in sources]
    if (not isinstance(weights, (list, tuple)) or len(weights) != len(sources) or
            any(not _is_number(v) or v < 0 for v in weights) or not any(weights)):
        raise SceneError("Provide one non-negative weight per wavelength with positive total")
    total = math.fsum(weights)
    if field_deg is not None:
        if (not isinstance(field_deg, (list, tuple)) or len(field_deg) != 2 or
                any(not _is_number(a) or abs(a) >= 90 for a in field_deg)):
            raise SceneError("Give field_deg as two angles strictly between -90 and 90 degrees")
        if any(field_deg):
            from .off_axis import off_axis

            return off_axis(prepared, samples, offsets, [w/total for w in weights], field_deg)
    entrance = prepared.spec.entrance_pupil_mm/2
    pupils = []
    for s, weight in zip(sources, weights, strict=True):
        if weight:
            p = _transport(prepared, s.wavelength_nm)
            fraction = np.trapezoid(p.transmission, p.input_radius_mm**2)/entrance**2
            pupils.append((s, p, weight/total*fraction))
    z = prepared.spec.lenses[-1].gap_after
    return {"model": "scalar_reference_sphere", "samples": samples, "weights": [w/total for w in weights],
            **_plane(pupils, z, samples, full=True),
            "through_focus": [{"defocus_mm": d, **_plane(pupils, z+d, samples, full=False)} for d in offsets]}


def image_png(report: dict) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4), layout="constrained")
    psf, mtf = fig.subplots(1, 2)
    n, dx = report["samples"], report["pixel_mm"]*1000
    edges = (-(n//2+.5)*dx, (n-n//2-.5)*dx)
    psf.imshow(report["psf_per_mm2"], origin="lower", extent=edges*2, cmap="inferno")
    axes = ("Tangential", "Sagittal") if "field_deg" in report else ("x", "y")
    psf.set(title="Point spread function", xlabel=f"{axes[0]} (µm)", ylabel=f"{axes[1]} (µm)")
    mtf.plot(report["frequency_lp_mm"], report["mtf"], label=axes[0])
    if "field_deg" in report:
        mtf.plot(report["frequency_lp_mm"], report["sagittal_mtf"], label=axes[1])
        mtf.legend()
    mtf.set(title="Modulation transfer", xlabel="Spatial frequency (lp/mm)", ylabel="MTF", ylim=(0, 1.02))
    buf = BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return buf.getvalue()
