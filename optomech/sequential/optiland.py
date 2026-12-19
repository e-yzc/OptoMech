"""Optional Optiland analysis of centred spherical singlets in air, with a fixed image plane.

Each colour gets a separate optic so Optiland uses the bench's index for that wavelength even in
its primary-wavelength paraxial calculations. Rotational symmetry reduces the uniformly filled
circular pupil to an equal-area radial quadrature for the geometric RMS spot.
"""

from __future__ import annotations

from importlib.metadata import version

import numpy as np

from ..parts.materials import refractive_index
from ..scene import SceneError
from .model import Prescription

_RINGS = 2048


def _trace_pupil(spec: Prescription, nm: float, height: np.ndarray):
    """Trace meridional rays from pupil heights in mm. Return optic, image rays and physical aperture mask."""
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.rays import RealRays

    wave = nm / 1000
    optic = Optic()
    surfaces = optic.surfaces
    surfaces.add(index=0, thickness=np.inf)
    # Leave the stop upstream of even a concave entrance face.
    surfaces.add(index=1, thickness=spec.lenses[0].diameter, is_stop=True)
    for i, lens in enumerate(spec.lenses):
        glass = IdealMaterial(n=float(refractive_index(lens.material, wave)))
        surfaces.add(index=2 + 2 * i, radius=lens.r1, thickness=lens.thickness, material=glass)
        surfaces.add(index=3 + 2 * i, radius=lens.r2, thickness=lens.gap_after, material="air")
    surfaces.add(index=2 + 2 * len(spec.lenses))
    optic.set_aperture("EPD", spec.entrance_pupil_mm)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(wave, is_primary=True)
    n = len(height)
    rays = RealRays(np.zeros(n), height.copy(), np.zeros(n), np.zeros(n), np.zeros(n),
                    np.ones(n), np.ones(n), np.full(n, wave))
    with np.errstate(divide="ignore", invalid="ignore"):
        surfaces.trace(rays)
    # Apply each physical aperture, including the back of a diverging lens. A ring represents
    # all azimuths, so its centroid is zero and the RMS radius needs only its meridional height.
    keep = np.asarray(rays.i) > 0
    for i, lens in enumerate(spec.lenses):
        for face in (2 + 2 * i, 3 + 2 * i):
            keep &= np.abs(surfaces[face].y) <= lens.diameter / 2
    keep &= np.isfinite(rays.y) & (rays.N > 0)
    return optic, rays, keep


def _at_wavelength(spec: Prescription, nm: float) -> dict:
    height = (spec.entrance_pupil_mm / 2) * np.sqrt((np.arange(_RINGS) + 0.5) / _RINGS)
    optic, rays, keep = _trace_pupil(spec, nm, height)
    with np.errstate(divide="ignore", invalid="ignore"):
        efl = float(np.asarray(optic.paraxial.f2()).item())
        # Optiland F2 is measured from the image, BFL from the last glass vertex.
        bfl = float(np.asarray(optic.paraxial.F2()).item()) + spec.lenses[-1].gap_after
    if not keep.any():
        raise SceneError(f"Optiland at {nm:g} nm: none of {_RINGS} pupil rings reached the image. "
                         "Check the lens diameters and spacing or reduce entrance_pupil_mm")
    return {
        "wavelength_nm": nm,
        "effective_focal_length_mm": efl if np.isfinite(efl) else None,
        "back_focal_length_mm": bfl if np.isfinite(bfl) else None,
        "rms_spot_radius_mm": float(np.sqrt(np.mean(rays.y[keep] ** 2))),
        "pupil_fraction": float(keep.mean()),
    }


def analyze(spec: Prescription) -> dict:
    """Return focal lengths (null for afocal systems) and the geometric spot at each wavelength."""
    try:
        rows = [_at_wavelength(spec, nm) for nm in spec.wavelengths_nm]
    except ModuleNotFoundError as exc:
        if exc.name != "optiland":
            raise
        raise SceneError("Sequential analysis needs Optiland, the 'design' extra: pip install \"optomech[design]\" (in a checkout: uv sync --extra design)") from exc
    return {"backend": "optiland", "version": version("optiland"), "pupil_rings": _RINGS, "wavelengths": rows}
