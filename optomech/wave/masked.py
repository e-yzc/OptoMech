"""Focal-plane ISO moments for an isolated, clipped Gaussian and an ideal lens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..scene import Scene
from .launch import FieldError

#: Where the masked field replaces the beamlets: the beamlet moments read width and M^2 low by 3 to 4 times the share
#: of the light their field lacks (wave.edge_share; they converge slowly with
#: rays), so with BEAMLET_ERROR_PER_SHARE times that share above MASKED_ABOVE (a relative error of 0.02) the
#: masked field is taken, below it the beamlets, which cost nothing extra. The masked field uses no rays, so the
#: choice never depends on the ray count, only on what the beamlets lack.
MASKED_ABOVE = 0.02
BEAMLET_ERROR_PER_SHARE = 4.0


@dataclass(frozen=True)
class Pupil:
    waist: float
    wavelength: float
    waist_to_stop: float
    gap: float
    focal_length: float
    opening: float  # circle radius or distance from the beam axis to the knife
    knife_axis: int | None  # detector axis perpendicular to the knife

    @property
    def moments(self) -> dict:
        """The masked-field moments, computed once per pupil geometry (cached across traces on the equal Pupil)."""
        return pupil_moments(self)


@lru_cache(maxsize=256)
def pupil_moments(pupil: Pupil) -> dict:
    """The masked moments of a pupil, once per pupil geometry, each by its 1-D form: a knife edge by masked_knife
    (equal to masked_moments to rounding, in tens of ms), a centred round pupil by masked_round's Hankel transform
    (15 to 170 ms, and closer to the continuum than masked_moments, whose 1024 grid makes the pupil's edge a staircase:
    M^2 2e-3 to 3e-3 off at 0.7 to 1.0 radii). masked_moments, the 2-D sum, stays the reference they are tested
    against."""
    # Both import Pupil from here.
    if pupil.knife_axis is not None:
        from .masked_knife import knife_moments

        return knife_moments(pupil)
    from .masked_round import round_moments

    return round_moments(pupil)


def focal_pupil(scene: Scene, detector: str) -> Pupil | None:
    """Select masked propagation only for the single-cut, near-collimated geometry of the radius sweeps."""
    # A passive monitor samples the beam without changing the pupil or the focal plane.
    optics = [el for el in scene.elements if el.type != "monitor"]
    if len(scene.sources) != 1 or len(optics) not in (2, 3):
        return None
    (src,) = scene.sources
    if src.type != "gaussian" or scene.obstacles or scene.extra_blockers or scene.polarized:
        return None
    elements = {e.type: e for e in optics}
    expected = {"ideal_lens", "detector"} if len(optics) == 2 else {"block", "ideal_lens", "detector"}
    if elements.keys() != expected:
        return None
    lens, det = elements["ideal_lens"], elements["detector"]
    if det.name != detector or any(e.mount or e.surfaces[0].frame != det.surfaces[0].frame for e in optics):
        return None
    if lens.aperture.shape != "circle" or det.aperture.shape != "circle" or src.frame[2] != det.axis:
        return None
    frame = np.array(det.surfaces[0].frame)

    def position(e):
        return frame @ (np.asarray(e.position) - src.position)

    lx, ly, z_lens = position(lens)
    dx, dy, z_det = position(det)
    f = lens.surfaces[0].focal_length
    if max(abs(lx), abs(ly), abs(dx), abs(dy)) > 1e-9 or f <= 0 or not math.isclose(z_det - z_lens, f):
        return None
    w = src.waist_diameter / 2
    lam = src.wavelength_nm * 1e-6
    zr = math.pi * w**2 / lam
    stop = elements.get("block")
    x, y, z = position(stop or lens)
    gap = z_lens - z
    d = z - src.waist_position
    # A near-waist stop, a paraxial focus, and a detector covering the entire ISO window.
    # Keep the two far planes away from a singular ray-transfer matrix (40 focused Rayleigh ranges).
    if (
        z <= 0
        or not 0 <= gap <= 0.025 * f
        or abs(d) > 0.02 * zr
        or f / zr > 0.015
        or w / f > 0.025
        or det.aperture.radius < 10 * lam * f / (math.pi * w)
    ):
        return None
    local_w = w * math.hypot(1, d / zr)
    axis = None
    if stop is None:
        opening = lens.aperture.radius
        ratio = round(opening / local_w, 12)
        # Below 0.70 local radii the masked field's M^2 is off by more than 2% from the closed form (_cut_focus_iso):
        # 1.7% at 0.70, 2.5% at 0.6, 4.0% at 0.5, 10.9% at 0.3 (its width stays within 0.4%). There is no upper limit:
        # 3.0, 3.5 and 4.0 agree to 1e-5 (and the beamlets are taken there, with next to no share cut).
        if lens.surfaces[0].stop_radius < 4 * local_w or ratio < 0.70:
            return None
    else:
        if stop.aperture.shape != "rectangle" or lens.aperture.radius < 4 * local_w:
            return None
        half = np.asarray(stop.aperture.size)
        centre = np.abs([x, y])
        edges = centre - half
        axis = int(np.argmax(edges))
        opening = float(edges[axis])
        ratio = round(opening / local_w, 12)  # subtracting the block half-width loses a few ulps
        # Below 0.35 the knife's M^2 is off by more than 2% (2.06% at 0.25, 2.9% at 0.1; closed form
        # _knife_focus_iso); no upper limit, as for the round pupil.
        if ratio < 0.35 or edges[1 - axis] > -4 * local_w or centre[axis] + half[axis] < 4 * local_w:
            return None
    return Pupil(w, lam, d, gap, f, opening, axis)


class PupilHits(dict[str, np.ndarray]):
    """Full detector packet with its physical pupil. A sliced packet only has its selected beamlets."""

    def __init__(self, hits: dict[str, np.ndarray], pupil: Pupil):
        super().__init__(hits)
        self.pupil = pupil


def masked_moments(pupil: Pupil, n: int = 1024, span: float = 8, samples: int = 240) -> dict:
    """Fresnel propagation from the hard stop to the focus and two divergence planes (mm)."""
    w, lam, f, gap = pupil.waist, pupil.wavelength, pupil.focal_length, pupil.gap
    k = 2 * np.pi / lam
    zr = np.pi * w**2 / lam
    u = (np.arange(n) + 0.5 - n / 2) * (span * w / n)
    r2 = u[:, None] ** 2 + u**2
    incident = np.exp(-r2 / (w**2 * (1 + 1j * pupil.waist_to_stop / zr)))
    if pupil.knife_axis is None:
        field = incident * (r2 <= pupil.opening**2)
    else:
        # Reflection about the beam centre preserves all central second moments.
        keep = u <= pupil.opening
        field = incident * (keep if pupil.knife_axis == 0 else keep[:, None])
    focus_sigma = lam * f / (2 * np.pi * w)
    # Measure divergence well outside the clipped focus; f**2/zr is the uncut Rayleigh range.
    far = 40 * f**2 / zr
    variances = []
    for offset in (0, -far, far):
        z = f + offset
        a = 1 - z / f
        b = z + gap * a
        amplitude = field * np.exp(0.5j * k * a / b * r2)
        sigma = np.full(2, math.hypot(focus_sigma, offset * w / (2 * f)))
        centre = np.zeros(2)
        # Midpoint quadrature over the three-width rectangle, centred on the beam.
        nodes = (np.arange(samples) + 0.5) / samples * 12 - 6
        for _ in range(80):
            x, y = centre[:, None] + sigma[:, None] * nodes
            fx = np.exp((-1j * k / b) * np.outer(x, u))
            fy = np.exp((-1j * k / b) * np.outer(y, u))
            intensity = abs(fy @ amplitude @ fx.T) ** 2
            marginal = np.array([intensity.sum(0), intensity.sum(1)]) / intensity.sum()
            coords = np.array([x, y])
            new_centre = (coords * marginal).sum(1)
            new_sigma = np.sqrt(((coords - new_centre[:, None]) ** 2 * marginal).sum(1))
            settled = max(abs(new_sigma / sigma - 1)) < 1e-5 and max(abs(new_centre - centre) / sigma) < 1e-5
            # Damping stabilizes the window when its boundary crosses a diffraction fringe.
            centre = (centre + new_centre) / 2
            sigma = (sigma + new_sigma) / 2
            if settled:
                break
        else:
            raise FieldError("Three-width measurement window did not converge")
        variances.append(sigma**2)
    here, minus, plus = variances
    angular = ((plus + minus) / 2 - here) / far**2
    covariance = (plus - minus) / (4 * far)
    if not np.all(angular > 0) or not np.all(here * angular > covariance**2):
        raise FieldError("Masked field has no resolved second-moment caustic")
    waist = np.sqrt(here - covariance**2 / angular)
    return {
        "beam_diameter_mm": 4 * np.sqrt(here),
        "waist_diameter_mm": 4 * waist,
        "waist_shift_mm": -covariance / angular,
        "rayleigh_range_mm": waist / np.sqrt(angular),
        "m2": 2 * k * waist * np.sqrt(angular),
        "axes_deg": 0.0,
    }
