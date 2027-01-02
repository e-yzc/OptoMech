"""A single-mode fibre's mode field diameter at any wavelength of its band, from its catalog record.

The fundamental mode of a step-index fibre is close to a Gaussian of 1/e^2 field radius w, and Marcuse's fit gives
w over the core radius a as a function of the normalised frequency V = 2 pi a NA / lambda alone:

    w / a = 0.65 + 1.619 V^-1.5 + 2.879 V^-6      (D. Marcuse, Bell Syst. Tech. J. 56, 703 (1977); within 1% for
                                                    1.2 < V < 2.4, the single-mode range)

V is 2.405 at the cutoff wavelength (where LP11 is first guided), so V = 2.405 lambda_c / lambda, and the mode field
diameter at lambda is MFD = 2 a f(2.405 lambda_c / lambda): a model of two numbers, a and lambda_c. A vendor states
the MFD at one or a few wavelengths (as a nominal value and a tolerance, or as a range), a nominal NA and core that
are not the ones that reproduce it (the NA is measured at a far-field power level), and a cutoff. The model is fitted
to the vendor's MFD (`fit`): with two points or more, a and lambda_c both, least squares in log MFD; with one, a alone
and lambda_c the stated cutoff (its nominal value, or the middle of its range). The fitted lambda_c is a parameter of
the fit, not a measured cutoff: where the MFD points ask for it (SMF-28 at 1310 and 1550 nm) it can lie above the
vendor's cable cutoff.

A fibre is single-mode and its MFD is specified only in its operating band (`optical.wavelength_range_nm`): below the
cutoff it guides LP11 as well, which the coupling (an overlap with the fundamental mode) does not describe, and
beyond the band the fit would be extrapolated and the bend loss rises. `FiberMode.mfd_mm` refuses a wavelength
outside the band (ValueError); the scene loader turns that into a SceneError that names the fibre and its band."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import cast

V_CUTOFF = 2.405  # the first zero of J0: V at which LP11 is first guided


# (coefficient, exponent) of each term in Marcuse's fit, also embedded in the native catalog.
MARCUSE_TERMS = ((0.65, 0.0), (1.619, -1.5), (2.879, -6.0))


def w_over_a(v: float) -> float:
    """Marcuse's mode field radius over core radius at normalised frequency v."""
    return sum(c * v ** p for c, p in MARCUSE_TERMS)


def mfd_um(core_radius_um: float, cutoff_nm: float, wavelength_nm: float) -> float:
    """The model's mode field diameter (um) of a step-index fibre of this core radius and cutoff at a wavelength."""
    return 2 * core_radius_um * w_over_a(V_CUTOFF * cutoff_nm / wavelength_nm)


@dataclass(frozen=True)
class FiberMode:
    """A fibre's fundamental mode as fitted to its record: mfd_mm(wavelength) inside band_nm."""
    part: str
    core_radius_um: float  # fitted, um
    cutoff_nm: float  # fitted: V = 2.405 lambda_c / lambda
    band_nm: tuple[float, float]  # where the record says the fibre is single-mode and its MFD specified

    @property
    def na(self) -> float:
        """The NA the fit implies (V = 2 pi a NA / lambda at the cutoff)."""
        return V_CUTOFF * self.cutoff_nm * 1e-3 / (2 * math.pi * self.core_radius_um)

    def mfd_um(self, wavelength_nm: float) -> float:
        lo, hi = self.band_nm
        if not lo <= wavelength_nm <= hi:
            raise ValueError(f"fibre '{self.part}' is single-mode and specified from {lo:g} to {hi:g} nm only, not at "
                             f"{wavelength_nm:g} nm")
        return mfd_um(self.core_radius_um, self.cutoff_nm, wavelength_nm)

    def mfd_mm(self, wavelength_nm: float) -> float:
        return self.mfd_um(wavelength_nm) * 1e-3


def spec_points(record: dict) -> list[tuple[float, float, float, float]]:
    """(wavelength nm, nominal, lowest, highest) of each MFD the record states, um. A range gives its middle as
    the nominal value."""
    out = []
    for p in record["optical"]["mode_field_diameter_um"]:
        if "value" in p:
            tol = float(p.get("tolerance", 0.0))
            out.append((float(p["wavelength_nm"]), float(p["value"]), float(p["value"]) - tol, float(p["value"]) + tol))
        else:
            lo, hi = float(p["min"]), float(p["max"])
            out.append((float(p["wavelength_nm"]), (lo + hi) / 2, lo, hi))
    return out


def stated_cutoff(record: dict) -> float | None:
    """The record's nominal cutoff (nm): `cutoff_nm`, or the middle of `cutoff_range_nm`; None with only a bound."""
    opt = record["optical"]
    if "cutoff_nm" in opt:
        return float(opt["cutoff_nm"])
    if "cutoff_range_nm" in opt:
        return sum(float(v) for v in opt["cutoff_range_nm"]) / 2
    return None


def _radius_for(points, cutoff_nm: float) -> tuple[float, float]:
    """(core radius that fits the points best in log MFD at this cutoff, sum of squared log residuals)."""
    logs = [math.log(m / (2 * w_over_a(V_CUTOFF * cutoff_nm / wl))) for wl, m, _, _ in points]
    la = sum(logs) / len(logs)
    return math.exp(la), sum((x - la) ** 2 for x in logs)


def fit(record: dict) -> FiberMode:
    """The model (core radius, cutoff) of a fibre record, fitted to its stated MFD (module docstring)."""
    points = spec_points(record)
    band = cast(tuple[float, float], tuple(float(v) for v in record["optical"]["wavelength_range_nm"]))
    if len(points) == 1:
        cutoff = stated_cutoff(record)
        if cutoff is None:
            raise ValueError(f"fibre '{record['part_number']}' states one MFD and no nominal cutoff: the model needs "
                             "both, or two MFD points")
        radius, _ = _radius_for(points, cutoff)
        return FiberMode(record["part_number"], radius, cutoff, band)
    # Two parameters, two points or more: the cutoff by golden-section search in log MFD (one minimum: the ratio
    # of the MFDs at two wavelengths falls monotonically with V), the radius in closed form at each.
    shortest = min(p[0] for p in points)
    lo, hi = 0.3 * shortest, 1.5 * shortest
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = _radius_for(points, a)[1], _radius_for(points, b)[1]
    for _ in range(200):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = _radius_for(points, a)[1]
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = _radius_for(points, b)[1]
    cutoff = (lo + hi) / 2
    return FiberMode(record["part_number"], _radius_for(points, cutoff)[0], cutoff, band)


@cache
def mode(part_number: str) -> FiberMode:
    """The fitted mode of a catalog fibre."""
    from . import catalog

    return fit(catalog.load_part(part_number, "fiber"))


@dataclass(frozen=True)
class FiberEnd:
    """An exposed fibre facet at a single wavelength. All axes are world unit vectors.

    The mechanical axis points out of the fibre. The face normal tilts toward the clock
    direction. Deflection is positive for a beam bent away from that direction.
    """

    part_number: str
    wavelength_nm: float
    polish: str
    angle_deg: float
    clock_deg: float
    fiber_index: float
    external_index: float
    axis: tuple[float, float, float]
    normal: tuple[float, float, float]
    launch_axis: tuple[float, float, float]
    deflection_deg: float
    mfd_mm: float
    tangential_diameter_mm: float
    transmission: float

    @property
    def acceptance_axis(self) -> tuple[float, float, float]:
        """Incoming propagation direction that refracts onto the inward fibre axis."""
        x, y, z = self.launch_axis
        return -x, -y, -z

    @property
    def waist_diameter_mm(self) -> float:
        """Circular Gaussian with the area of the projected 1/e² intensity ellipse."""
        return math.sqrt(self.mfd_mm * self.tangential_diameter_mm)

    def _scene_position(self, position) -> list[float]:
        from ..scene.values import _vec

        if self.external_index != 1:
            raise ValueError("The scene Gaussian fibre helpers require air (external_index=1)")
        return list(_vec({"position": position}, "position", "fibre end"))

    def gaussian_source(self, name: str, position, rays: int = 1000, *, guided_power: float = 1.0) -> dict:
        """Scene source at the facet centre, with the unpolarized Fresnel loss already applied."""
        from ..scene.values import _positive

        power = _positive({"guided_power": guided_power}, "guided_power", "fibre end")
        return dict(name=name, type="gaussian", position=self._scene_position(position), axis=list(self.launch_axis),
                    wavelength_nm=self.wavelength_nm, waist_diameter=self.waist_diameter_mm, polarization_basis="lp01",
                    rays=rays, power=power * self.transmission)

    def detector(self, name: str, position, *, diameter_mm: float | None = None) -> dict:
        """Reciprocal mode in air at the facet. Multiply coupled power by transmission once for guided power."""
        from ..scene.values import _positive

        window = 8 * self.waist_diameter_mm if diameter_mm is None else diameter_mm
        diameter = _positive({"diameter_mm": window}, "diameter_mm", "fibre end")
        return dict(name=name, type="detector", position=self._scene_position(position),
                    axis=list(self.acceptance_axis), diameter=diameter, mode_field_diameter=self.waist_diameter_mm)


def fiber_end(part_number: str, wavelength_nm: float, axis, *, polish: str, fiber_index: float,
              angle_deg: float = 0.0, clock_deg: float = 0.0, external_index: float = 1.0) -> FiberEnd:
    """Refract the guided axis at an exposed PC or APC facet. See docs/reference/fiber-end.md for conventions.

    Supply the optical index at wavelength_nm independently of the mode field fit. The clock
    turns the outward normal from local x toward local y about the outward mechanical axis.
    """
    from ..scene.values import _axis, _is_number, _turned, frame_from_axis

    for key, value in (("wavelength_nm", wavelength_nm), ("angle_deg", angle_deg), ("clock_deg", clock_deg),
                       ("fiber_index", fiber_index), ("external_index", external_index)):
        if not _is_number(value):
            raise ValueError(f"fibre end: {key} must be a finite number")
    if fiber_index < 1 or external_index < 1:
        raise ValueError("fibre end: fiber_index and external_index must each be at least one")
    if not ((polish == "PC" and angle_deg == 0) or (polish == "APC" and 0 < angle_deg < 90)):
        raise ValueError("fibre end: PC requires angle_deg=0, APC requires 0 < angle_deg < 90")
    u, _, z = _turned(frame_from_axis(_axis({"axis": axis}, "fibre end")), clock_deg % 360)
    guided = mode(part_number)
    diameter = guided.mfd_mm(wavelength_nm)
    alpha = math.radians(angle_deg)
    sin_beta = fiber_index / external_index * math.sin(alpha)
    if sin_beta >= 1:
        raise ValueError("fibre end: at or above the critical angle, no transmitted axial beam")
    beta = math.asin(sin_beta)
    delta = beta - alpha
    ci, ct = math.cos(alpha), math.cos(beta)

    def tilt(theta: float) -> tuple[float, float, float]:
        a, b = math.cos(theta), math.sin(theta)
        return a*z[0] + b*u[0], a*z[1] + b*u[1], a*z[2] + b*u[2]

    # Fresnel power transmission for a lossless bare interface, averaged over s and p.
    scale = 4 * fiber_index * external_index * ci * ct
    ts = scale / (fiber_index * ci + external_index * ct)**2
    tp = scale / (external_index * ci + fiber_index * ct)**2
    return FiberEnd(part_number=guided.part, wavelength_nm=wavelength_nm, polish=polish, angle_deg=angle_deg,
                    clock_deg=clock_deg % 360, fiber_index=fiber_index, external_index=external_index, axis=z,
                    normal=tilt(alpha), launch_axis=tilt(-delta), deflection_deg=math.degrees(delta),
                    mfd_mm=diameter, tangential_diameter_mm=diameter * ct / ci, transmission=(ts + tp) / 2)


def mounted_fiber_end(part_number: str, mount: str, wavelength_nm: float, plate_axis, *,
                      fiber_index: float, angle_deg: float = 0., clock_deg: float = 0.,
                      external_index: float = 1.) -> FiberEnd:
    """Use the adapter drawing's clocking. The plate axis points into the connector.

    The ferrule bore tilts toward local up going into the mount. The fibre's outward
    axis points the other way. Clock is the polish normal's azimuth around that axis.
    """
    from ..scene.values import _axis, frame_from_axis
    from . import catalog

    mech = catalog.load_part(mount, "fiber_mount")["mechanical"]
    _, up, inward = frame_from_axis(_axis({"axis": plate_axis}, "fibre adapter"))
    tilt = math.radians(mech["ferrule_angle_deg"])
    outward = [-math.cos(tilt)*a - math.sin(tilt)*b for a, b in zip(inward, up)]
    return fiber_end(part_number, wavelength_nm, outward, polish=mech["connector"].split("/")[1],
                     fiber_index=fiber_index, angle_deg=angle_deg, clock_deg=clock_deg, external_index=external_index)
