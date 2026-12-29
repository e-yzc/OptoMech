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
