"""A graded-transmission filter (an apodizer, a soft aperture): a `filter`'s `transmission_profile`, a power
transmission T(r) that multiplies its `transmittance` (a number or a spectrum) at r from its axis in its own plane.

Forms (radius in mm, the 1/e^2 radius of the power transmission where it has one):
  gaussian {radius}                T = exp(-2 r^2 / radius^2)
  super_gaussian {radius, order}   T = exp(-2 (r / radius)^order)  (order 2 is the gaussian; larger is flatter)
  inverse_gaussian {radius, floor} T = min(1, floor exp(2 r^2 / radius^2)): `floor` on the axis, rising to 1 at
                                   r1 = radius sqrt(ln(1 / floor) / 2). A Gaussian beam of 1/e^2 radius `radius`
                                   centred on it comes out flat (at `floor` of its peak) out to r1, Gaussian beyond.
  table {r_mm, t}                  T linear in r between samples (2 to PROFILE_SAMPLES_MAX, r_mm from 0 or more and
                                   rising), its first value inside the first radius and its last beyond the last.

The kernels evaluate it per ray at its hit (engine.kernels._profile); a table's samples are packed where a phase
surface keeps its polynomial (engine.packing.profile_samples). `TransmissionProfile.at` is the same function in NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .values import SceneError, _is_number

PROFILE_SAMPLES_MAX = 64
PROFILE_FORMS = ("gaussian", "super_gaussian", "inverse_gaussian", "table")
_TRANSMISSION_PROFILE_FORM = ("a mapping of one form: {gaussian: {radius}}, {super_gaussian: {radius, order}}, "
                 "{inverse_gaussian: {radius, floor}} or {table: {r_mm: [...], t: [...]}} (radius in mm, the 1/e^2 "
                 "radius of the power transmission)")
_KEYS = {"gaussian": {"radius"}, "super_gaussian": {"radius", "order"}, "inverse_gaussian": {"radius", "floor"},
         "table": {"r_mm", "t"}}


@dataclass(frozen=True)
class TransmissionProfile:
    """A filter's power transmission across its face, T(r) (module docstring). `radius` is the 1/e^2 radius (0 for a
    table); `second` the super-Gaussian's order or the inverse Gaussian's floor (0 otherwise)."""
    form: str
    radius: float = 0.0
    second: float = 0.0
    r_mm: tuple[float, ...] = ()
    t: tuple[float, ...] = ()

    def at(self, r) -> np.ndarray:
        """T at radius r (mm, any shape), as engine.kernels._profile gives it."""
        r = np.abs(np.asarray(r, dtype=float))
        w = self.radius
        if self.form == "gaussian":
            return np.exp(-2.0 * r * r / (w * w))
        if self.form == "super_gaussian":
            return np.exp(-2.0 * (r * r / (w * w)) ** (0.5 * self.second))
        if self.form == "inverse_gaussian":
            return np.minimum(1.0, self.second * np.exp(np.minimum(2.0 * r * r / (w * w), 700.0)))
        return np.interp(r, self.r_mm, self.t)

    @property
    def scale_mm(self) -> float:
        """The shortest length over which T changes by its full range at its steepest: 1 / max |dT/dr| (0.82 x the
        radius of a gaussian). A beamlet that is not small against it sees T change across it
        (analysis.report.graded_filter_beamlets)."""
        if self.form == "table":
            slopes = [abs(t1 - t0) / (r1 - r0) for r0, r1, t0, t1 in
                      zip(self.r_mm, self.r_mm[1:], self.t, self.t[1:])]
            steepest = max(slopes + [0.0])
        else:
            reach = self.radius * (3.0 if self.form != "inverse_gaussian" else
                                   math.sqrt(math.log(1.0 / self.second) / 2.0) + 1e-9)
            r = np.linspace(0.0, reach, 4001)
            steepest = float(np.max(np.abs(np.diff(self.at(r)))) / (r[1] - r[0]))
        return math.inf if steepest == 0 else 1.0 / steepest

    def describe(self) -> str:
        if self.form == "gaussian":
            return f"gaussian, 1/e^2 radius {self.radius:g} mm"
        if self.form == "super_gaussian":
            return f"super-Gaussian of order {self.second:g}, 1/e^2 radius {self.radius:g} mm"
        if self.form == "inverse_gaussian":
            return f"inverse Gaussian, radius {self.radius:g} mm, floor {self.second:g}"
        return f"table of {len(self.r_mm)} samples to r = {self.r_mm[-1]:g} mm"


def _radius(body: dict, who: str) -> float:
    w = body.get("radius")
    if not (_is_number(w) and math.isfinite(w) and w > 0):
        raise SceneError(f"{who}: 'radius' is the profile's 1/e^2 radius in mm, a positive number; got {w!r}")
    return float(w)


def _samples(v, name: str, who: str) -> tuple[float, ...]:
    if not (isinstance(v, list) and 2 <= len(v) <= PROFILE_SAMPLES_MAX
            and all(_is_number(c) and math.isfinite(c) for c in v)):
        raise SceneError(f"{who}: '{name}' must be a list of 2 to {PROFILE_SAMPLES_MAX} finite numbers; got {v!r}")
    return tuple(float(c) for c in v)


def _transmission_profile(spec: dict, who: str) -> TransmissionProfile | None:
    """A filter's `transmission_profile` (module docstring), checked; None where it has none."""
    v = spec.get("transmission_profile")
    if v is None:
        return None
    who = f"{who}: 'transmission_profile'"
    if spec.get("reflects"):
        raise SceneError(f"{who} shades what an absorbing filter passes; drop it or 'reflects: true' (a graded filter "
                         "that reflects what it does not pass is not modelled)")
    if not (isinstance(v, dict) and len(v) == 1 and next(iter(v)) in _KEYS and isinstance(next(iter(v.values())), dict)):
        raise SceneError(f"{who} must be {_TRANSMISSION_PROFILE_FORM}; got {v!r}")
    form, body = next(iter(v.items()))
    who = f"{who}.{form}"
    if set(body) != _KEYS[form]:
        raise SceneError(f"{who} takes exactly {sorted(_KEYS[form])}; got {sorted(body)}")
    if form == "gaussian":
        return TransmissionProfile(form, _radius(body, who))
    if form == "super_gaussian":
        order = body["order"]
        if not (_is_number(order) and 0 < order <= 100):
            raise SceneError(f"{who}: 'order' is the power of r / radius in the exponent (2 is a gaussian, larger "
                             f"is flatter), a number above 0 and at most 100; got {order!r}")
        return TransmissionProfile(form, _radius(body, who), float(order))
    if form == "inverse_gaussian":
        floor = body["floor"]
        if not (_is_number(floor) and 0 < floor < 1):
            raise SceneError(f"{who}: 'floor' is the transmission on the axis, above 0 and below 1 (it rises to 1 at "
                             f"radius x sqrt(ln(1 / floor) / 2)); got {floor!r}")
        return TransmissionProfile(form, _radius(body, who), float(floor))
    r, t = _samples(body["r_mm"], "r_mm", who), _samples(body["t"], "t", who)
    if len(r) != len(t):
        raise SceneError(f"{who}: 'r_mm' and 't' must have one value each per sample; got {len(r)} and {len(t)}")
    if r[0] < 0 or any(b <= a for a, b in zip(r, r[1:])):
        raise SceneError(f"{who}: 'r_mm' are radii from the axis in mm, 0 or more and rising; got {list(r)}")
    if any(not 0 <= c <= 1 for c in t):
        raise SceneError(f"{who}: 't' are power transmissions from 0 to 1; got {list(t)}")
    return TransmissionProfile(form, r_mm=r, t=t)
