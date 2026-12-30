"""The beam's second moments: of the whole field (moments), by ISO 11146-1 over three widths (iso_window), along
its principal axes (ISO 11146-2), through its caustic, and the beam's diameter, waist, Rayleigh range and M^2
(beam)."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field as member

import numpy as np

from .._native import native
from .beamlets import Beamlets, _beamlet_radius
from .field import _field_power, _grid, _tiles, field, field_at, irradiance
from .launch import MIN_FIELD_POWER, FieldError
from .matrices import _F


@dataclass
class Moments:
    """Second moments of a beam in a plane (ISO 11146), from the whole field: per axis x and y of the plane, and as
    2 x 2 matrices with the mixed terms (w <d d^T>, m <d theta^T>, u <theta theta^T>, d from the centre)."""
    centre: np.ndarray  # (2,) mm
    x2: np.ndarray  # (2,) <x^2>, mm^2
    xt: np.ndarray  # (2,) <x theta>, mm rad
    t2: np.ndarray  # (2,) <theta^2>, rad^2
    tilt: np.ndarray  # (2,) mean direction
    power: np.ndarray  # integral of |E|^2
    window: tuple  # (cx, cy, hx, hy) of the last grid
    w: np.ndarray | None = None  # (2, 2) <d_i d_j>, mm^2
    m: np.ndarray | None = None  # (2, 2) <d_i theta_j>, mm rad
    u: np.ndarray | None = None  # (2, 2) <theta_i theta_j>, rad^2


@dataclass
class _MomentCache:
    """One fitted window, the standard grid summaries and one caustic. Never keep field arrays."""
    window: tuple[float, float, float, float]
    turned: tuple[np.ndarray, np.ndarray] | None
    summaries: dict[int, Moments] = member(default_factory=dict)
    caustic: Caustic | None = None


def _fit_window(b: Beamlets) -> _MomentCache:
    """Fit the field before choosing a final resolution or requesting gradients. Start from the rays' spread,
    widened by the diffraction their spread of directions allows. Then fit to ±5 standard deviations of intensity."""
    b._check_cache()
    if b._moments is not None:
        return b._moments
    if not float(b.weight.sum()) > MIN_FIELD_POWER:
        raise FieldError("the beamlets at this detector carry no power: the light arrives, but there is no field "
                         "to measure")
    w = b.weight / b.weight.sum()
    centre = (w[:, None] * b.q).sum(0)
    geo = np.sqrt((w[:, None] * (b.q - centre) ** 2).sum(0))
    spread = np.maximum(np.sqrt((w[:, None] * (b.p - (w[:, None] * b.p).sum(0)) ** 2).sum(0)), 1e-12)
    reach = float((np.linalg.norm(b.q - centre, axis=-1) + 2 * _beamlet_radius(b)).max())
    sigma = np.sqrt(geo**2 + np.minimum(1 / (2 * b.k * spread), reach / 2) ** 2)
    cx, cy, hx, hy = float(centre[0]), float(centre[1]), 6 * float(sigma[0]), 6 * float(sigma[1])
    for n in (40, 56, 72):
        pts, _ = _grid(cx, cy, hx, hy, n)
        I = field_at(b, pts)
        P = _field_power(I)
        c = (I[:, None] * pts).sum(0) / P
        s = np.maximum(np.sqrt((I[:, None] * (pts - c) ** 2).sum(0) / P), 1e-9)
        cx, cy, hx, hy = float(c[0]), float(c[1]), 5 * float(s[0]), 5 * float(s[1])
    W = np.einsum("p,pi,pj->ij", I, pts - c, pts - c) / P
    turned = None
    if abs(float(W[0, 1])) > ALIGNED * math.sqrt(abs(float(W[0, 0] * W[1, 1]))):
        # a beam turned from x and y (an astigmatic one, a line focus at an angle): the grid along its own axes,
        # which a grid along x and y does not resolve; fitted until its widths settle, from either side
        for _ in range(40):
            pts, _ = _turned_grid(c, W, 5.0, 56)
            I = field_at(b, pts)
            P = _field_power(I)
            c = (I[:, None] * pts).sum(0) / P
            old, W = W, np.einsum("p,pi,pj->ij", I, pts - c, pts - c) / P
            if np.allclose(np.linalg.eigvalsh(W), np.linalg.eigvalsh(old), rtol=2e-3, atol=0):
                break
        turned = (c, W)
    b._moments = _MomentCache((cx, cy, hx, hy), turned)
    return b._moments


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def moments(b: Beamlets, final: int = 128, grad: bool = True) -> Moments:
    """The beam's second moments in the detector plane, from its field on a grid fitted to it; without grad only
    the power and the moments of position. Raises FieldError where the field sums to nothing. These are moments of
    the whole field (its angular ones from the field's gradient): for a beam cut by a hard edge on its way they grow
    with the rays (the angular second moment of a hard cut is not finite); beam() measures by ISO 11146 instead."""
    fit = _fit_window(b)
    saved = fit.summaries.get(final) if isinstance(final, (int, np.integer)) else None
    if saved is not None and (not grad or saved.m is not None):
        result = deepcopy(saved)
        if not grad:
            result.xt = result.t2 = result.tilt = np.full(2, math.nan, dtype=_F)
            result.m = result.u = None
        return result
    result = _measure_grid(b, fit, final, grad)
    if final in (32, 64, 128):
        fit.summaries[final] = deepcopy(result)
    return result


def _measure_grid(b: Beamlets, fit: _MomentCache, final: int, grad: bool) -> Moments:
    if final < 0:
        raise ValueError("The grid size cannot be negative")
    # Centre at the fitted window while accumulating large grids in one pass. Once the
    # centroid is known, translate the moments from that nearby origin to the centroid.
    origin = np.array(fit.window[:2]) if fit.turned is None else fit.turned[0]
    power = area = 0.0
    first, x2, flow_sum, xt, dE2 = np.zeros((5, 2), dtype=_F)
    W, M, U = np.zeros((3, 2, 2), dtype=_F)
    for tile in _tiles(final):
        if fit.turned is not None:
            pts, area = _turned_grid(*fit.turned, 5.0, final, tile)
        else:
            pts, area = _grid(*fit.window, final, tile)
        E, dE = field(b, pts, grad=grad)
        I = irradiance(E)
        power += I.sum()
        single = len(pts) == final * final
        if single:  # Preserve the single-grid reduction about its measured centre.
            origin = (I[:, None] * pts).sum(0) / power
        d = pts - origin
        if not single:
            first += (I[:, None] * d).sum(0)
        W += np.einsum("p,pi,pj->ij", I, d, d)
        x2 += (I[:, None] * d * d).sum(0)
        if grad:
            if E.ndim == 1:
                flow = (E.conj()[:, None] * dE).imag  # k |E|^2 times the local direction
                dE2 += (np.abs(dE) ** 2).sum(0)
                U += np.einsum("pi,pj->ij", dE.conj(), dE).real
            else:  # the components summed: each is a field of its own, and the moments add
                flow = (E.conj()[:, :, None] * dE).imag.sum(1)
                dE2 += (np.abs(dE) ** 2).sum((0, 1))
                U += np.einsum("pki,pkj->ij", dE.conj(), dE).real
            # Slopes refer to increasing detector z even for a return crossing.
            flow *= b.axis_sign
            flow_sum += flow.sum(0)
            xt += (d * flow).sum(0)
            M += np.einsum("pi,pj->ij", d, flow)
        del E, dE
    P = _field_power(np.asarray(power))
    offset = first / P
    c = origin + offset
    W = W / P - np.outer(offset, offset)
    x2 = x2 / P - offset**2
    if not grad:
        nan = np.full(2, math.nan, dtype=_F)
        return Moments(c, x2, nan, nan, nan, P * area, fit.window, W)
    tilt = flow_sum / (b.k * P)
    t2 = dE2 / (b.k * b.k * P) - tilt**2
    xt = xt / (b.k * P) - offset * tilt
    M = M / (b.k * P) - np.outer(offset, tilt)
    U = U / (b.k * b.k * P) - np.outer(tilt, tilt)
    return Moments(c, x2, xt, t2, tilt, P * area, fit.window, W, M, U)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _stokes_field(b: Beamlets, n: int) -> tuple[np.ndarray, float]:
    """Sample the detector-aligned grid once for both the power check and polarization.

    A rotated beam still needs the separate validity check along its principal axes.
    """
    fit = _fit_window(b)
    if fit.turned is not None:
        moments(b, final=n, grad=False)
    pts, _ = _grid(*fit.window, n)
    E = field(b, pts)[0]
    intensity = irradiance(E)
    power = _field_power(intensity) if fit.turned is None else intensity.sum()
    return E, float(power)


# ISO 11146-1: the second moments are taken over a rectangle about the centroid, along the beam's principal axes,
# of ISO_WINDOW times the beam width (4 sigma) on each side, the width and the rectangle found together by iteration.
# So a beam with wide wings (a hard cut's diffraction, whose angular second moment is not finite) has a finite width
# that does not depend on how sharply the beamlets resolve the cut.
ISO_WINDOW = native.ISO_WINDOW
# The divergence (ISO 11146-1, far field): the widths ISO_FAR Rayleigh ranges either side of the waist.
ISO_FAR = native.ISO_FAR
# Mixed moments smaller than this, as a correlation (<xy> / sqrt(<x^2> <y^2>), and so for the other two), leave the
# beam on the detector's x and y: turning to its principal axes would change its widths by this squared.
ALIGNED = native.ISO_ALIGNED
# A beam whose moments differ by less than this (relative) along any two axes is round: it stays on x and y.
ROUND = native.ISO_ROUND


def _turned_grid(c: np.ndarray, W: np.ndarray, sigmas: float, n: int,
                 tile=(slice(None), slice(None))) -> tuple[np.ndarray, float]:
    """An n x n grid about c along the principal axes of W, sigmas standard deviations (sqrt of W's eigenvalues) on
    each side, and the area of a cell."""
    lam, vec = np.linalg.eigh(W)
    lam = np.maximum(lam, max(float(lam.max()) * 1e-12, 1e-30))
    half = sigmas * np.sqrt(lam)
    s = np.linspace(-1, 1, n, dtype=_F)
    u = (half[0] * s[tile[1]])[:, None] * vec[:, 0]
    v = (half[1] * s[tile[0]])[:, None] * vec[:, 1]
    pts = c + u + v[:, None, :]
    return pts.reshape(-1, 2), float((2 * half[0] / (n - 1)) * (2 * half[1] / (n - 1)))


def _iso_window(b: Beamlets, c: np.ndarray, W: np.ndarray, n: int, far: float | None = None):
    """Centroid, <d d^T> and power of the field over the ISO rectangle of a beam of centroid c and moments W: along
    W's principal axes, ISO_WINDOW times the width 4 sqrt(eigenvalue) on each side, sampled n x n. With far (mm, the
    plane's distance from the beam's waist), also <n n^T> of the directions n = d / sqrt(d^2 + far^2) from the
    centroid there: the far field's moments in direction cosines, as the field's gradient gives them, rather than
    in the tangents that positions there give (1% apart for a beam of NA 0.1)."""
    pts, area = _turned_grid(c, W, 0.5 * ISO_WINDOW * 4, n)
    I = field_at(b, pts)
    P = _field_power(I)
    c = (I[:, None] * pts).sum(0) / P
    d = pts - c
    out = (c, np.einsum("p,pi,pj->ij", I, d, d) / P, float(P * area))
    if far is None:
        return out
    n_ = d / np.sqrt((d * d).sum(-1) + far * far)[:, None]
    return (*out, np.einsum("p,pi,pj->ij", I, n_, n_) / P)


def iso_window(b: Beamlets, c: np.ndarray, W: np.ndarray, fit: int = 40, final: int = 80, tol: float = 1e-3,
               iterations: int = 30, far: float | None = None):
    """The beam's centroid, second moments <d d^T> (2 x 2) and power in its plane by ISO 11146-1: over the
    rectangle of ISO_WINDOW times its width about its centroid, along its principal axes, iterated from the
    estimate (c, W) until the widths change by less than tol; then sampled finer once. With far, also the moments
    of the directions there (_iso_window). Raises FieldError where the field sums to nothing."""
    for _ in range(iterations):
        c2, W2, _ = _iso_window(b, c, W, fit)
        old, new = np.sqrt(np.maximum(np.linalg.eigvalsh(W), 0)), np.sqrt(np.maximum(np.linalg.eigvalsh(W2), 0))
        settled = bool(np.all(np.abs(new - old) <= tol * np.maximum(new, 1e-300))) and \
            float(np.linalg.norm(c2 - c)) <= tol * float(new.min())
        c, W = c2, W2
        if settled:
            break
    return _iso_window(b, c, W, final, far)


def _symmetric(m: np.ndarray) -> tuple[float, float, float]:
    return float(m[0, 0]), float(m[0, 1]), float(m[1, 1])


def _mixing(W: np.ndarray, X: np.ndarray, U: np.ndarray, phi: float | np.ndarray) -> np.ndarray:
    """Maximum normalized cross term of the three second-moment tensors after rotation."""
    tensors = (_symmetric(W), _symmetric(X), _symmetric(U))
    angles = np.asarray(phi)
    return np.asarray([native.iso_mixing(*tensors, float(a)) for a in angles.flat]).reshape(angles.shape)


def principal_angle(W: np.ndarray, X: np.ndarray, U: np.ndarray) -> float:
    """The angle (radians, in (-pi/4, pi/4]) from the detector's x axis to the beam's first principal axis (ISO
    11146-2, simple astigmatism): the turn that leaves the least mixed term in W <d d^T>, X (the symmetric part of
    <d theta^T>) and U <theta theta^T>, each against its diagonal (_mixing). 0 where on the detector's x and y none
    is above ALIGNED: the beam is on the detector's axes."""
    return float(native.iso_angle(_symmetric(W), _symmetric(X), _symmetric(U)))


def _turn(m: np.ndarray, phi: float) -> np.ndarray:
    """The diagonal of m on the axes turned phi from x: (R^T m R)_ii."""
    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c, -s], [s, c]], dtype=_F)
    return np.diag(R.T @ m @ R).copy()


@dataclass
class Caustic:
    """A beam's ISO 11146 moments along its principal axes (turned `angle` radians from the detector's x): per axis,
    its <d^2> in the detector plane (`here`), and about the plane `z_c` along the detector axis (mm, positive beyond
    the detector) its <d^2> there (`a`), <d theta> (`x`) and <theta^2> (`u`)."""
    angle: float
    here: np.ndarray
    z_c: np.ndarray
    a: np.ndarray
    x: np.ndarray
    u: np.ndarray
    power: float  # of the field over the ISO window in the detector plane


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def caustic(b: Beamlets) -> Caustic:
    """The beam's second moments by ISO 11146-1 (iso_window), along its principal axes: in the detector plane, at
    the waist of each axis and ISO_FAR of its Rayleigh ranges either side (its far field), the field there being the
    beamlets carried through air. Where the field's own second moments are finite (a Gaussian, an aberrated beam),
    these are they; where it has wide wings (a hard cut's diffraction), they are its moments over three widths,
    which are finite. Raises FieldError where the field sums to nothing. The axes and the planes come from the moments
    of the whole field (moments), which need not be close for a cut beam."""
    fit = _fit_window(b)
    if fit.caustic is not None:
        return deepcopy(fit.caustic)
    mo = moments(b, final=64)
    assert mo.w is not None and mo.m is not None and mo.u is not None  # moments with grad
    W, X, U = mo.w, 0.5 * (mo.m + mo.m.T), mo.u
    angle = principal_angle(W, X, U)
    w, x, u = (_turn(m, angle) for m in (W, X, U))
    shift, far = (np.asarray(column, dtype=_F) for column in native.iso_planes(w.tolist(), x.tolist(), u.tolist()))
    seen: dict[tuple, tuple] = {}

    def at(z: float, dist: float | None = None) -> tuple:
        """In the plane z (mm along the detector axis): <d^2> along each axis, the power, and with dist (from the
        waist) the directions' <n^2> along each axis."""
        key = (float(z), dist)
        if key not in seen:
            got = iso_window(b.propagate(z) if z else b, mo.centre + mo.tilt * z, W + 2 * X * z + U * z * z, far=dist)
            seen[key] = (_turn(got[1], angle), got[2], _turn(got[3], angle) if dist is not None else None)
        return seen[key]

    here, power = at(0.0)[:2]
    a, xs, us = np.empty(2), np.empty(2), np.empty(2)
    for i in range(2):
        a[i] = at(shift[i])[0][i]
        plus, minus = at(shift[i] + far[i], float(far[i])), at(shift[i] - far[i], float(far[i]))
        xs[i] = (plus[0][i] - minus[0][i]) / (4 * far[i])
        # the directions' moments either side, less what the waist's own width adds to them at that distance
        us[i] = 0.5 * (plus[2][i] + minus[2][i]) - a[i] / (far[i] * far[i])
    result = Caustic(angle, here, shift, a, xs, us, power)
    fit.caustic = deepcopy(result)
    return result


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def beam(b: Beamlets) -> dict:
    """The beam as ISO 11146 describes it, along its principal axes (11146-2, simple astigmatism: `axes_deg`, the
    angle from the detector's x to the first, 0 where the beam is on the detector's x and y, as most are): its
    diameter here (4 sigma, the 1/e^2 diameter of a Gaussian beam), where its waist is along the detector axis and how
    wide, the Rayleigh range and M^2.

    A beam that was cut on its way (b.share) is measured as ISO 11146-1 prescribes, over three beam widths (caustic):
    the diffraction of a hard cut has wings whose second moments are not finite, and those of the blurred cut the
    beamlets make grow with the rays. Any other beam has finite moments, taken over its whole field in the detector
    plane (moments; for a Gaussian beam the same as over three widths, to e^-18)."""
    z_c: np.ndarray
    power: np.ndarray | float
    if b.share is not None:
        ca = caustic(b)
        angle, here, a, x, u, z_c, power = ca.angle, ca.here, ca.a, ca.x, ca.u, ca.z_c, ca.power
    else:
        mo = moments(b)
        assert mo.w is not None and mo.m is not None and mo.u is not None  # moments with grad
        angle = principal_angle(mo.w, 0.5 * (mo.m + mo.m.T), mo.u)
        if angle == 0.0:
            a, x, u = mo.x2, mo.xt, mo.t2
        else:
            a, x, u = _turn(mo.w, angle), _turn(0.5 * (mo.m + mo.m.T), angle), _turn(mo.u, angle)
        here, z_c, power = a, np.zeros(2), mo.power
    columns = native.iso_beam(here.tolist(), z_c.tolist(), a.tolist(), x.tolist(), u.tolist(), float(b.k))
    return {
        "beam_diameter_mm": np.asarray(columns[0]),
        "waist_diameter_mm": np.asarray(columns[1]),
        "waist_shift_mm": np.asarray(columns[2]),
        "rayleigh_range_mm": np.asarray(columns[3]),
        "m2": np.asarray(columns[4]),
        "axes_deg": math.degrees(angle),
        "power_in_window": power,
    }
