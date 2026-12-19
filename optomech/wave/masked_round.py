"""Round-pupil case of `masked.masked_moments` by a one-dimensional Hankel transform.

A Gaussian cut by a round stop and carried through an ideal lens has a rotationally symmetric field in every plane.
The Collins sum of `masked_moments` over the stop then reduces, in a plane with ray-transfer entries a and b, to

    E(rho) = int_0^opening A(r) exp(i k a r^2 / 2 b) J0(k r rho / b) r dr,

with A the incident field (a Gaussian whose complex radius carries the distance from the waist to the stop).
Nothing else of the 2-D sum is kept: the same three planes (the focus and one far plane on each side), the same
three-width window (a square of +-6 sigma, 240 midpoint nodes per axis) and the same caustic fit. The window's sigma is
the fixed point of "second moment over the window of width sigma"; `masked_moments` finds it by averaging old and new
sigma until they agree to 1e-5, and here the first two steps are followed by secant steps on the same map, to 1e-6.

How it is made fast:

* The transform is a matrix product. `E` is band-limited (its support in k r is the opening), so it is tabulated on
  a uniform grid of s = k rho / b, 12 points per period of the fastest oscillation, and read between points by
  6-point Lagrange interpolation (error below 1e-4 of the peak). J0(s r) is the same matrix in every plane: it is
  built once, and each plane only supplies its own vector of A(r) exp(i k a r^2 / 2 b) with Gauss-Legendre weights.
* A symmetric field has the same second moment along both axes, and the window's centre stays at 0. The moment over
  the square is a sum over its 240 x 240 nodes of x^2 I(sqrt(x^2 + y^2)): the nodes sit at fixed multiples of sigma,
  so only the 7260 distinct radii (one octant) are looked up, with their multiplicities, and every iteration is a
  gather from the table. The square is not replaced by a disc: its corners reach 6 sqrt 2 sigma and are summed.
* J0 is A&S 9.4.1 (x < 3) and 9.4.3 (x >= 3), error below 5e-8; the package has no scipy.

The 2-D reference is itself only as exact as its 1024 x 1024 grid: its pupil edge is a staircase of 0.0078 w steps.
The far-plane sigma of a pupil cut at 0.7 beam radii is 0.13161 mm on that grid, 0.13135 on 1536, 0.13130 on 2048;
this module, which integrates the continuous pupil, gives 0.13126. The quantities that are small differences of the
three planes suffer most: the 2-D waist_shift is off by 10 to 37% at 0.7 to 1.9 radii, its m2 by 3e-3 at 0.7. From 1.9
radii up (a staircase edge in the Gaussian's tail) the two agree to 3e-5 on every key but the shift.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .launch import FieldError
from .masked import Pupil

_J0_SMALL = np.array([1.0, -2.2499997, 1.2656208, -0.3163866, 0.0444479, -0.0039444, 0.0002100])[::-1].copy()
_J0_AMP = np.array([0.79788456, -0.00000077, -0.00552740, -0.00009512, 0.00137237, -0.00072805, 0.00014476])[::-1].copy()
_J0_PHASE = np.array([0.0, -0.04166397, -0.00003954, 0.00262573, -0.00054125, -0.00029333, 0.00013558])[::-1].copy()

_HALF = 120  # window nodes per half axis (240 in all, as masked_moments)
_NODES = (np.arange(2 * _HALF) + 0.5) / (2 * _HALF) * 12 - 6
_I, _J = np.triu_indices(_HALF)
_Q = np.hypot(_NODES[_HALF:][_I], _NODES[_HALF:][_J])  # the distinct node radii, in sigma
_COUNT = np.where(_I == _J, 1.0, 2.0) * 4  # nodes sharing each radius (by symmetry)
_COUNT_X2 = _COUNT * (_NODES[_HALF:][_I] ** 2 + _NODES[_HALF:][_J] ** 2) / 2  # their sum of x^2 / sigma^2

_BLOCK = 8192  # J0 elements evaluated at a time
_SETTLED = 1e-6  # relative change of sigma that ends the window iteration (masked_moments: 1e-5)
_PER_PERIOD = 12  # table points per period of E in s
_ORDER = 6  # Lagrange points
_LAG_NODES = np.arange(-2, 4)
# _LAG_COEF[p, c]: coefficient of t^p in the Lagrange weight of node c - 2 (t in [0, 1) from point i)
_LAG_COEF = np.array(
    [
        np.poly(_LAG_NODES[_LAG_NODES != node])[::-1] / np.prod(node - _LAG_NODES[_LAG_NODES != node])
        for node in _LAG_NODES
    ]
).T.copy()


def bessel_j0(x) -> np.ndarray:
    """J0 of an array by Abramowitz and Stegun 9.4.1 and 9.4.3 (absolute error below 5e-8)."""
    x = np.abs(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    flat, res = x.reshape(-1), out.reshape(-1)
    for start in range(0, flat.size, _BLOCK):  # blocks that stay in cache: the temporaries dominate the cost
        xb = flat[start : start + _BLOCK]
        small = xb < 3.0
        xs = xb[small]
        t = xs * xs
        t *= 1 / 9
        acc = np.full_like(t, _J0_SMALL[0])
        for c in _J0_SMALL[1:]:
            acc *= t
            acc += c
        xl = xb[~small]
        t = np.divide(3.0, xl)
        amp = np.full_like(t, _J0_AMP[0])
        ph = np.full_like(t, _J0_PHASE[0])
        for c, d in zip(_J0_AMP[1:], _J0_PHASE[1:]):
            amp *= t
            amp += c
            ph *= t
            ph += d
        ph += xl
        ph -= 0.78539816
        np.cos(ph, out=ph)
        amp *= ph
        amp /= np.sqrt(xl)
        rb = res[start : start + _BLOCK]
        rb[small] = acc
        rb[~small] = amp
    return out


@cache
def _legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(n)


class _TooShort(Exception):
    """The tabulated range of s does not reach the window."""


def _measure(pupil: Pupil, s_max: float, planes: list[tuple[float, float, float]]) -> list[float]:
    """The squared window sigma in each plane (a, k / b, first sigma), tabulating the field up to s = s_max."""
    w, lam = pupil.waist, pupil.wavelength
    zr = math.pi * w**2 / lam
    o = pupil.opening
    ab = max(abs(kap * a) for a, kap, _ in planes) * o
    n = int((ab + s_max) * o / 2 * 0.65) + 24  # Gauss-Legendre nodes for the fastest phase
    xg, wg = _legendre(-(-n // 32) * 32)  # sizes in steps of 32, so the nodes are found once
    r = (xg + 1) * (o / 2)
    wr = wg * (o / 2) * r
    h = 2 * math.pi / o / _PER_PERIOD
    m = int(s_max / h) + 8
    table = bessel_j0(np.outer(np.arange(m) * h, r))
    incident = np.exp(-r * r / (w**2 * (1 + 1j * pupil.waist_to_stop / zr)))
    g = np.stack([incident * np.exp(0.5j * a * kap * r * r) * wr for a, kap, _ in planes], axis=1)
    fields = table @ np.hstack([g.real, g.imag])  # one real product for all the planes' transforms
    out = []
    for p, (_, kap, sigma) in enumerate(planes):
        e = fields[:, p] + 1j * fields[:, len(planes) + p]
        e = np.concatenate([e[2:0:-1], e])  # E(-s) = E(s): two points below s = 0 for the interpolation
        windows = sliding_window_view(e, _ORDER)  # windows[i]: the six points around the cell [i, i + 1)
        previous = None
        for _ in range(80):
            pos = sigma * abs(kap) * _Q / h
            i = pos.astype(np.intp)
            if i.max() + 4 >= m:
                raise _TooShort
            t = pos - i
            powers = np.empty((t.size, _ORDER))
            powers[:, 0] = 1.0
            powers[:, 1:] = t[:, None]
            np.cumprod(powers, axis=1, out=powers)
            field = np.einsum("nc,nc->n", powers @ _LAG_COEF, np.take(windows, i, axis=0))
            intensity = field.real**2 + field.imag**2
            new = sigma * math.sqrt((_COUNT_X2 @ intensity) / (_COUNT @ intensity))
            if abs(new / sigma - 1) < _SETTLED:
                sigma = (sigma + new) / 2
                break
            # The window's sigma is the fixed point of sigma -> new. masked_moments averages the two each step (damped,
            # linear convergence); once two steps are known, the secant line through them lands much nearer.
            guess = (sigma + new) / 2
            if previous is not None and sigma != previous[0]:
                slope = (new - previous[1]) / (sigma - previous[0])
                if abs(slope) < 0.8 and 0.5 * sigma < (new - slope * sigma) / (1 - slope) < 2 * sigma:
                    guess = (new - slope * sigma) / (1 - slope)
            previous = sigma, new
            sigma = guess
        else:
            raise FieldError("Three-width measurement window did not converge")
        out.append(sigma**2)
    return out


def round_moments(pupil: Pupil) -> dict:
    """The ISO 11146 moments of `masked_moments(pupil)` for a round stop (`pupil.knife_axis is None`)."""
    if pupil.knife_axis is not None:
        raise FieldError("round_moments takes a round pupil; a knife edge has no rotational symmetry")
    w, lam, f, gap = pupil.waist, pupil.wavelength, pupil.focal_length, pupil.gap
    k = 2 * math.pi / lam
    zr = math.pi * w**2 / lam
    focus_sigma = lam * f / (2 * math.pi * w)
    far = 40 * f**2 / zr
    if not pupil.opening > 0:
        raise FieldError("The pupil has no opening")
    planes = []
    for offset in (0, -far, far):
        z = f + offset
        a = 1 - z / f
        b = z + gap * a
        if b == 0:
            raise FieldError("A measurement plane coincides with the stop's image plane")
        planes.append((a, k / b, math.hypot(focus_sigma, offset * w / (2 * f))))
    s_max = max(abs(kap) * sigma for _, kap, sigma in planes) * 6 * math.sqrt(2) * 1.05
    for _ in range(12):
        try:
            here, minus, plus = _measure(pupil, s_max, planes)
            break
        except _TooShort:
            s_max *= 1.5  # the window grew past the tabulated range: tabulate further
    else:
        raise FieldError("Three-width measurement window did not converge")
    angular = ((plus + minus) / 2 - here) / far**2
    covariance = (plus - minus) / (4 * far)
    if not angular > 0 or not here * angular > covariance**2:
        raise FieldError("Masked field has no resolved second-moment caustic")
    waist = math.sqrt(here - covariance**2 / angular)
    pair = np.ones(2)
    return {
        "beam_diameter_mm": 4 * math.sqrt(here) * pair,
        "waist_diameter_mm": 4 * waist * pair,
        "waist_shift_mm": -covariance / angular * pair,
        "rayleigh_range_mm": waist / math.sqrt(angular) * pair,
        "m2": 2 * k * waist * math.sqrt(angular) * pair,
        "axes_deg": 0.0,
    }
