"""ISO moments of a Gaussian beam cut by a knife edge and focused by an ideal lens, in one dimension.

A knife edge cuts the incident Gaussian by a step along one detector axis, so the stop-plane field is the product of
an x and a y factor; the Collins (ABCD) kernel and the rectangular three-width window factor the same way, which makes
the intensity in the window I_x(x) I_y(y) and each axis' marginal an exact 1-D sum. `knife_moments` runs the 2-D
reference's own recipe (the same midpoint grid of `n` points over `span` waists, the same 240-node window, the same
damped iteration and 1e-5 criteria, the three planes and the caustic fit of `masked.masked_moments`) per axis, with
the uncut axis summed numerically on the same grid; the 2-D code ends the iteration of a plane when both its axes have
settled, and this does too. The window nodes and the grid are both uniform, so the sum over the grid at each node is
a chirp (Bluestein) convolution, m j = (m^2 + j^2 - (m - j)^2) / 2, done by FFT instead of building a 240 x 1024
phase matrix: the result equals the 2-D one to rounding in the sums and to the 1e-5 stopping rule in the windows.
NumPy only.
"""

from __future__ import annotations

import numpy as np

from .launch import FieldError
from .masked import Pupil


def knife_moments(pupil: Pupil, n: int = 1024, span: float = 8, samples: int = 240) -> dict:
    """The same dict as `masked.masked_moments(pupil)` for a pupil whose `knife_axis` is 0 or 1."""
    if pupil.knife_axis not in (0, 1):
        raise FieldError("knife_moments needs a knife edge (Pupil.knife_axis 0 or 1)")
    w, lam, f, gap = pupil.waist, pupil.wavelength, pupil.focal_length, pupil.gap
    k = 2 * np.pi / lam
    zr = np.pi * w**2 / lam
    du = span * w / n
    j = np.arange(n)
    u = (j + 0.5 - n / 2) * du
    incident = np.exp(-(u**2) / (w**2 * (1 + 1j * pupil.waist_to_stop / zr)))
    cut = incident * (u <= pupil.opening)
    axis_field = np.stack([cut, incident] if pupil.knife_axis == 0 else [incident, cut])  # (axis, n): x, y
    focus_sigma = lam * f / (2 * np.pi * w)
    far = 40 * f**2 / zr
    offsets = np.array([0.0, -far, far])
    z = f + offsets
    a = 1 - z / f
    b = z + gap * a
    kappa = k / b  # (plane,)
    amp = axis_field[None] * np.exp(0.5j * (k * a / b)[:, None, None] * (u**2)[None, None])  # (plane, axis, n)
    sigma = np.broadcast_to(np.hypot(focus_sigma, offsets * w / (2 * f))[:, None], (3, 2)).copy()
    centre = np.zeros((3, 2))
    dn = 12 / samples
    nodes = (np.arange(samples) + 0.5) * dn - 6
    size = 1 << int(np.ceil(np.log2(n + samples)))
    d2 = np.arange(-(n - 1), samples).astype(float) ** 2  # squared offsets m - j of the convolution kernel
    j2 = j.astype(float) ** 2
    active = np.ones(3, bool)
    for _ in range(80):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        kap = kappa[idx, None]
        s, c = sigma[idx], centre[idx]
        x = c[..., None] + s[..., None] * nodes  # (plane, axis, node)
        p = c + s * nodes[0]
        q = s * dn
        # |sum_j a_j exp(-i kappa x_m u_j)| = |sum_j a_j e^(-i kappa p du j) w^(j^2) w^(-(m-j)^2)|, w = e^(-i kappa q du / 2)
        theta = (kap * q * du / 2)[..., None]
        g = amp[idx] * np.exp(-1j * ((kap * p * du)[..., None] * j + theta * j2))
        h = np.exp(1j * theta * d2)
        field = np.fft.ifft(np.fft.fft(g, size) * np.fft.fft(h, size))[..., n - 1 : n - 1 + samples]
        intensity = field.real**2 + field.imag**2
        marginal = intensity / intensity.sum(-1, keepdims=True)
        new_centre = (x * marginal).sum(-1)
        new_sigma = np.sqrt(((x - new_centre[..., None]) ** 2 * marginal).sum(-1))
        settled = (np.abs(new_sigma / s - 1).max(1) < 1e-5) & ((np.abs(new_centre - c) / s).max(1) < 1e-5)
        # Damping stabilizes the window when its boundary crosses a diffraction fringe.
        centre[idx] = (c + new_centre) / 2
        sigma[idx] = (s + new_sigma) / 2
        active[idx[settled]] = False
    if active.any():
        raise FieldError("Three-width measurement window did not converge")
    here, minus, plus = sigma**2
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
