"""Scalar refraction and curved reflection at the vertex planes of a centred prescription."""

from __future__ import annotations

import math

import numpy as np

from ..engine.packing import index_table
from ..scene import SceneError, Surface
from .angular import AngularGrid


def _sag(s: Surface, x: np.ndarray, y: np.ndarray, lit: np.ndarray) -> np.ndarray:
    """Vector form of surface_sag_xy. The grid can extend beyond the physical face."""
    r2 = x*x
    if not s.cylinder and s.curvature_y is None:
        r2 += y*y
    r2[~lit] = 0.
    c = s.curvature
    disc = 1 - (1 + s.conic)*c*c*r2
    if np.any(disc < 0):
        raise SceneError(f"Illuminated pixels outside the conic domain of '{s.name}'")
    z = c*r2 / (1 + np.sqrt(disc))
    if s.asphere:
        polynomial = np.zeros_like(r2)
        for coefficient in reversed(s.asphere):
            polynomial *= r2
            polynomial += coefficient
        z += polynomial * r2**2
    if s.curvature_y:
        # The meridional profile is swept around an axis parallel to x.
        den = 1 - s.curvature_y*z
        if np.any(den <= 0):
            raise SceneError(f"Invalid toroidal profile at '{s.name}'")
        cy = s.curvature_y / den
        y2 = np.where(lit, y*y, 0.)
        disc = 1 - cy*cy*y2
        if np.any(disc < 0):
            raise SceneError(f"Illuminated pixels outside the toroid of '{s.name}'")
        z += cy*y2 / (1 + np.sqrt(disc))
    return z


def _check_screen(field: np.ndarray, phase: np.ndarray, bright: np.ndarray,
                  sag: np.ndarray, n1: float, n2: float, k: float, pitch: float) -> tuple[bool, bool]:
    """Check bright neighbours before wrapping the added phase modulo 2 pi."""
    steep = aliased = False
    for i in (0, 1):
        select = (bright[1:] & bright[:-1]) if i == 0 else (bright[:, 1:] & bright[:, :-1])
        if not np.any(select):
            continue
        a, b = (field[1:], field[:-1]) if i == 0 else (field[:, 1:], field[:, :-1])
        incoming = np.angle(a[select] * b[select].conj())
        change = np.diff(phase, axis=i)[select]
        outgoing = incoming + change
        if np.any(np.abs(change) >= math.pi) or np.any(np.abs(outgoing) >= math.pi):
            aliased = True
        # Vertex planes neglect the difference between k and kz over the sag.
        # Estimate its scale to second order, per transverse direction.
        angle_in = incoming / (pitch * k * n1)
        angle_out = outgoing / (pitch * k * n2)
        height = (sag[1:] if i == 0 else sag[:, 1:])[select]
        scale = .5*k*np.abs(height)*(n1*angle_in**2 + n2*angle_out**2)
        if np.any(scale > .1) or np.any(np.abs(angle_in - angle_out) > .2):
            steep = True
    return aliased, steep


def surface_transfer(field: np.ndarray, grid: AngularGrid, surface: Surface, x: np.ndarray,
                     y: np.ndarray, cosine: float, index: float) -> float:
    """Apply the illuminated face in place and return the outgoing medium index.

    The caller masks the clear aperture and applies the mirror's own complex
    reflectivity. The grid wavelength is the vacuum wavelength throughout.
    """
    s = surface
    if not math.isclose(abs(cosine), 1.):
        raise SceneError(f"Physical propagation requires normal incidence at '{s.name}'")
    direction = math.copysign(1., cosine)
    if s.kind == "refract":
        # Share dispersion and the inclusive AR coating band with the ray engine.
        n1, n2, coating = index_table([s], np.array([grid.wavelength_nm]))[0, 0, :3]
        if cosine < 0:
            n1, n2 = n2, n1
        if not math.isclose(n1, index):
            raise SceneError(f"Medium mismatch at '{s.name}'. Check the order of the refracting surfaces")
        reflectance = coating if coating >= 0 else ((n1 - n2) / (n1 + n2))**2
        field *= math.sqrt(1 - reflectance)
        contrast = n1 - n2
    elif s.kind == "mirror":
        n2 = index
        contrast = 2 * index
    else:
        raise SceneError(f"Unsupported optical interface '{s.name}'")
    if contrast and (s.curvature or s.curvature_y or s.asphere):
        # Positive sag extends the incident medium and shortens the next one
        # in forward transmission. On reflection the extra path is traversed twice.
        k = math.tau / (grid.wavelength_nm * 1e-6)
        threshold = .01 * np.abs(field).max()
        aliased = steep = False
        # Leave the next strip's first row intact to check cross-strip phase
        # differences without allocating full-grid slope and phase arrays.
        for start in range(0, len(field), 64):
            rows = slice(start, start + 65)
            block = field[rows]
            sag = _sag(s, x[rows], y[rows], block != 0)
            phase = k * direction * contrast * sag
            undersampled, oblique = _check_screen(block, phase, np.abs(block) > threshold, sag,
                                                  index, n2, k, grid.pitch_mm)
            aliased |= undersampled
            steep |= oblique
            block[:64] *= np.exp(1j * phase[:64])
        if aliased:
            grid.unresolved = True
            grid.diagnostics.append(f"Phase changes by at least pi per pixel at '{s.name}'. Increase samples.")
        if steep:
            grid.diagnostics.append(f"Large sag or deflection at '{s.name}'. The vertex-plane phase screen "
                                    "and normal-incidence coefficients may be inaccurate even on a finer grid.")
    return float(n2)
