"""Meridional eikonal transport from a point or plane wave to a clear exit pupil.

Trace the meridian at the actual sag of each surface. Alongside each ray carry
its derivative with respect to first-face radius to map power between annuli.
This construction requires a single-valued pupil, without internal caustics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..engine.packing import index_table
from ..scene import SceneError, Spectrum, Surface, _is_number


@dataclass(frozen=True)
class PupilMap:
    radius_mm: np.ndarray
    sine: np.ndarray
    opl_mm: np.ndarray
    transmission: np.ndarray
    amplitude: np.ndarray
    distance_mm: float
    input_radius_mm: np.ndarray
    exit_sine: np.ndarray


@dataclass(frozen=True)
class _Face:
    """Cache the evaluated prescription, independent of mutable scene objects."""
    name: str
    kind: str
    vertex: float
    sign: float
    aperture_radius: float
    curvature: float
    conic: float
    asphere: tuple[float, ...]
    reflectance: float | Spectrum
    n1: float
    n2: float
    coating: float


def _profile(s: _Face, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed sag and its first two radial derivatives in propagation coordinates."""
    c = s.curvature
    r2 = r*r
    disc = 1 - (1 + s.conic)*c*c*r2
    if np.any(disc <= 0):
        raise SceneError(f"Vertical or undefined meridian at '{s.name}'")
    root = np.sqrt(disc)
    sag, slope, second = c*r2/(1 + root), c*r/root, c/(root**3)
    for i, a in enumerate(s.asphere):
        power = 4 + 2*i
        term = a * r**(power - 2)
        sag += term * r2
        slope += power * term * r
        second += power * (power - 1) * term
    return s.sign*sag, s.sign*slope, s.sign*second


def _trace(surfaces: tuple[_Face, ...],
           distance: float, wavelength_nm: float, launch: np.ndarray) -> PupilMap | float:
    """Return a map or the reduced launch radius imposed by a later aperture."""
    plane = math.isinf(distance)
    r = launch
    dr = np.ones_like(r)
    z, slope, second = _profile(surfaces[0], r)
    if plane:
        theta = dtheta = np.zeros_like(r)
        opl = z.copy()
    else:
        dz = distance + z
        if np.any(dz <= 0):
            raise SceneError("The point source must precede the whole entrance face")
        theta = np.arctan2(r, dz)
        opl = np.hypot(r, dz)
        dtheta = (dz - r*slope)/opl**2
        if np.any(dtheta <= 0):
            raise SceneError("Entrance pupil is not single-valued from the point source")
    sine = np.sin(theta)
    flux = launch if plane else sine*dtheta
    axial = 1. if plane else dtheta[0]
    transmission = np.ones_like(r)
    index = 1.
    for i, s in enumerate(surfaces):
        if i:
            # Intersect r = r_prev + tan(theta) (vertex + sag(r) - z_prev).
            m = np.tan(theta)
            dm = (1 + m*m)*dtheta
            base = dr*(1 - m*slope)
            gap = s.vertex - z
            rim = s.aperture_radius
            edge = gap + _profile(s, np.array([rim]))[0][0]
            projected = r + m*edge
            if np.any(projected > rim + 1e-13):
                if np.any(np.diff(projected) <= 0):
                    raise SceneError(f"Folded incident pupil at '{s.name}'")
                return float(np.interp(rim, projected, launch))
            h = np.clip(r + m*gap, 0, rim)
            for _ in range(12):
                sag, slope, second = _profile(s, h)
                scale = 1 - m*slope
                if np.any(scale <= 0):
                    raise SceneError(f"Grazing or ambiguous intersection at '{s.name}'")
                residual = h - r - m*(gap + sag)
                if np.max(np.abs(residual)) < 1e-12:
                    break
                h = np.clip(h - residual/scale, 0, rim)
            else:
                raise SceneError(f"Unresolved physical intersection at '{s.name}'")
            if np.any(gap + sag <= 0):
                raise SceneError(f"Surface '{s.name}' is behind the preceding interface")
            opl += index*(gap + sag)/np.cos(theta)
            r, z = h, s.vertex + sag
            dr = (base + dm*(gap + sag))/scale
            if np.any(dr <= 0) or np.any(np.diff(r) <= 0):
                raise SceneError(f"Caustic inside the lens at '{s.name}'")
        # The forward normal makes angle -beta with the axis.
        beta = np.arctan(slope)
        dbeta = second*dr/(1 + slope*slope)
        inc = theta + beta
        ci = np.cos(inc)
        if np.any(ci <= 0):
            raise SceneError(f"Back-facing meridian at '{s.name}'")
        if s.kind == "mirror":
            refl = s.reflectance
            transmission *= (refl.at_angle(wavelength_nm, np.degrees(inc))
                             if isinstance(refl, Spectrum) else refl)
            theta, dtheta = theta + 2*beta, dtheta + 2*dbeta
            z, slope = -z, -slope  # positive longitudinal distance along the return
        else:
            n1, n2, coating = s.n1, s.n2, s.coating
            if s.sign < 0:
                n1, n2 = n2, n1
            if not math.isclose(index, n1):
                raise SceneError(f"Unexpected medium at '{s.name}'")
            st = n1*np.sin(inc)/n2
            if np.any(np.abs(st) >= 1):
                raise SceneError(f"Total internal reflection at '{s.name}'")
            ct = np.sqrt(1 - st*st)
            if coating < 0:
                rs = (n1*ci - n2*ct)/(n1*ci + n2*ct)
                rp = (n1*ct - n2*ci)/(n1*ct + n2*ci)
                transmission *= 1 - .5*(rs*rs + rp*rp)
            else:
                transmission *= 1 - coating
            index = n2
            theta = np.arcsin(st) - beta
            dtheta = n1*ci/(n2*ct)*(dtheta + dbeta) - dbeta
        if np.any(np.abs(theta) >= math.pi/2):
            raise SceneError(f"Non-forward pupil after '{s.name}'")
    if not math.isclose(index, 1.):
        raise SceneError("The exit pupil must be in air")
    # Compare phases on a plane beyond the full illuminated surface.
    end = float(z.max())
    gap = end - z
    opl += gap/np.cos(theta)
    m = np.tan(theta)
    r = r + gap*m
    dr = (1 - m*slope)*dr + gap*(1 + m*m)*dtheta
    if np.any(dr <= 0) or np.any(np.diff(r) <= 0):
        raise SceneError("The exit pupil crosses a caustic")
    # dOmega = 2 pi sin(theta) dtheta. Use its analytic axial limit at r = 0.
    jacobian = np.empty_like(r)
    jacobian[0] = (axial/dr[0])**2
    jacobian[1:] = flux[1:]/(r[1:]*dr[1:])

    def freeze(a: np.ndarray) -> np.ndarray:
        # A bytes-backed array cannot be made writable by a cache consumer.
        if not np.all(np.isfinite(a)):
            raise SceneError("Non-finite pupil map")
        return np.frombuffer(a.tobytes(), dtype=a.dtype)

    return PupilMap(freeze(r), freeze(sine), freeze(opl), freeze(transmission),
                    freeze(np.sqrt(jacobian*transmission)), end - surfaces[-1].vertex,
                    freeze(launch), freeze(np.sin(theta)))


@lru_cache(maxsize=8)
def _pupil(surfaces: tuple[_Face, ...], distance: float, wavelength: float, samples: int) -> PupilMap:
    limit = surfaces[0].aperture_radius
    for _ in range(6*len(surfaces)):
        result = _trace(surfaces, distance, wavelength, np.linspace(0., limit, samples))
        if isinstance(result, PupilMap):
            return result
        limit = result
    raise SceneError("Cannot determine the clear pupil of the surface group")


def pupil_map(surfaces: list[Surface], axis: np.ndarray, distance_mm: float, wavelength_nm: float,
              *, samples: int = 2048) -> PupilMap:
    """Centred faces in traversal order. Launch from air at distance_mm before the first vertex.

    Amplitude converts sqrt(power/steradian) to sqrt(power)/mm. With distance_mm=inf,
    it maps a plane wave per unit area, with OPL referenced to the first vertex plane.
    For an isolated mirror apply the reflection phase separately from geometric OPL.
    """
    if not surfaces or type(samples) is not int or not 8 <= samples <= 65536:
        raise SceneError("A pupil map needs surfaces and 8 to 65536 radial samples")
    if not _is_number(wavelength_nm) or wavelength_nm <= 0 or (
            distance_mm != math.inf and (not _is_number(distance_mm) or distance_mm <= 0)):
        raise SceneError("Positive wavelength and source distance required for a pupil map")
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not math.isclose(float(np.linalg.norm(axis)), 1.):
        raise SceneError("A pupil map needs a unit axis")
    delta = np.array([s.origin for s in surfaces]) - surfaces[0].origin
    vertices = delta @ axis
    normals = np.array([s.frame[2] for s in surfaces])
    signs = np.sign(normals @ axis)
    if (np.any(np.diff(vertices) <= 0) or np.any(np.linalg.norm(delta - vertices[:, None]*axis, axis=1) > 1e-8)
            or not np.allclose(normals, signs[:, None]*axis, atol=1e-10, rtol=0)):
        raise SceneError("The pupil surfaces must be centred, axial and ordered")
    for s in surfaces:
        if (s.aperture is not None or s.cylinder or s.curvature_y is not None or s.sp_coated or
                not (s.kind == "refract" or len(surfaces) == 1 and s.kind == "mirror")):
            raise SceneError(f"'{s.name}' needs a round, rotationally symmetric lens or axial mirror")
    table = index_table(surfaces, np.array([wavelength_nm]))[:, 0]
    faces = tuple(_Face(s.name, s.kind, float(z), float(sign), s.aperture_radius, s.curvature, s.conic,
                        tuple(s.asphere), s.reflectance, float(row[0]), float(row[1]), float(row[2]))
                  for s, z, sign, row in zip(surfaces, vertices, signs, table))
    return _pupil(faces, distance_mm, wavelength_nm, samples)
