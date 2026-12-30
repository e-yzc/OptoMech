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

from .._native import native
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


@lru_cache(maxsize=8)
def _pupil(surfaces: tuple[_Face, ...], distance: float, wavelength: float, samples: int) -> PupilMap:
    rows = [(s.name, s.vertex, s.sign, s.aperture_radius, s.curvature, s.conic, s.asphere,
             s.n1, s.n2, s.coating, s.kind == "mirror") for s in surfaces]
    try:
        data, dz = native.radial_pupil(rows, distance, samples)
    except ValueError as exc:
        raise SceneError(str(exc)) from None
    if surfaces[0].kind == "mirror":
        refl = surfaces[0].reflectance
        data[3] = refl.at_angle(wavelength, np.degrees(data[7])) if isinstance(refl, Spectrum) else refl
        data[4] *= np.sqrt(data[3])
        if not np.all(np.isfinite(data[4])):
            raise SceneError("Non-finite pupil map")
    # Bytes-backed rows cannot be made writable by a cache consumer.
    r, sine, opl, transmission, amplitude, launch, exit_sine = np.frombuffer(data[:7].tobytes()).reshape(7, samples)
    return PupilMap(r, sine, opl, transmission, amplitude, dz, launch, exit_sine)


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
