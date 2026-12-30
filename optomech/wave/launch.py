"""How a wave source is cut into beamlets: the launch samples (sunflower), the rays and their weights (Launch,
launch), the beamlet widths a source's rays allow and each beamlet's start in the launch plane, and the
launch neighbours of a ray found at a detector by its path key (_found). Also the constants every part shares:
path keys, overlap, truncation, the field power below which there is none (FieldError)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._native import native
from ..engine import spatial

# How many sample spacings wide a beamlet is at least: below about 1.5 the sum ripples.
OVERLAP = native.BEAMLET_OVERLAP
# Rays fill a Gaussian beam out to this many 1/e^2 radii; the power beyond is exp(-2 * TRUNCATION**2).
TRUNCATION = native.WAVE_TRUNCATION
# Offsets of the four neighbouring rays at launch: position (mm) and direction cosine.
DIFFERENTIAL = (1e-6, 1e-7)
# A path key is updated with each surface a ray meets (k + 1 for surface k), so the neighbours of a ray are found at a
# detector by (ray id, path): rays split by a beamsplitter keep their id but not their path. The child of a split
# takes PATH_MULTIPLIER - 1 in place of a surface, a ghost PATH_MULTIPLIER - 2: no surface index reaches those.
PATH_MODULUS = 2_147_483_647
PATH_MULTIPLIER = 1_000_003
RAY_STRIDE = 2 * PATH_MODULUS  # one key range per polarization copy in field_keys
# The second copy of an unpolarized ray in a polarized scene (trace._polarize_launch) starts its key at COPY_SEED, the
# first at 0. A seed of 1 was the key of a ray that met surface 0 first, so copy 1 of a ray that went straight and
# copy 0 of the same ray by surface 0 had one key (a Lloyd's mirror: a beamlet made of the wrong copy's neighbours);
# no key after a first step (k + 1, a few hundred at most) is this one.
COPY_SEED = 1_234_567_891

_GOLDEN = math.pi * (3 - math.sqrt(5))
# How many launch neighbours of a ray its beamlet's expansion is checked against (see attach).
NEIGHBOURS = 6
# Beamlet widths tried per detector, spread evenly in log between the narrowest the rays allow and the widest.
WIDTHS = native.BEAMLET_WIDTHS
# The tilt error (rad, power-weighted, _tilt_error) up to which attach takes the narrowest beamlets.
TILT_TARGET = native.BEAMLET_TILT_TARGET
# Below this the summed intensity on the grid is taken as no field at all.
MIN_FIELD_POWER = 1e-300


class FieldError(ValueError):
    """The beamlets give no usable field in the plane: it sums to zero (or not a finite number) on the grid fitted
    to the rays, so no moment, size or overlap can be taken from it."""


def sunflower(n: int) -> np.ndarray:
    """n points spread evenly over the unit disk; point 0 is the centre."""
    u, v = np.empty(n), np.empty(n)
    native.sunflower(u, v)
    return np.stack([u, v], -1)


def sunflower_area(n: int) -> np.ndarray:
    """The share of the disk each sunflower point stands for, relative to the rest: the centre and the outermost
    point stand for half a ring each (the trapezoid rule in r^2), so a sum over the points is an even integral."""
    return native.sunflower_area(n)


@dataclass
class Launch:
    """How a wave source's rays start, in its local frame (z along its axis), and what its beamlets are cut from."""
    kind: str  # position | angle
    sample: np.ndarray  # (n, 2): launch-plane position (position) or direction cosines (angle)
    spacing: float  # between neighbouring samples: mm (position) or direction cosine (angle)
    pos: np.ndarray  # (n, 3)
    dir: np.ndarray  # (n, 3) unit
    weight: np.ndarray  # (n,) share of the source power
    area: np.ndarray  # (n,) relative area of the launch plane (or of directions) each ray stands for
    opl0: np.ndarray  # (n,) optical path at launch, mm: the phase of the source field there
    wavelength_mm: float
    w: float = 0.0  # position: 1/e^2 radius in the launch plane; 0 for a flat top of radius `flat`
    curvature: float = 0.0  # position: 1 / wavefront radius in the launch plane, positive when diverging
    flat: float = 0.0
    w0: float = 0.0  # angle: waist 1/e^2 radius
    z_waist: float = 0.0  # angle: the waist's distance along the axis from the launch plane
    _neighbours: np.ndarray | None = None

    @property
    def neighbours(self) -> np.ndarray:
        """(n, NEIGHBOURS): for each sample, its nearest other samples, by index."""
        if self._neighbours is None:
            self._neighbours = spatial.nearest(self.sample, NEIGHBOURS, compact=True)
        return self._neighbours


def gaussian_beam(src) -> tuple[float, float, float, float, float]:
    """Wavelength, waist radius, Rayleigh range, and the 1/e^2 radius and wavefront curvature at the source plane."""
    return native.gaussian_beam(src.wavelength_nm, src.waist_diameter, src.waist_position)


def launch(src, first_optic_mm: float) -> Launch:
    """The rays of a wave source. first_optic_mm is how far its axis runs before meeting a surface that is not a
    monitor (trace._trace_batch). A Gaussian whose first optic is within 3 Rayleigh ranges of its waist starts its
    rays across the beam in the source plane, along the wavefront there: they do not spread by diffraction, so ray
    powers through later apertures miss the beam's growth (the beamlets, and so the field, do not; known-limits)."""
    gaussian = src.type == "gaussian"
    diameter = src.waist_diameter if gaussian else src.diameter
    return Launch(*native.wave_launch(src.rays, src.wavelength_nm, diameter,
                                      src.waist_position if gaussian else 0.0, first_optic_mm,
                                      gaussian, src.preview_pupil))


def _beamlet_spec(L: Launch) -> tuple:
    return (float(L.kind == "angle"), L.spacing, L.wavelength_mm, L.w, L.curvature, L.flat, L.w0)


def beamlet_widths(L: Launch, path_mm: float) -> tuple[float, list[float]]:
    """The beamlet widths a source's rays allow at a detector about path_mm away along them: the one that stays
    smallest over that path, and WIDTHS candidates from the narrowest to the widest the rays allow, that one among
    them. A width is the beamlet's 1/e^2 radius in the launch plane for 'position', its waist radius for 'angle'.

    The first is a guess from free space; attach picks among the candidates the one whose expansion errors,
    measured on the rays, are smallest."""
    guess, lo, hi = native.beamlet_widths(_beamlet_spec(L), L.z_waist, path_mm)
    grid = np.geomspace(lo, hi, WIDTHS).tolist() if hi > lo else [lo]
    return guess, sorted({guess, *grid})


def footprint(L: Launch, width: float) -> float:
    """How far a beamlet of this width reaches over the launch samples (in their units: mm for 'position',
    direction cosine for 'angle'): its 1/e^2 radius, in position or in angle."""
    return width if L.kind == "position" else L.wavelength_mm / (math.pi * width)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def beamlet_start(L: Launch, path_mm: float, rows: np.ndarray, width: float | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude (with its launch-plane factor) and complex curvature Q in the launch plane of the beamlets of
    the given rays, of the given width (beamlet_widths), or else sized to stay smallest over about path_mm."""
    if width is None:
        width = beamlet_widths(L, path_mm)[0]
    amp, q = native.beamlet_start(_beamlet_spec(L), L.z_waist, L.sample[rows], L.area[rows], width)
    return amp, q.reshape(-1, 2, 2)


def field_keys(hits: dict, ray: np.ndarray) -> np.ndarray:
    """Match a ray or chief beam to its neighbours on the same optical branch and polarization copy.
    With monitors the optical path omits both the monitor crossings and the copy seed. Keep the
    copy explicitly so two incoherent copies of a ray never supply one another's neighbours."""
    path = hits.get("optical_path", hits["path"])
    return (ray * 2 + hits.get("pol_copy", 0)) * PATH_MODULUS + path


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _found(L: Launch, local: np.ndarray, keys: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """For each ray of a source at a detector (local: its launch index; keys: field_keys), which of
    its NEIGHBOURS launch neighbours reach the detector by the same path (m, NEIGHBOURS), and the row of each there."""
    # Keep the global key index so neighbours can cross every batch boundary.
    # Form the six requested keys and their search positions a tile at a time.
    m, K = len(local), L.neighbours.shape[1]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    found = np.empty((m, K), dtype=np.bool_)
    rows = np.empty((m, K), dtype=np.int32 if m <= 2**31 - 1 else order.dtype)
    for start in range(0, m, 4096):
        sl = slice(start, start + 4096)
        nb = L.neighbours[local[sl]].astype(np.int64, copy=False)
        path = keys[sl] - (local[sl] + first) * RAY_STRIDE
        want = (nb + first) * RAY_STRIDE + path[:, None]
        at = np.minimum(np.searchsorted(sorted_keys, want), keys.size - 1)
        found[sl] = sorted_keys[at] == want
        rows[sl] = order[at]
    return found, rows
