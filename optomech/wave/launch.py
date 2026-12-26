"""How a wave source is cut into beamlets: the launch samples (sunflower), the rays and their weights (Launch,
launch), the beamlet widths a source's rays allow and each beamlet's start in the launch plane, and the
launch neighbours of a ray found at a detector by its path key (_found). Also the constants every part shares:
path keys, overlap, truncation, the field power below which there is none (FieldError)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..engine import spatial
from .matrices import _C, _F, _eye, _free_space, _transfer

# How many sample spacings wide a beamlet is at least: below about 1.5 the sum ripples.
OVERLAP = 2.0
# Rays fill a Gaussian beam out to this many 1/e^2 radii; the power beyond is e^-8 of the total.
TRUNCATION = 2.5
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
WIDTHS = 7
# The tilt error (rad, power-weighted, _tilt_error) up to which attach takes the narrowest beamlets.
TILT_TARGET = 0.02
# Below this the summed intensity on the grid is taken as no field at all.
MIN_FIELD_POWER = 1e-300


class FieldError(ValueError):
    """The beamlets give no usable field in the plane: it sums to zero (or not a finite number) on the grid fitted
    to the rays, so no moment, size or overlap can be taken from it."""


def sunflower(n: int) -> np.ndarray:
    """n points spread evenly over the unit disk; point 0 is the centre."""
    i = np.arange(n, dtype=float)
    r = np.sqrt(i / max(n - 1, 1))
    return np.stack([r * np.cos(i * _GOLDEN), r * np.sin(i * _GOLDEN)], -1)


def sunflower_area(n: int) -> np.ndarray:
    """The share of the disk each sunflower point stands for, relative to the rest: the centre and the outermost
    point stand for half a ring each (the trapezoid rule in r^2), so a sum over the points is an even integral."""
    a = np.ones(n)
    a[0] = a[-1] = 0.5
    return a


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
            self._neighbours = spatial.nearest(self.sample, NEIGHBOURS)
        return self._neighbours


def gaussian_beam(src) -> tuple[float, float, float, float, float]:
    """Wavelength, waist radius, Rayleigh range, and the 1/e^2 radius and wavefront curvature at the source plane."""
    lam = src.wavelength_nm * 1e-6
    w0 = src.waist_diameter / 2
    z_r = math.pi * w0 * w0 / lam
    z = -src.waist_position  # the source plane, from the waist
    return lam, w0, z_r, w0 * math.sqrt(1 + (z / z_r) ** 2), z / (z * z + z_r * z_r)


def launch(src, first_optic_mm: float) -> Launch:
    """The rays of a wave source. first_optic_mm is how far its axis runs before meeting a surface that is not a
    monitor (trace._trace_batch). A Gaussian whose first optic is within 3 Rayleigh ranges of its waist starts its
    rays across the beam in the source plane, along the wavefront there: they do not spread by diffraction, so ray
    powers through later apertures miss the beam's growth (the beamlets, and so the field, do not; known-limits)."""
    n = src.rays
    s, area = sunflower(n), sunflower_area(n)
    if src.preview_pupil is not None:
        # The eight compass points sit on the 1/e² contour for a Gaussian.
        s = src.preview_pupil / TRUNCATION if src.type == "gaussian" else src.preview_pupil
        area = np.ones(n)

    def unit(p):
        return np.concatenate([p, np.sqrt(1 - (p * p).sum(-1, keepdims=True))], -1)

    if src.type == "gaussian":
        lam, w0, z_r, w_s, curvature = gaussian_beam(src)
        if not abs(first_optic_mm - src.waist_position) <= 3 * z_r:
            # The first optic is in the far field of the waist: beamlets one per direction through the waist.
            theta = lam / (math.pi * w0)
            p = s * TRUNCATION * theta
            d = unit(p)
            z_w = src.waist_position
            pos = np.concatenate([-z_w * p / d[:, 2:], np.zeros((n, 1))], -1)
            weight = area * np.exp(-2 * (p * p).sum(-1) / theta**2)
            return Launch("angle", p, TRUNCATION * theta * math.sqrt(math.pi / n), pos, d, weight / weight.sum(),
                          area, -z_w / d[:, 2], lam, w0=w0, z_waist=z_w)
        u = s * TRUNCATION * w_s
        r2 = (u * u).sum(-1)
        weight = area * np.exp(-2 * r2 / w_s**2)
        return Launch("position", u, TRUNCATION * w_s * math.sqrt(math.pi / n),
                      np.concatenate([u, np.zeros((n, 1))], -1), unit(u * curvature), weight / weight.sum(),
                      area, 0.5 * curvature * r2, lam, w=w_s, curvature=curvature)
    r = src.diameter / 2  # a collimated flat top
    u = s * r
    return Launch("position", u, r * math.sqrt(math.pi / n), np.concatenate([u, np.zeros((n, 1))], -1),
                  unit(np.zeros_like(u)), area / area.sum(), area, np.zeros(n), src.wavelength_nm * 1e-6, flat=r)


def beamlet_widths(L: Launch, path_mm: float) -> tuple[float, list[float]]:
    """The beamlet widths a source's rays allow at a detector about path_mm away along them: the one that stays
    smallest over that path, and WIDTHS candidates from the narrowest to the widest the rays allow, that one among
    them. A width is the beamlet's 1/e^2 radius in the launch plane for 'position', its waist radius for 'angle'.

    The first is a guess from free space; attach picks among the candidates the one whose expansion errors,
    measured on the rays, are smallest."""
    if L.kind == "position":
        # A beamlet of waist w_b stays smallest over a length L when its Rayleigh range is L.
        lo = OVERLAP * L.spacing
        hi = max(0.5 * L.w if L.w else 0.15 * L.flat, lo)
        guess = min(max(math.sqrt(L.wavelength_mm * path_mm / math.pi), lo), hi)
    else:
        # Beamlets through the waist: wider at the waist is narrower in angle, up to what the directions resolve.
        hi = L.wavelength_mm / (math.pi * OVERLAP * L.spacing)
        lo = min(1.5 * L.w0, hi)
        guess = min(max(math.sqrt(L.wavelength_mm * abs(path_mm - L.z_waist) / math.pi), lo), hi)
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
    k = 2 * math.pi / L.wavelength_mm
    n = len(rows)
    sample = np.asarray(L.sample[rows], dtype=_F)
    area = np.asarray(L.area[rows], dtype=_F)
    r2 = (sample * sample).sum(-1)
    if width is None:
        width = beamlet_widths(L, path_mm)[0]
    if L.kind == "position":
        wb = width
        if L.w and not wb < L.w:
            raise ValueError(f"beamlets of waist {wb:.3g} mm do not fit a beam of radius {L.w:.3g} mm: too few rays "
                             f"({n} of this source reach here; a wave source needs at least 200)")
        # Beamlets of waist w_b side by side blur the envelope by w_b; a narrower envelope makes it exact.
        amp = area * (np.exp(-r2 / (L.w**2 - wb**2)) if L.w else 1)
        Q = (L.curvature + 2j / (k * wb * wb)) * _eye(n)
        return amp.astype(_C), Q
    # Beamlets through the waist, one per direction: wide at the waist (W), so narrow in angle. Their product
    # with the envelope's Fourier transform is the waist field, which sets that envelope's angular width.
    w0 = L.w0
    W = width
    if not W > w0:
        raise ValueError(f"beamlets of waist {W:.3g} mm are narrower than the beam's {w0:.3g} mm waist: too few rays "
                         f"(a wave source needs at least 200)")
    theta1 = (2 / k) * math.sqrt(1 / w0**2 - 1 / W**2)
    amp = (area * np.exp(-r2 / theta1**2)).astype(_C)
    Qw = (2j / (k * W * W)) * _eye(n)
    # From the waist plane back to the launch plane, along each beamlet's own direction.
    eye = _eye(n)
    Q, factor = _transfer(Qw, eye, _free_space(sample, -L.z_waist), 0 * eye, eye)
    return amp * factor, Q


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
    nb = L.neighbours[local]
    m, K = nb.shape
    path = keys - (local + first) * RAY_STRIDE
    want = (nb + first) * RAY_STRIDE + path[:, None]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    at = np.minimum(np.searchsorted(sorted_keys, want.ravel()), keys.size - 1)
    return (sorted_keys[at] == want.ravel()).reshape(m, K), order[at].reshape(m, K)
