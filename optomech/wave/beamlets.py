"""The beamlets of one source at a detector (Beamlets) and what selects among them: groups by source, subsets,
paths and pieces, the copies and components of a polarized field; each beamlet's radius and tilt error, and
the expansion error of a group."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from dataclasses import field as _member
from typing import TYPE_CHECKING

import numpy as np

from .launch import MIN_FIELD_POWER, FieldError
from .matrices import _eye, _free_space, _transfer

if TYPE_CHECKING:
    from .moments import _MomentCache


@dataclass
class Beamlets:
    """The beamlets of one source at a detector, in its plane: centre q, direction cosines p, path, Q, amplitude."""
    q: np.ndarray
    p: np.ndarray
    opl: np.ndarray
    Q: np.ndarray
    c: np.ndarray
    k: float
    weight: np.ndarray  # each ray's power at the detector
    flat: bool = False  # a flat-top source rather than a Gaussian beam
    spread: np.ndarray | None = None  # each beamlet's spread error, rad (attach)
    missing: float = 0.0  # power of this source's rays at the detector that have no beamlet
    share: np.ndarray | None = None  # each beamlet's share of the field were the beam not cut on its way (attach)
    _power: np.ndarray | None = _member(default=None, repr=False, compare=False)  # field_power, once it is known
    path: np.ndarray | None = None  # each beamlet's path key (groups): what tells the paths to one detector apart
    ray: np.ndarray | None = None  # each beamlet's ray (groups): which paths are copies of the same light (_copies)
    piece: np.ndarray | None = None  # each beamlet's piece of the beam (attach: its paths joined by seams; _copies)
    # In a polarized scene (hits["jones"]): each beamlet's unit Jones vector (n, 2) complex in the detector's x and y,
    # and its copy (n,) int8 (0, or 0 and 1 for the two incoherent copies of an unpolarized source). The beamlet's
    # field is then c pol; the copies never interfere. None: a scalar field (an unpolarized scene).
    pol: np.ndarray | None = None
    copy: np.ndarray | None = None
    # Where the beam was cut (share): each beamlet's share of the launch field of its own piece alone (attach,
    # kept_shares, times the share of its launch power that arrives, as share), so share - kept is what the cut's blur
    # takes from the field (edge_power).
    kept: np.ndarray | None = None
    # The source's finite temporal coherence (its linewidth): (coherence length c / FWHM in mm, whether the line is
    # Lorentzian rather than Gaussian), which weighs the interference of its paths (power.port_products). None:
    # fully coherent.
    coherence: tuple[float, bool] | None = None
    # Sign of propagation along the detector normal. A field is measured in one crossing direction.
    axis_sign: int = 1

    # Coherent integrated path products (power.port_products), shared by the measures of one trace.
    _products: tuple[list[int], np.ndarray] | None = _member(default=None, init=False, repr=False, compare=False)

    _cache_key: bytes | None = _member(default=None, init=False, repr=False, compare=False)
    _moments: _MomentCache | None = _member(default=None, init=False, repr=False, compare=False)

    def _check_cache(self) -> None:
        """Validate overlap and moment caches even after in-place changes to arrays or views. The digest
        costs one linear read and avoids retaining a second copy of the beamlets."""
        key = hashlib.blake2b(digest_size=16)
        key.update(np.float64(self.k).tobytes())
        key.update(np.float64(self.axis_sign).tobytes())
        for a in (self.q, self.p, self.opl, self.Q, self.c, self.weight, self.path, self.ray, self.piece,
                  self.pol, self.copy, self.share, self.kept):
            if a is None:
                key.update(b"-")
            else:
                key.update(repr((a.shape, a.dtype.str)).encode())
                key.update(np.ascontiguousarray(a).view(np.uint8))
        digest = key.digest()
        if self._cache_key != digest:
            self._cache_key = digest
            self._power = None
            self._products = None
            self._moments = None

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def propagate(self, dz: float) -> Beamlets:
        """The same beamlets on a plane dz further along the detector axis, through air."""
        # _free_space uses distance along the beam's forward normal. A positive detector-axis
        # offset takes a backward beam toward its source, including in its optical path and phase.
        dz = dz * self.axis_sign
        pz = np.sqrt(1 - (self.p * self.p).sum(-1))
        eye = _eye(self.q.shape[0])
        Q, factor = _transfer(self.Q, eye, _free_space(self.p, dz), 0 * eye, eye)
        return Beamlets(self.q + dz * self.p / pz[:, None], self.p, self.opl + dz / pz, Q, self.c * factor, self.k,
                        self.weight, self.flat, self.spread, self.missing, self.share, path=self.path, ray=self.ray,
                        piece=self.piece, pol=self.pol, copy=self.copy, kept=self.kept, coherence=self.coherence,
                        axis_sign=self.axis_sign)

    @property
    def power(self) -> float:
        """The power of the rays that carry these beamlets."""
        return float(self.weight.sum())


def groups(hits: dict) -> list[Beamlets]:
    """The beamlets at a detector, one group per source: light of different sources does not interfere. A wave source
    none of whose light here keeps a beamlet (beam_source -2 for all its hits) has no group: what counts its light
    (port power, coupling) takes it from beam_owner (coupling.source_light)."""
    if "beam_source" not in hits:
        return []
    out = []
    for index in np.unique(hits["beam_source"]).tolist():
        if index < 0:
            continue
        m = hits["beam_source"] == index
        wl = hits["wavelength_nm"][m]
        opl = hits["opl"][m]
        direction = hits["dir"][m]
        weight = hits["power"][m]
        # Use a contributing ray. A zero-reflectance return can still be present in the packet.
        axis_sign = -1 if direction[np.argmax(weight), 2] < 0 else 1
        missing = 0.0
        if "beam_owner" in hits:
            missing = float(hits["power"][(hits["beam_owner"] == index) & (hits["beam_source"] == -2)].sum())
        cut = "beam_edge" in hits and bool(hits["beam_edge"][hits["beam_owner"] == index].any())
        share = hits["beam_share"][m] if cut else None
        pol = hits["beam_pol"][m] if "beam_pol" in hits else None
        if pol is not None and not pol.any():  # scalar source sharing a detector with a polarized one
            pol = None
        out.append(Beamlets(np.stack([hits["x"][m], hits["y"][m]], -1), np.ascontiguousarray(direction[:, :2]),
                            opl - opl.min(), hits["beam_Q"][m], hits["beam_c"][m], 2 * math.pi / (float(wl[0]) * 1e-6),
                            weight, bool(hits["beam_flat"][m][0]),
                            hits["beam_spread"][m] if "beam_spread" in hits else None, missing,
                            share, path=hits["path"][m] if "path" in hits else None,
                            ray=hits["ray"][m] if "ray" in hits else None,
                            piece=hits["beam_piece"][m] if "beam_piece" in hits else None,
                            pol=pol, copy=hits["pol_copy"][m] if pol is not None else None,
                            kept=hits["beam_kept"][m] if cut and "beam_kept" in hits else None,
                            coherence=_coherence(hits, m), axis_sign=axis_sign))
    return out


def _coherence(hits: dict, m: np.ndarray) -> tuple[float, bool] | None:
    """Beamlets.coherence of the source of the hits m (attach's beam_coherence_mm and beam_lorentzian, present only
    where some source has a linewidth): None where it is fully coherent."""
    if "beam_coherence_mm" not in hits:
        return None
    length = float(hits["beam_coherence_mm"][m][0])
    return (length, bool(hits["beam_lorentzian"][m][0])) if math.isfinite(length) else None


def _copy_rows(b: Beamlets) -> list[np.ndarray]:
    """The rows of each copy of a polarized field (Beamlets.copy): parts that do not interfere with each other."""
    copy = np.zeros(b.c.shape[0], dtype=np.int8) if b.copy is None else b.copy
    return [np.nonzero(copy == cc)[0] for cc in np.unique(copy).tolist()]


def components(b: Beamlets) -> list[tuple[np.ndarray, np.ndarray]]:
    """The field of b as the parts that do not interfere with each other and their components: (rows, amplitudes)
    for each copy (Beamlets.copy) and each of the detector's x and y, the amplitudes c pol of those rows. A scalar
    field (b.pol None) is one part, all rows with amplitudes c."""
    if b.pol is None:
        return [(np.arange(b.c.shape[0]), b.c)]
    out = []
    for rows in _copy_rows(b):
        for comp in (0, 1):
            out.append((rows, b.c[rows] * b.pol[rows, comp]))
    return out


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _beamlet_radius(b: Beamlets) -> np.ndarray:
    """Each beamlet's largest 1/e^2 intensity radius in the plane."""
    lam_min = np.maximum(np.linalg.eigvalsh(b.Q.imag)[:, 0], 1e-30)
    return np.sqrt(2 / (b.k * lam_min))


def subset(b: Beamlets, m: np.ndarray, c: np.ndarray | None = None) -> Beamlets:
    """The beamlets of b in mask m, on the same plane and with the same phase reference (their amplitudes c where
    given): the light of some of its paths. Light without a beamlet (b.missing) is left out."""
    pick = (lambda x: None if x is None else x[m])
    return Beamlets(b.q[m], b.p[m], b.opl[m], b.Q[m], b.c[m] if c is None else c, b.k, b.weight[m], b.flat,
                    pick(b.spread), 0.0, pick(b.share), path=pick(b.path), ray=pick(b.ray), piece=pick(b.piece),
                    pol=pick(b.pol), copy=pick(b.copy), kept=pick(b.kept), coherence=b.coherence, axis_sign=b.axis_sign)


# The dense matrix of path products takes up to 16 MiB per source. Check before building even the path masks.
MAX_PATHS = 1024
MAX_MASK_BYTES = 64 * 1024**2


class PathBudgetError(FieldError):
    """A path reduction would exceed the field workspace budget."""


def check_path_count(n: int, m: int) -> None:
    """Check the dense path products and boolean masks before allocating either."""
    if m > MAX_PATHS:
        raise PathBudgetError(f"{m} paths exceed the field limit of {MAX_PATHS} per source at one detector. "
                              "Reduce the number of splitter paths or diffraction orders.")
    if n * m > MAX_MASK_BYTES:
        raise PathBudgetError(f"{m} path masks for {n} beamlets exceed the {MAX_MASK_BYTES // 1024**2} MiB "
                              "workspace limit. Reduce the number of rays or paths.")


def check_path_budget(b: Beamlets) -> None:
    """Raise PathBudgetError if the field cannot be reduced within the path workspace budget."""
    check_path_count(len(b.q), path_count(b))


def launch_support(ray: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Partition launch rays by the set of paths they take. An intact arm and one with a phase step
    share two supports, one per side of the step. Group sorted path lists without a ray-by-path table.
    Repeated hits of a ray on the same path (polarization copies) count only once."""
    labels = np.zeros(len(ray), dtype=np.int64)
    if not len(ray) or (piece == piece[0]).all():
        return labels
    order = np.lexsort((piece, ray))
    r, p = ray[order], piece[order]
    unique = (r[1:] != r[:-1]) | (p[1:] != p[:-1])
    rows = np.flatnonzero(np.r_[True, unique])
    starts = np.flatnonzero(np.r_[True, np.diff(r[rows]) != 0])
    paths = p[rows]
    groups: dict[bytes, int] = {}
    ends = np.r_[starts[1:], len(rows)]
    ids = [groups.setdefault(paths[i:j].tobytes(), len(groups)) for i, j in zip(starts, ends)]
    labels[order] = np.repeat(ids, np.diff(np.r_[rows[starts], len(ray)]))
    return labels


def path_count(b: Beamlets) -> int:
    """Number of seam-joined paths, without allocating a mask per path."""
    return 1 if b.path is None else len(np.unique(b.path if b.piece is None else b.piece))


def paths(b: Beamlets) -> list[tuple[int, np.ndarray]]:
    """The paths of a group of beamlets as (key, mask), the most power first. Each piece from attach
    excludes passive monitor crossings and combines paths joined by continuous seams. Treating the
    two sides of a monitor as separate paths once gave a visibility of 0.21 for a single beam."""
    if b.path is None:
        check_path_count(len(b.q), 1)
        return [(0, np.ones(b.q.shape[0], dtype=np.bool_))]
    by = b.path if b.piece is None else b.piece
    keys = np.unique(by)
    check_path_count(len(by), len(keys))
    out = [(int(k), by == k) for k in keys]
    return sorted(out, key=lambda t: -float(b.weight[t[1]].sum()))


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _tilt_error(Q: np.ndarray, p: np.ndarray, k: float) -> np.ndarray:
    """Each beamlet's tilt error, rad: a beamlet is summed as a quadratic phase across the detector plane. Its real
    wavefront, a sphere of radius R seen on a plane its ray crosses with direction cosines p, adds about
    k (|p| w^3 / (2 R^2) + w^4 / (8 R^3)) across its 1/e^2 radius w: small for beamlets that are narrow or nearly
    flat where they are summed. Width and curvature are taken along the same direction u, w(u) = sqrt(2 / (k u.Im Q.u))
    and 1/R = |u.Re Q.u|, the largest over the principal directions of Im Q and of Re Q: a beamlet wide in one axis
    and curved in the other (a cylindrical lens's line focus) is neither wide nor curved along any one."""
    dirs = np.concatenate([np.linalg.eigh(Q.imag)[1], np.linalg.eigh(Q.real)[1]], -1)  # (m, 2, 4): columns are u
    curv = np.abs(np.einsum("miu,mij,mju->mu", dirs, Q.real, dirs))
    lam = np.maximum(np.einsum("miu,mij,mju->mu", dirs, Q.imag, dirs), 1e-30)
    w = np.sqrt(2 / (k * lam))
    p_abs = np.linalg.norm(p, axis=-1)[:, None]
    return (k * (p_abs * w**3 * curv**2 / 2 + w**4 * curv**3 / 8)).max(-1)


def expansion_error(b: Beamlets) -> float:
    """How far the beamlets at a detector are from their second-order form, in radians of phase, power-weighted:
    the larger of their spread error (too wide where the optics bend their rays unevenly, _spread_error) and their
    tilt error (too wide and tilted where they are summed, _tilt_error)."""
    total = float(b.weight.sum())
    if not total > MIN_FIELD_POWER:  # no power: no field to be blurred
        return 0.0
    tilt = float((b.weight * _tilt_error(b.Q, b.p, b.k)).sum() / total)
    spread = float((b.weight * b.spread).sum() / total) if b.spread is not None else 0.0
    return max(tilt, spread)
