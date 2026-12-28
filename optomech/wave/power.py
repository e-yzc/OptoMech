"""The field power, exactly: the overlap integrals of every pair of beamlets that overlap at all, found by
_candidates and summed compiled (_pair_kernel, in up to PAIR_SLICES slices so the sum is the same on any number of
threads); each beamlet's share of it, the products of paths, and the launch-plane shares of a source's
beamlets (launch_shares, kept_shares) that edge power is measured against."""

from __future__ import annotations

import cmath
import math
from dataclasses import replace

import numpy as np

from .. import _jit as nb
from .._native import backend
from ..engine import spatial
from ..engine.kernels import PARALLEL
from .beamlets import Beamlets, _beamlet_radius, _copy_rows, launch_support, paths, subset
from .launch import MIN_FIELD_POWER, FieldError, Launch, beamlet_start
from .matrices import _C, _F, _inverse, _sqrt_gouy

# Two beamlets overlap by at most exp(-d^2 / (s_i^2 + s_j^2)) of their norms, where d is how far apart their centres
# are and s their 1/e field radii, both in position and in direction (angular spectrum); field_power leaves out the
# pairs for which either bound is below e^-POWER_CUT.
POWER_CUT = 25.0


def _wave():
    """The package optomech.wave. This module's calls of beamlet_shares look it up there, as they did when wave was
    one module, so a caller that replaces wave.beamlet_shares (a test that counts the field power's pair
    sums does so) still reaches them."""
    from .. import wave
    return wave


def _pair_terms(b: Beamlets) -> tuple[np.ndarray, np.ndarray]:
    """Each beamlet's phase written about the plane's origin, k (const + lin x + x Q x / 2): lin (n, 2), const."""
    q = b.q.astype(_C)
    p = b.p.astype(_C)
    Qq = np.einsum("nij,nj->ni", b.Q, q)
    return p - Qq, b.opl - (p * q).sum(-1) + 0.5 * (q * Qq).sum(-1)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _pair_overlaps(b: Beamlets, i: np.ndarray, j: np.ndarray, terms=None) -> np.ndarray:
    """(The NumPy form of _overlap_one, kept as its reference in the tests.) The overlap integrals over the plane of
    beamlet i with the complex conjugate of beamlet j, each with its amplitude: Gaussian integrals in closed form, int
    exp(-x M x / 2 + v x + const) = 2 pi / sqrt(det M) exp(v M^-1 v / 2 + const), with M = -i k (Q_i - Q_j*), whose real
    part k (Im Q_i + Im Q_j) is positive definite. The 2 x 2 algebra is written out."""
    k = b.k
    lin, const = terms if terms is not None else _pair_terms(b)
    Qi, Qj = b.Q[i], b.Q[j]
    a = -1j * k * (Qi[:, 0, 0] - Qj[:, 0, 0].conj())
    c = -1j * k * (Qi[:, 0, 1] - Qj[:, 0, 1].conj())
    d = -1j * k * (Qi[:, 1, 1] - Qj[:, 1, 1].conj())
    v = 1j * k * (lin[i] - lin[j].conj())
    e = 1j * k * (const[i] - const[j].conj())
    det = a * d - c * c
    vSv = (d * v[:, 0] ** 2 - 2 * c * v[:, 0] * v[:, 1] + a * v[:, 1] ** 2) / det
    half = (a + d) / 2
    root = np.sqrt(half * half - det)
    out = b.c[i] * b.c[j].conj() * (2 * math.pi) / (_sqrt_gouy(half + root) * _sqrt_gouy(half - root)) \
        * np.exp(0.5 * vSv + e)
    return np.where(np.isfinite(out), out, 0)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def field_power(b: Beamlets) -> np.ndarray:
    """The integral of |E|^2 over the detector plane, exactly: the sum over pairs of beamlets of their overlap
    integrals (closed form), over the pairs that overlap at all (POWER_CUT; spatial.close_pairs over the beamlets'
    centres in position and direction finds them). Unlike a grid fitted to the intensity, this keeps the faint wide halo
    of an aberrated focus, which can hold a few percent of the power. Raises FieldError where the field sums to
    nothing."""
    b._check_cache()
    if b._power is not None:
        return b._power
    P = _wave().beamlet_shares(b).sum()
    if not (math.isfinite(float(P)) and float(P) > MIN_FIELD_POWER):
        raise FieldError(f"the beamlets sum to a field of power {float(P):.3g}: the light arrives, but its field "
                         "cancels, so it cannot be measured")
    b._power = P
    return P


def beamlet_shares(b: Beamlets, of: np.ndarray | None = None) -> np.ndarray:
    """Each beamlet's share of the field power, Re <G_i|E> (n,): its overlap with the field of them all, over the
    pairs that overlap at all, as field_power sums them. They sum to the field power. With `of` (a mask), only those
    beamlets' shares are summed (the pairs that hold none of them are left out); the others are nan."""
    n = b.q.shape[0]
    out = _pair_sum(b, np.arange(n), 0, of).real
    return out if of is None else np.where(of, out, np.nan)


def path_products(b: Beamlets) -> tuple[list[int], np.ndarray]:
    """The paths of a group of beamlets (paths(), the most power first) and the overlaps of their fields, M[a, c] =
    <E_a|E_c> = int E_a E_c* over the plane, in one pass over the pairs that overlap at all (as field_power sums
    them): M[a, a] is path a's field power, the sum of M the field power of them all."""
    return _path_products(b, integrated=False)


def _path_products(b: Beamlets, *, integrated: bool) -> tuple[list[int], np.ndarray]:
    original = b
    parts = paths(b)
    n, m = b.q.shape[0], len(parts)
    label = np.zeros(n, dtype=np.int64)
    for a, (_, mask) in enumerate(parts):
        label[mask] = a
    # Integrate each support separately, retaining all interference within it. In particular, if
    # A = X + Y and a second arm carries X and Y separately, A has to be split too. Zeroing only
    # the X-Y path entry would leave both cross terms in A and break positivity of the Gram matrix.
    support = None
    if integrated and m > 1 and b.share is not None and b.piece is not None and b.ray is not None:
        support = launch_support(b.ray, b.piece)
        if b.kept is not None and support.max() > 0:
            # An edge removes a larger fraction of a small support. Restore their relative weights
            # before combining the arms. Keep the overall scale for mode_power to restore once.
            kept = np.bincount(support, weights=b.kept)
            passed = np.bincount(support, weights=b.share)
            factor = np.divide(passed, kept, out=np.ones_like(kept), where=kept > 0)
            factor = np.maximum(factor, 1.0)
            if kept.sum() > 0:
                factor *= kept.sum() / (factor @ kept)
                b = replace(b, c=b.c * np.sqrt(factor[support]))
    M = _pair_sum(b, label, m, support=support).reshape(m, m)
    if support is not None and support.max() > 0:
        # Launch supports can be remapped onto the same detector-plane modes. Compare
        # the sharp-pupil estimate with the field actually used for mode projection.
        assert original.share is not None
        passed = np.array([original.share[mask].sum() for _, mask in parts])
        kept = M.diagonal().real if original.kept is None else np.array(
            [original.kept[mask].sum() for _, mask in parts])
        lost = float(np.maximum(passed - kept, 0).sum())
        resolved = _pair_sum(original, label, m).reshape(m, m)
        M = _complete_products(M, resolved, lost)
    return [k for k, _ in parts], M


def _complete_products(held: np.ndarray, resolved: np.ndarray, lost: float) -> np.ndarray:
    """Complete the resolved detector Gram matrix with unresolved edge power.

    mode_power restores the factor (D + L)/D. On this scale the difference between
    the sharp-pupil estimate and the resolved field must itself be a Gram matrix:
    no linear combination of paths can have negative unresolved power. This also
    holds after applying the mutual coherence matrix for a finite linewidth.
    """
    if not lost:
        return resolved
    each = float(held.trace().real)
    if each <= 0:
        return resolved
    scale = 1 + lost / each
    remainder = held * scale - resolved
    # The launch-plane estimate and propagated beamlets differ slightly even for
    # an ideal phase step. Allow 0.01% of the estimated edge loss for this error.
    if np.linalg.eigvalsh(remainder)[0] >= -1e-4 * lost:
        return held
    # The edge cannot explain this overlap. Keep the full detector field, with
    # the same fractional edge correction as a common aperture (mode_power).
    # This preserves nulls: identical remapped fields cancel at opposite phase.
    return resolved


def degree_of_coherence(difference_mm: np.ndarray | float, coherence: tuple[float, bool]) -> np.ndarray:
    """|gamma| of light of one source whose two parts differ in optical path by difference_mm, for a line of FWHM
    dnu (coherence = (L = c / dnu in mm, Lorentzian)): exp(-(pi d / L)^2 / (4 ln 2)) for a Gaussian line, the
    Fourier transform of its spectrum; exp(-pi |d| / L) for a Lorentzian one."""
    length, lorentzian = coherence
    x = math.pi * np.abs(np.asarray(difference_mm, dtype=_F)) / length
    return np.exp(-x) if lorentzian else np.exp(-(x * x) / (4 * math.log(2)))


def path_delays(b: Beamlets, masks: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each path's optical path length at the detector (mm, power-weighted mean of its beamlets' opl) and its spread
    across its own beam (the power-weighted rms about that mean), for the paths of paths(b) in that order (or
    `masks`)."""
    if masks is None:
        masks = [m for _, m in paths(b)]
    mean, spread = np.zeros(len(masks)), np.zeros(len(masks))
    for a, m in enumerate(masks):
        w = b.weight[m]
        w = w if float(w.sum()) > 0 else np.ones_like(w)
        o = b.opl[m]
        mean[a] = float((w * o).sum() / w.sum())
        spread[a] = math.sqrt(max(float((w * (o - mean[a]) ** 2).sum() / w.sum()), 0.0))
    return mean, spread


def port_products(b: Beamlets, *, coherent: bool = False) -> tuple[list[int], np.ndarray]:
    """Integrated path products with cut-edge and remapped-pupil corrections. Each pair of paths
    is weighted by its degree of coherence at the path delay, except for coherent mode overlaps. Cache only
    the unweighted products, so coupling, power, visibility and residuals can share the same pair sum."""
    b._check_cache()
    if b._products is None:
        keys, M = _path_products(b, integrated=True)
        M.setflags(write=False)
        b._products = keys, M
    keys, M = b._products
    if coherent or b.coherence is None or len(keys) < 2:
        return keys.copy(), M
    mean, _ = path_delays(b)
    return keys.copy(), M * degree_of_coherence(mean[:, None] - mean[None, :], b.coherence)


# Slices depend on the result size alone, so summation order is independent of the thread count.
# Up to 32 MiB of complex128 accumulators for the path matrix, and 32 MiB of candidate index pairs.
PAIR_SLICES = 32
PAIR_BUDGET = 32 * 1024**2


def _pair_sum(b: Beamlets, label: np.ndarray, m: int, of: np.ndarray | None = None,
              support: np.ndarray | None = None) -> np.ndarray:
    """The overlaps <G_i|G_j> of every pair of beamlets that overlap at all (POWER_CUT), each pair once and each
    beamlet with itself, summed by label: with m = 0 the real part into i and into j (each beamlet's share, n), else
    into [label i, label j] and its conjugate into [label j, label i] (an m x m matrix, flat). With `of`, only the
    pairs that hold one of those. The candidates come from _candidates; the closeness test and the overlap integral
    (_pair_overlaps, written out) run compiled. A polarized field sums each copy on its own, over that copy's pairs,
    <G_i|G_j> c_i c_j* (pol_i . pol_j*), and nothing across the copies, which add in power."""
    if b.pol is None:
        return _copy_sum(b, label, m, of, support)
    out = np.zeros(b.q.shape[0] if m == 0 else m * m, dtype=_C)
    for rows in _copy_rows(b):
        sub_of = None if of is None else np.asarray(of, dtype=np.bool_)[rows]
        sub_label = np.arange(rows.size) if m == 0 else np.ascontiguousarray(label[rows])
        values = _copy_sum(subset(b, rows), sub_label, m, sub_of, None if support is None else support[rows])
        if m == 0:
            out[rows] += values
        else:
            out += values
    return out


def _copy_sum(b: Beamlets, label: np.ndarray, m: int, of: np.ndarray | None,
              support: np.ndarray | None = None) -> np.ndarray:
    """One coherent field, with scalar or Jones amplitudes."""
    n = b.q.shape[0]
    lin, const = _pair_terms(b)
    I, J, wide, narrow, rq, rp = _candidates(b, of)
    mask = np.ones(n, dtype=np.bool_) if of is None else np.asarray(of, dtype=np.bool_)
    size = n if m == 0 else m * m
    slices = min(PAIR_SLICES, max(1, PAIR_BUDGET // (max(size, 1) * np.dtype(_C).itemsize)))
    acc = np.zeros((slices, size), dtype=_C)
    pol = None if b.pol is None else np.ascontiguousarray(b.pol)
    if support is None:
        support = np.zeros(n, dtype=np.int64)
    ext = backend()
    inputs = (b.q, b.p, b.Q, b.c, lin, const, rq, rp)
    if ext is None:
        with PARALLEL:
            _pair_kernel(*(np.ascontiguousarray(x) for x in inputs), float(b.k),  # type: ignore[call-arg]
                         I, J, wide, narrow, mask, of is not None, label, m, support, float(POWER_CUT), acc, pol)
    else:
        # Candidate indices and the narrow mask are contiguous arrays created by _candidates.
        def buffer(x, dtype):
            return np.require(x, dtype=dtype, requirements=("C", "A"))

        dtypes = (_F, _F, _C, _C, _C, _C, _F, _F)
        workers = 1 if len(I) + n * (len(wide) + 1) < 2048 else nb.get_num_threads()
        ext.pair_kernel(*(buffer(x, dtype) for x, dtype in zip(inputs, dtypes)), float(b.k),
                        I, J, wide, narrow, buffer(mask, np.bool_), of is not None, buffer(label, np.int64),
                        m, buffer(support, np.int64), float(POWER_CUT), acc,
                        None if pol is None else buffer(pol, _C), workers)
    return acc.sum(0)


@nb.njit(cache=True, inline="always")
def _gouy_root(z):
    """_sqrt_gouy of one number."""
    phase = math.atan2(z.imag, z.real)
    if phase < -math.pi / 2:
        phase += 2 * math.pi
    return math.sqrt(abs(z)) * cmath.exp(0.5j * phase)


@nb.njit(cache=True, inline="always")
def _overlap_one(Q, c, lin, const, k, i, j, pol=None):
    """_pair_overlaps of one pair: 0 where it is not finite."""
    a = -1j * k * (Q[i, 0, 0] - Q[j, 0, 0].conjugate())
    cc = -1j * k * (Q[i, 0, 1] - Q[j, 0, 1].conjugate())
    d = -1j * k * (Q[i, 1, 1] - Q[j, 1, 1].conjugate())
    v0 = 1j * k * (lin[i, 0] - lin[j, 0].conjugate())
    v1 = 1j * k * (lin[i, 1] - lin[j, 1].conjugate())
    e = 1j * k * (const[i] - const[j].conjugate())
    det = a * d - cc * cc
    vSv = (d * v0 * v0 - 2 * cc * v0 * v1 + a * v1 * v1) / det
    half = (a + d) / 2
    root = cmath.sqrt(half * half - det)
    out = c[i] * c[j].conjugate() * (2 * math.pi) / (_gouy_root(half + root) * _gouy_root(half - root)) \
        * cmath.exp(0.5 * vSv + e)
    if not (math.isfinite(out.real) and math.isfinite(out.imag)):
        out = 0j
    return out if pol is None else out * _pol_dot(pol, i, j)


@nb.njit(cache=True, inline="always")
def _near(q, p, rq, rp, cut, i, j):
    """Whether two beamlets may overlap by more than e^-POWER_CUT: close in position and in direction."""
    dq = (q[i, 0] - q[j, 0]) ** 2 + (q[i, 1] - q[j, 1]) ** 2
    dp = (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2
    return dq <= cut * (rq[i] * rq[i] + rq[j] * rq[j]) and dp <= cut * (rp[i] * rp[i] + rp[j] * rp[j])


@nb.njit(cache=True, inline="always")
def _add(acc, label, m, i, j, o):
    if m == 0:
        acc[i] += o.real
        acc[j] += o.real
    else:
        acc[label[i] * m + label[j]] += o
        acc[label[j] * m + label[i]] += o.conjugate()


@nb.njit(parallel=True, cache=True)
def _pair_kernel(q, p, Q, c, lin, const, rq, rp, k, I, J, wide, narrow, of, has_of, label, m, support, cut, acc, pol=None):
    """_pair_sum, compiled: slice s of the candidate pairs (I, J), of the wide beamlets (each with every other) and of
    the beamlets themselves goes into acc[s]."""
    n, slices = q.shape[0], acc.shape[0]
    for s in nb.prange(slices):
        row = acc[s]
        for t in range(s * len(I) // slices, (s + 1) * len(I) // slices):
            i, j = I[t], J[t]
            if support[i] == support[j] and _near(q, p, rq, rp, cut, i, j):
                _add(row, label, m, i, j, _overlap_one(Q, c, lin, const, k, i, j, pol))
        for w in range(s * len(wide) // slices, (s + 1) * len(wide) // slices):
            i = wide[w]
            for j in range(n):
                if j == i or not (narrow[j] or j > i):  # each pair once
                    continue
                if has_of and not (of[i] or of[j]):
                    continue
                if support[i] == support[j] and _near(q, p, rq, rp, cut, i, j):
                    _add(row, label, m, i, j, _overlap_one(Q, c, lin, const, k, i, j, pol))
        for i in range(s * n // slices, (s + 1) * n // slices):
            if not has_of or of[i]:
                o = _overlap_one(Q, c, lin, const, k, i, i, pol)
                if m == 0:
                    row[i] += o.real
                else:
                    row[label[i] * m + label[i]] += o.real


@nb.njit(cache=True, inline="always")
def _pol_dot(pol, i, j):
    """pol_i . pol_j*: how much of two beamlets' fields share a polarization."""
    return pol[i, 0] * pol[j, 0].conjugate() + pol[i, 1] * pol[j, 1].conjugate()


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _candidates(b: Beamlets, of: np.ndarray | None = None):
    """The candidates for the pairs of beamlets that overlap at all (POWER_CUT), as _pair_kernel tests them: pairs
    (I, J) of the usual beamlets within cut times the widest usual radius on every axis (a box around each beamlet
    in phase space), and the few beamlets wider than that (`wide`), each to be paired with every other; with `of`,
    only the pairs that may hold one of those. Also `narrow` (not wide) and each beamlet's 1/e field radii in
    position and in direction (rq, rp)."""
    n = b.q.shape[0]
    # 1/e field radii (the 1/e^2 intensity radii), the largest across, in position and in direction: the angular
    # spectrum falls as exp(-(k/2) f (-Im Q^-1) f) about the beamlet's direction.
    rq = _beamlet_radius(b)
    inv, regular = _inverse(b.Q)
    lam = np.linalg.eigvalsh(-inv.imag)[:, 0]
    rp = np.where(regular & (lam > 0), np.sqrt(2 / (b.k * np.maximum(lam, 1e-300))), math.inf)
    cut = math.sqrt(2 * POWER_CUT)
    finite = np.isfinite(rq) & np.isfinite(rp)
    if finite.any():
        sq, sp = (float(np.quantile(x[finite], 0.98)) for x in (rq, rp))
    else:
        sq = sp = 0.0
    wide = np.nonzero(~finite | (rq > sq) | (rp > sp))[0]
    narrow = np.ones(n, dtype=np.bool_)
    narrow[wide] = False
    if sq > 0 and sp > 0:
        scaled = np.concatenate([b.q / (cut * sq), b.p / (cut * sp)], -1)
        pick = narrow
        if of is not None and of.any():  # only the beamlets within reach of those asked for
            lo, hi = scaled[of].min(0) - 1, scaled[of].max(0) + 1
            pick = narrow & ((scaled >= lo) & (scaled <= hi)).all(-1)
        at = np.nonzero(pick)[0]
        try:
            pairs = at[spatial.close_pairs(scaled[at], max_pairs=PAIR_BUDGET // 16)]
        except OverflowError:
            # A dense cloud: stream every pair through the kernel's wide-beamlet loop instead.
            wide = np.arange(n)
            narrow[:] = False
            pairs = np.zeros((0, 2), dtype=np.int64)
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
    i, j = pairs[:, 0], pairs[:, 1]
    if of is not None:
        keep = of[i] | of[j]
        i, j = i[keep], j[keep]
    return (np.ascontiguousarray(i, dtype=np.int64), np.ascontiguousarray(j, dtype=np.int64),
            wide.astype(np.int64), narrow, rq, rp)


def _power_or_zero(b: Beamlets) -> float:
    """field_power, 0 where the field cancels (a dark port)."""
    try:
        return float(field_power(b))
    except FieldError:
        return 0.0


_LAUNCH_SHARES: dict[tuple, np.ndarray] = {}
_KEPT_SHARES: dict[tuple, np.ndarray] = {}


def _launch_key(L: Launch, width: float) -> tuple:
    """What a source's launch beamlets of this width are made from: the key of launch_shares and kept_shares."""
    return (L.kind, L.sample.shape[0], L.spacing, L.w, L.curvature, L.flat, L.w0, L.z_waist, L.wavelength_mm,
            float(width))


def launch_shares(L: Launch, width: float, rows: np.ndarray) -> np.ndarray:
    """The share of the source's field power in the launch plane (beamlet_shares) of the launch beamlets `rows`, for
    beamlets of this width, with every beamlet of the source there: what each holds of a field that nothing has cut.
    Every row is summed once per launch, whatever rows are asked: a sum over the pairs of only the rows asked would
    follow that call's candidate pairs, and the last bits would depend on what the process asked before. Kept for
    the last few launches (an optimizer traces the same source many times)."""
    return _launch_shares(L, width, _LAUNCH_SHARES, _launch_key(L, width), None)[rows]


def kept_shares(L: Launch, width: float, rows: np.ndarray) -> np.ndarray:
    """The share of each of the launch beamlets `rows` (of this width) in the launch-plane field of those beamlets
    alone: the field one piece of a cut beam holds, the beamlets being exact there. Against its share of the uncut
    field (launch_shares) the difference, Re <G_i|the beamlets cut away>, is what the cut's blur over a beamlet width
    takes from the beamlet's share (edge_power), and nothing of the beamlets' expansion error on the way here, which
    an uncut beam has as well. Kept for the last few sets of rows (an optimizer's trials cut the same rays)."""
    if rows.size == 0:
        return np.zeros(0, dtype=_F)
    each, back = np.unique(rows, return_inverse=True)
    key = (_launch_key(L, width), each.tobytes())
    return _launch_shares(L, width, _KEPT_SHARES, key, each)[back]


def _launch_shares(L: Launch, width: float, cache: dict, key: tuple, each: np.ndarray | None) -> np.ndarray:
    """Cache the complete launch or the requested subset in its own bounded LRU."""
    known = cache.pop(key, None)
    if known is None:
        rows = np.arange(L.sample.shape[0]) if each is None else each
        amp, Q0 = beamlet_start(L, 0.0, rows, width)
        pick = slice(None) if each is None else each
        opl = np.asarray(L.opl0[pick], dtype=_F)
        b = Beamlets(np.ascontiguousarray(L.pos[pick, :2], dtype=_F), np.ascontiguousarray(L.dir[pick, :2], dtype=_F),
                     opl - opl.min(), Q0, amp, 2 * math.pi / L.wavelength_mm, L.weight[pick])
        known = _wave().beamlet_shares(b)
    while len(cache) >= 16:
        cache.pop(next(iter(cache)))
    cache[key] = known
    return known
