"""The phase and branch of each beamlet's amplitude: signs that keep one path continuous (_branch_signs), the
line foci a ray crossed (count_foci, for trace._foci) and the branch they put sqrt det on (_focus_signs), and the
phase of reflections (_reflection_phase)."""

from __future__ import annotations

import math

import numpy as np

from .. import _jit as nb
from .._native import backend
from .launch import Launch, _found
from .matrices import _C, _F, sqrt_det


def _flood_signs(start, nbr, c, order):
    ext = backend()
    if ext is None:
        return _numba_flood_signs(start, nbr, c, order)
    sign = np.empty(c.shape[0], dtype=np.int8)
    ext.flood_signs(start, nbr, c, order, sign)
    return sign


@nb.njit(cache=True)
def _numba_flood_signs(start, nbr, c, order):
    """_branch_signs, compiled: from each beamlet not yet reached (in `order`), a breadth-first walk over the
    neighbour graph (CSR: start, nbr) that gives each beamlet it reaches the sign that keeps its amplitude within a
    quarter turn of the one it was reached from. Beamlets of no amplitude are neither changed nor walked through."""
    m = c.shape[0]
    sign = np.zeros(m, dtype=np.int8)
    for i in range(m):
        if c[i] == 0:
            sign[i] = 1
    queue = np.empty(m, dtype=np.int64)
    for r in order:
        if sign[r] != 0:
            continue
        sign[r] = 1
        head, tail = 0, 1
        queue[0] = r
        while head < tail:
            i = queue[head]
            head += 1
            ci = c[i] * sign[i]
            for e in range(start[i], start[i + 1]):
                j = nbr[e]
                if sign[j] != 0:
                    continue
                sign[j] = 1 if (c[j] * ci.conjugate()).real >= 0 else -1
                queue[tail] = j
                tail += 1
    return sign


def count_foci(pos, direc, t, main, nbr, found, curv, eps_p, eps_d, feps, out):
    ext = backend()
    kernel = _numba_count_foci if ext is None else ext.count_foci
    kernel(pos, direc, t, main, nbr, found, curv, eps_p, eps_d, feps, out)


@nb.njit(cache=True)
def _numba_count_foci(pos, direc, t, main, nbr, found, curv, eps_p, eps_d, feps, out):
    """trace._foci's count, compiled: for each ray main[i] (found[i]: its four neighbour rays nbr[i] are on its path),
    the line foci it crosses within distance t along its direction. Its transfer across the ray at pos (from the
    neighbours offset by eps_p in launch x, y and eps_d in direction x, y): X, Y (positions and directions by launch
    position), Xd, Yd (by launch direction), in a basis e1, e2 across the ray. M0 = X + c Xd + i feps Xd and
    N = Y + c Yd + i feps Yd (c = curv, the launch's wavefront curvature); out[i] counts the eigenvalues mu of
    M0^-1 N with Re(1 + t mu) < 0."""
    for i in range(main.shape[0]):
        out[i] = 0
        if not found[i]:
            continue
        r0 = main[i]
        dx, dy, dz = direc[r0, 0], direc[r0, 1], direc[r0, 2]
        # e1 across the ray, e2 = d x e1
        if abs(dx) < 0.9:
            ax, ay, az = 1.0, 0.0, 0.0
        else:
            ax, ay, az = 0.0, 1.0, 0.0
        dot = ax * dx + ay * dy + az * dz
        ax, ay, az = ax - dot * dx, ay - dot * dy, az - dot * dz
        nn = math.sqrt(ax * ax + ay * ay + az * az)
        ax, ay, az = ax / nn, ay / nn, az / nn
        bx, by, bz = dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax
        P = np.empty((2, 4))  # transverse positions by the four launch offsets
        D = np.empty((2, 4))  # and directions
        for r in range(4):
            j = nbr[i, r]
            e = eps_p if r < 2 else eps_d
            px, py, pz = (pos[j, 0] - pos[r0, 0]) / e, (pos[j, 1] - pos[r0, 1]) / e, (pos[j, 2] - pos[r0, 2]) / e
            qx, qy, qz = ((direc[j, 0] - dx) / e, (direc[j, 1] - dy) / e, (direc[j, 2] - dz) / e)
            along = px * dx + py * dy + pz * dz  # back across the ray at its start, to first order in the offset
            px, py, pz = px - along * dx, py - along * dy, pz - along * dz
            P[0, r], P[1, r] = px * ax + py * ay + pz * az, px * bx + py * by + pz * bz
            D[0, r], D[1, r] = qx * ax + qy * ay + qz * az, qx * bx + qy * by + qz * bz
        c = curv[r0]
        m00 = complex(P[0, 0] + c * P[0, 2], feps * P[0, 2])
        m01 = complex(P[0, 1] + c * P[0, 3], feps * P[0, 3])
        m10 = complex(P[1, 0] + c * P[1, 2], feps * P[1, 2])
        m11 = complex(P[1, 1] + c * P[1, 3], feps * P[1, 3])
        n00 = complex(D[0, 0] + c * D[0, 2], feps * D[0, 2])
        n01 = complex(D[0, 1] + c * D[0, 3], feps * D[0, 3])
        n10 = complex(D[1, 0] + c * D[1, 2], feps * D[1, 2])
        n11 = complex(D[1, 1] + c * D[1, 3], feps * D[1, 3])
        det = m00 * m11 - m01 * m10
        if not (abs(det) > 0.0) or not math.isfinite(abs(det)):
            continue
        # K = M0^-1 N
        k00 = (m11 * n00 - m01 * n10) / det
        k01 = (m11 * n01 - m01 * n11) / det
        k10 = (m00 * n10 - m10 * n00) / det
        k11 = (m00 * n11 - m10 * n01) / det
        tr = (k00 + k11) / 2
        root = np.sqrt(tr * tr - (k00 * k11 - k01 * k10))
        tt = t[r0]
        if (1.0 + tt * (tr + root)).real < 0:
            out[i] += 1
        if (1.0 + tt * (tr - root)).real < 0:
            out[i] += 1


def _branch_signs(L: Launch, local: np.ndarray, keys: np.ndarray, first: int, c: np.ndarray,
                  arrived: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """A sign per beamlet (+-1) that makes the amplitudes of one path continuous over the launch samples.

    sqrt_det takes each eigenvalue of A + B Q on a branch cut at phase -pi/2, which is right through any number of
    foci for a beam whose two axes focus together, but where the eigenvalues of neighbouring beamlets sit on either
    side of that cut their amplitudes differ in sign. That happens wherever the cut falls at a focus: after an odd
    number of reflections (the map is a reflection, its eigenvalues g and -g, so one sits at phase pi/2 + pi at the
    focus), and at the second focus of an astigmatic beam; with an aberrated lens the beamlets' own waists straddle
    the plane and the field is scrambled (a fold mirror before a plano-convex f = 50 halved the coupling). The true
    amplitude varies smoothly from ray to ray of one path, so each beamlet takes the sign that keeps it within a
    quarter turn of its launch neighbours that arrive by the same path, from the brightest beamlet out. Where no
    sign is wrong, nothing changes. arrived: _arrivals' found and rows, where known: the two sides of a seam
    between paths (_arrivals) are one beam, and are walked as one."""
    m = c.shape[0]
    if m < 2:
        return np.ones(m)
    found, j = _found(L, local, keys, first) if arrived is None else arrived
    a = np.repeat(np.arange(m), found.shape[1])[found.ravel()]
    b = j.ravel()[found.ravel()]
    if a.size == 0:
        return np.ones(m)
    a, b = np.concatenate([a, b]), np.concatenate([b, a])
    o = np.argsort(a, kind="stable")
    start = np.searchsorted(a[o], np.arange(m + 1))
    order = np.argsort(-np.abs(c), kind="stable")
    return _flood_signs(start, np.ascontiguousarray(b[o]), np.ascontiguousarray(c), order).astype(_F)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _reflection_phase(c: np.ndarray, M: np.ndarray, regular: np.ndarray, reflections: np.ndarray,
                      splits: np.ndarray, frame: np.ndarray, fixed: bool = True,
                      extra: np.ndarray | None = None) -> np.ndarray:
    """The amplitudes c of one source's beamlets at a detector with the phase of their reflections, relative to the
    brightest beamlet (a phase common to all the light of a source at a detector changes nothing measured there, so
    where every beamlet has the same phase, c comes back bit for bit).

    The phase: i per reflection at a splitter and -1 per other reflection (a mirror, total internal reflection): a
    symmetric lossless splitter, r = i sqrt(R) and t = sqrt(T), and an ideal mirror r = -1, so that the two ports of a
    splitter with R + T = 1 share its power whatever the paths. And the branch of the transfer's 1 / sqrt(det M)
    (M = A + B Q at launch): an odd number of reflections makes the ray map a reflection, and reflections out of the
    table plane turn the image, neither of which is a Gouy phase. So the factor is taken as 1 / sqrt_det(G^T M), G the
    turn of the image (the launch x axis carried to the detector, `frame`, with the launch y axis after it, mirrored
    after an odd number of reflections): G^T M is the map with the image turned back, on the branch of a beam that
    went straight. It differs from 1 / sqrt_det(M) by a power of i, which is all that is applied: an exact product.

    extra: what each beamlet's splitter reflections add beyond i (rad: a splitter whose `phase_deg` is not 90, r =
    sqrt(R) exp(i phase); trace's splitter_phase), None where every splitter has the lossless i.

    fixed False (a polarized scene): the reflections' own phases are in each ray's Jones vector (the engine's r_s and
    r_p, the true phase of total internal reflection among them, a splitter's phase_deg), so only the branch of
    sqrt_det is applied here."""
    if extra is not None and (not fixed or not extra.any()):
        extra = None
    m = c.shape[0]
    if m == 0 or not reflections.any():  # no reflection: no phase, and the image is not turned
        return c
    gx, gy = frame[:, 0], frame[:, 1]
    norm = np.hypot(gx, gy)
    norm = np.where(norm > 0, norm, 1.0)
    gx, gy = gx / norm, gy / norm
    p = np.where(reflections % 2 == 1, -1.0, 1.0)
    # G = [[gx, -p gy], [gy, p gx]]: its transpose times M.
    GT = np.stack([np.stack([gx, gy], -1), np.stack([-p * gy, p * gx], -1)], -2).astype(_C)
    ratio = sqrt_det(GT @ M) / sqrt_det(M)
    good = regular & np.isfinite(ratio) & (c != 0)
    q = np.where(good, np.round(np.angle(np.where(good, ratio, 1)) / (math.pi / 2)), 0).astype(np.int64)
    turn = ((2 * reflections - splits - q) if fixed else -q) % 4  # each beamlet's phase, as a power of i
    if not good.any():
        return c
    ref = int(np.argmax(np.where(good, np.abs(c), -1.0)))
    turn = np.where(good, (turn - turn[ref]) % 4, 0)
    if turn.any():
        c = np.where(turn == 1, c * 1j, np.where(turn == 2, -c, np.where(turn == 3, c * -1j, c)))
    if extra is not None:
        c = np.where(good, c * np.exp(1j * (extra - extra[ref])), c)
    return c


# _focus_signs changes a beamlet's branch only where the phase of its det M lies this far (rad) inside the window its
# foci give: never at the window's edge, where a focus lies on the detector plane.
FOCUS_MARGIN = math.pi / 4


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _focus_signs(L: Launch, width: float, M: np.ndarray, regular: np.ndarray, reflections: np.ndarray,
                 frame: np.ndarray, foci: np.ndarray) -> np.ndarray:
    """A sign per beamlet (+-1) that puts its 1 / sqrt det(M) (M = A + B Q at launch) on the branch its path took
    through every focus, from the line foci its ray crossed (trace._foci).

    sqrt_det takes each eigenvalue of M on a cut at phase -pi/2: right through one focus per axis, or any number where
    the two axes focus together, but off by a sign once one axis has focused twice more than the other (the second
    focus of an astigmatic beam, a cylinder relay), where every beamlet of the path is off alike and _branch_signs
    cannot see it. The real part of M is A + B Re(Q), whose eigenvalues vanish where the ray crosses a focus: there an
    eigenvalue's phase passes pi/2 mod pi, and it only grows along the ray. So after m foci each eigenvalue's phase lies
    within pi/2 of j pi (j its own foci) and det M's phase within pi of m pi: the phase of det M is the one in that
    window, taken in the frame that follows the image through its reflections (G^T M, as _reflection_phase), and
    sqrt det is sqrt |det| exp(i phase / 2), applied where the phase lies FOCUS_MARGIN inside the window. An 'angle' launch's M is (A + B' Qw) (I - z Qw)^-1, Qw at the waist
    z_waist away: its window is moved by the phase of det (I - z Qw)^-1, 2 atan(z_waist Im Qw). Where m is not known
    (rays without four neighbours along their path) nothing changes."""
    n = M.shape[0]
    if n == 0 or not foci.any():
        return np.ones(n)
    gx, gy = frame[:, 0], frame[:, 1]
    norm = np.hypot(gx, gy)
    norm = np.where(norm > 0, norm, 1.0)
    gx, gy = gx / norm, gy / norm
    p = np.where(reflections % 2 == 1, -1.0, 1.0)
    GT = np.stack([np.stack([gx, gy], -1), np.stack([-p * gy, p * gx], -1)], -2).astype(_C)
    turned = np.where((reflections > 0)[:, None, None], GT @ M, M)
    reference = sqrt_det(turned)  # the branch the amplitude was given (_transfer, _reflection_phase)
    det = turned[:, 0, 0] * turned[:, 1, 1] - turned[:, 0, 1] * turned[:, 1, 0]
    centre = foci * math.pi
    if L.kind != "position":
        centre = centre + 2 * math.atan(L.z_waist * 2 / (2 * math.pi / L.wavelength_mm * width * width))
    phase = np.angle(det)
    phase = phase + 2 * math.pi * np.round((centre - phase) / (2 * math.pi))
    # Only where the phase lies clear of the window's edges (FOCUS_MARGIN): a detector at a focus of both axes (a
    # fibre face) puts det M at phase pi, the edge between m = 0 and m = 2, and its rays' foci lie on either side of
    # the plane by rounding; there the branch sqrt_det takes is right (each eigenvalue near pi / 2).
    clear = np.abs(phase - centre) < math.pi - FOCUS_MARGIN
    flip = regular & clear & np.isfinite(det) & (det != 0) & (np.cos(phase / 2 - np.angle(reference)) < 0)
    return np.where(flip, -1.0, 1.0)
