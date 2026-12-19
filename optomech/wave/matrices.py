"""The 2 x 2 complex algebra of Gaussian beamlets: complex curvature through a ray transfer matrix (ABCD), its
amplitude factor 1 / sqrt det(A + B Q) on the branch that keeps the Gouy phase, safe inverses, free space."""

from __future__ import annotations

import math

import numpy as np

_C = np.complex128
_F = np.float64


def _eye(n: int) -> np.ndarray:
    return np.broadcast_to(np.eye(2, dtype=_C), (n, 2, 2))


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _sqrt_gouy(z: np.ndarray) -> np.ndarray:
    """sqrt(z) with the cut at phase -pi/2 instead of -pi. Along a beam each factor a + b q of det(A + B Q) starts
    at 1 and its phase grows from 0 to pi through a focus (backwards in free space it falls towards -pi/2), so
    this branch keeps the Gouy phase whole at and just past a focus, where z sits on the negative real axis."""
    phase = np.angle(z)
    phase = np.where(phase < -math.pi / 2, phase + 2 * math.pi, phase)
    return np.sqrt(np.abs(z)) * np.exp(0.5j * phase)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def sqrt_det(m: np.ndarray) -> np.ndarray:
    """sqrt(det m) for a batch of 2 x 2 complex matrices, as the product of the square roots of the eigenvalues.
    Each eigenvalue is taken on a branch cut at phase -pi/2, which is wrong by a sign per axis after the axis's
    second focus; where the two axes focus together the two errors cancel, so the Gouy phase is kept through any
    number of foci. Where the eigenvalues straddle the cut (a focus after an odd number of reflections, the second
    focus of an astigmatic beam) neighbouring beamlets differ in sign: attach makes them continuous
    (_branch_signs). Where one axis has focused twice more than the other, every beamlet of the path is off alike:
    attach puts it on its branch from the line foci its ray crossed (_focus_signs)."""
    half = (m[:, 0, 0] + m[:, 1, 1]) / 2
    det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    root = np.sqrt(half * half - det)
    return _sqrt_gouy(half + root) * _sqrt_gouy(half - root)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _regular(M: np.ndarray) -> np.ndarray:
    """Which of a batch of 2 x 2 matrices can be inverted: a determinant that is finite and not negligible
    against the size of the entries."""
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    size = np.abs(M).reshape(M.shape[0], 4).max(-1) ** 2
    return np.isfinite(det) & np.isfinite(size) & (np.abs(det) > 1e-12 * size) & (size > 0)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _inverse(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of each 2 x 2 matrix, with the identity in place of those that cannot be inverted, and a mask
    of the ones that could."""
    ok = _regular(M)
    safe = np.where(ok[:, None, None], M, np.eye(2, dtype=M.dtype))
    return np.linalg.inv(safe), ok


def _inverse_each(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of each real square matrix of a batch, and which could be inverted; the identity stands in for
    one that is singular or not finite."""
    ok = np.isfinite(M).all((-2, -1))
    eye = np.eye(M.shape[-1], dtype=M.dtype)
    safe = np.where(ok[:, None, None], M, eye)
    try:
        return np.linalg.inv(safe), ok
    except np.linalg.LinAlgError:  # some are exactly singular: one at a time
        out = np.empty_like(safe)
        for i in range(safe.shape[0]):
            try:
                out[i] = np.linalg.inv(safe[i])
            except np.linalg.LinAlgError:
                out[i], ok[i] = eye, False
        return out, ok


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _transfer(Q: np.ndarray, A, B, C, D, with_ok: bool = False):
    """Complex curvature after a transfer matrix, and the amplitude factor 1 / sqrt(det(A + B Q)).
    A + B Q is singular only for a degenerate ray transfer matrix (its neighbouring rays collapsed onto one,
    at a caustic): there the curvature and the factor are left at Q and 0, and with_ok says which they are."""
    M = A + B @ Q
    inv, ok = _inverse(M)
    out = (C + D @ Q) @ inv
    out = np.where(ok[:, None, None], (out + out.swapaxes(1, 2)) / 2, Q)
    factor = np.where(ok, 1 / sqrt_det(np.where(ok[:, None, None], M, np.eye(2, dtype=M.dtype))), 0)
    return (out, factor, ok) if with_ok else (out, factor)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _free_space(p: np.ndarray, dz) -> np.ndarray:
    """d(position)/d(direction cosines) for a ray moving dz along the plane normal: the B of free space."""
    pz = np.sqrt(1 - (p * p).sum(-1))
    dz = np.asarray(dz, dtype=_F)
    return (dz[..., None, None] * (np.eye(2) / pz[:, None, None]
                                   + p[:, :, None] * p[:, None, :] / pz[:, None, None] ** 3)).astype(_C)
