"""Transport a sampled scalar field through a single-valued two-dimensional pupil."""

from __future__ import annotations

import numpy as np

from .._native import native
from ..scene import SceneError, _is_number


def _mesh(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, y))
    mask = np.ascontiguousarray(valid, dtype=np.uint8)
    if u.ndim != 2 or min(u.shape) < 2 or v.shape != u.shape or mask.shape != u.shape:
        raise SceneError("Pupil coordinates and validity mask must share a two-dimensional mesh")
    return u, v, mask


def jacobian(x: np.ndarray, y: np.ndarray, valid: np.ndarray, pitch: float) -> np.ndarray:
    """Absolute output area per unit incident area, zero outside the resolved pupil.

    A global parity reversal is allowed. A local reversal requires separate wavefront sheets.
    """
    if not _is_number(pitch) or pitch <= 0:
        raise SceneError("Pupil pitch must be positive and finite")
    try:
        return native.mesh_jacobian(*_mesh(x, y, valid), pitch)
    except ValueError as exc:
        raise SceneError(str(exc)) from exc


def remap(x: np.ndarray, y: np.ndarray, valid: np.ndarray, field: np.ndarray, axis: np.ndarray,
          *, opl: np.ndarray | None = None, live: np.ndarray | None = None, half_wave: float = 0.) -> np.ndarray:
    """Interpolate a flux-corrected field onto equal, uniformly spaced output axes.

    The input amplitude must already include the inverse square root of the area ratio.
    Interpolate phase along mesh edges, which must each resolve the local phase gradient.
    """
    mesh = _mesh(x, y, valid)
    values = np.ascontiguousarray(field, dtype=np.complex128)
    if values.shape != mesh[0].shape:
        raise SceneError("The field must have one complex amplitude per pupil sample")
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
        raise SceneError("The output pupil needs a finite sampling axis")
    pitch = (axis[-1] - axis[0]) / (len(axis) - 1)
    if pitch <= 0 or not np.allclose(np.diff(axis), pitch, rtol=1e-9, atol=0):
        raise SceneError("The output pupil needs a uniform increasing axis")
    path = None if opl is None else np.ascontiguousarray(opl, dtype=float)
    bright = None if live is None else np.ascontiguousarray(live, dtype=np.uint8)
    try:
        return native.mesh_remap(*mesh, values, axis[0], pitch, len(axis), path, bright, half_wave)
    except ValueError as exc:
        raise SceneError(str(exc)) from exc
