"""Transport a pupil mesh along one prescribed optical path."""

from __future__ import annotations

import numpy as np

from .._native import native, workers
from ..engine.packing import index_table, pack_geometry
from ..scene import SceneError, Surface, _is_number


def trace_mesh(faces: list[Surface], origin: np.ndarray, directions: np.ndarray, wavelength_nm: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace in traversal order, starting and ending in air.

    Each input is a mesh of world vectors (rows, columns, 3) or one common
    vector (3,). Return final hit points, outgoing directions, optical paths
    in mm, power fractions and validity. Use only the valid samples.
    """
    if not faces or any(s.kind not in ("refract", "mirror") or s.sp_coated or s.film is not None for s in faces):
        raise SceneError("Pupil transport requires scalar refracting faces or mirrors")
    if not _is_number(wavelength_nm) or wavelength_nm <= 0:
        raise SceneError("Pupil transport needs a positive finite wavelength")
    pos, dirs = (np.ascontiguousarray(a, dtype=float) for a in (origin, directions))
    for a in (pos, dirs):
        if a.ndim not in (1, 3) or a.shape[-1] != 3 or not a.size or not np.isfinite(a).all():
            raise SceneError("Pupil rays need finite world vectors shaped (3,) or (rows, columns, 3)")
    if pos.ndim == dirs.ndim and pos.shape != dirs.shape:
        raise SceneError("Pupil positions and directions must share one mesh")
    if np.any(np.abs(np.einsum("...i,...i->...", dirs, dirs) - 1) > 1e-9):
        raise SceneError("Pupil directions must be unit vectors")
    shape = pos.shape[:-1] or dirs.shape[:-1] or (1, 1)
    sf, si, sa, sp, _, ss = pack_geometry(faces, [])
    nt = index_table(faces, np.array([wavelength_nm]))
    hit, out, opl, power, valid = native.trace_mesh(
        pos.reshape(-1, 3), dirs.reshape(-1, 3), sf[None], si[None], sa[None], sp[None], nt[None], ss[None], workers())
    return (hit.reshape(*shape, 3), out.reshape(*shape, 3), opl.reshape(shape), power.reshape(shape), valid.reshape(shape))
