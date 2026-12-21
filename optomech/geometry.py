"""Rigid optical frames with their local axes stored as rows in world coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .scene.model import Surface

Vec = tuple[float, float, float]
Axes = tuple[Vec, Vec, Vec]


@dataclass(frozen=True)
class Frame:
    """A right-handed rigid frame. ``origin`` is in mm, and ``axes`` holds local basis vectors as rows in world XYZ.

    Conversions accept one vector or arrays with trailing dimension 3. Point conversions include the origin.
    Vector conversions preserve lengths and include rotation only.
    """

    origin: Vec
    axes: Axes

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=float)
        axes = np.asarray(self.axes, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("frame origin must be a finite world XYZ point")
        if (axes.shape != (3, 3) or not np.isfinite(axes).all()
                or not np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-10) or np.linalg.det(axes) < 0):
            raise ValueError("frame axes must be three orthonormal, right-handed row vectors")
        object.__setattr__(self, "origin", cast(Vec, tuple(origin.tolist())))
        object.__setattr__(self, "axes", cast(Axes, tuple(tuple(row) for row in axes.tolist())))

    @classmethod
    def from_axis(cls, origin: Vec, axis: Vec, *, roll_deg: float = 0) -> Frame:
        """Use the optical convention with local z along ``axis`` and roll about local z in degrees."""
        from .scene.values import _turned, frame_from_axis

        return cls(origin, _turned(frame_from_axis(axis), roll_deg))

    @classmethod
    def from_surface(cls, surface: Surface) -> Frame:
        """Use the origin and actual local axes of an optical surface."""
        return cls(surface.origin, surface.frame)

    def point_to_world(self, local: ArrayLike) -> np.ndarray:
        return self.vector_to_world(local) + self.origin

    def point_to_local(self, world: ArrayLike) -> np.ndarray:
        return self.vector_to_local(np.asarray(world, dtype=float) - self.origin)

    def vector_to_world(self, local: ArrayLike) -> np.ndarray:
        return np.asarray(local, dtype=float) @ np.asarray(self.axes)

    def vector_to_local(self, world: ArrayLike) -> np.ndarray:
        return np.asarray(world, dtype=float) @ np.asarray(self.axes).T
