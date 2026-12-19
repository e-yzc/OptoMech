"""An ordered, centered train of air-spaced spherical singlets, all distances in mm."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lens:
    name: str
    r1: float
    r2: float
    thickness: float
    diameter: float
    material: str | float
    gap_after: float


@dataclass(frozen=True)
class Optimization:
    variables: tuple[tuple[str, str, float, float], ...]
    max_iterations: int


@dataclass(frozen=True)
class Prescription:
    name: str
    lenses: tuple[Lens, ...]
    wavelengths_nm: tuple[float, ...]
    entrance_pupil_mm: float
    optimize: Optimization | None = None
