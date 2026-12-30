"""An ordered, centered train of air-spaced spherical singlets, all distances in mm."""

from __future__ import annotations

from dataclasses import dataclass, field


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
class Objective:
    measure: str
    target: float = 0.
    weight: float = 1.
    wavelength_nm: float | None = None


@dataclass(frozen=True)
class Optimization:
    variables: tuple[tuple[str, str, float, float], ...]
    max_iterations: int
    objectives: tuple[Objective, ...] = ()


@dataclass(frozen=True)
class Prescription:
    name: str
    lenses: tuple[Lens, ...]
    wavelengths_nm: tuple[float, ...]
    entrance_pupil_mm: float
    optimize: Optimization | None = None
    # The parser already computed this immutable representation. Geometry
    # trials use dataclasses.replace, which discards init=False fields.
    _bench_json: str | None = field(default=None, init=False, repr=False, compare=False)
