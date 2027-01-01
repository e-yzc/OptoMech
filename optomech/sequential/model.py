"""An ordered, centered train of air-spaced singlets, all distances in mm."""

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
    conic1: float = 0.
    conic2: float = 0.
    asphere1: tuple[float, ...] = ()
    asphere2: tuple[float, ...] = ()


@dataclass(frozen=True)
class Objective:
    measure: str
    target: float = 0.
    weight: float = 1.
    wavelength_nm: float | None = None
    tolerance_mm: float | tuple[float, ...] | None = None

    def __post_init__(self):
        if isinstance(self.tolerance_mm, list):
            object.__setattr__(self, "tolerance_mm", tuple(self.tolerance_mm))


@dataclass(frozen=True)
class FocalConstraint:
    """Set one paraxial focal length by solving a bounded dependent radius."""

    measure: str
    target: float
    wavelength_nm: float
    of: str
    vary: str
    bounds: tuple[float, float]


@dataclass(frozen=True)
class Optimization:
    variables: tuple[tuple[str, str, float, float], ...]
    max_iterations: int
    objectives: tuple[Objective, ...] = ()
    focal_constraint: FocalConstraint | None = None
    thermal_json: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Prescription:
    name: str
    lenses: tuple[Lens, ...]
    wavelengths_nm: tuple[float, ...]
    entrance_pupil_mm: float
    optimize: Optimization | None = None
    fields_deg: tuple[tuple[float, float], ...] = ()
    field_weights: tuple[float, ...] = ()
    # Study targets are names in this schema. Keep an immutable copy across geometry trials.
    _study_json: str | None = field(default=None, repr=False)
    # Immutable inputs survive dataclasses.replace during optimization.
    _barrel_inputs: str | None = field(default=None, repr=False)
    # The parser already computed this immutable representation. Geometry
    # trials use dataclasses.replace, which discards init=False fields.
    _bench_json: str | None = field(default=None, init=False, repr=False, compare=False)
