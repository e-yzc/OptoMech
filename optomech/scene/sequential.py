"""Read an ordered prescription and validate its geometry with the native scene builder."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..sequential.bench import to_bench, unpack
from ..sequential.model import FocalConstraint, Lens, Objective, Optimization, Prescription
from .build import scene_from_dict
from .model import Scene
from .values import SceneError
from .yaml_input import load_yaml


def prescription_lenses(rows) -> tuple[Lens, ...]:
    return tuple(Lens(name, r1, r2, thickness, diameter, material, gap, k1, k2, tuple(a1), tuple(a2))
                 for name, r1, r2, thickness, diameter, material, gap, k1, k2, a1, a2 in rows)


def prescription_from_dict(data: dict) -> Prescription:
    name, rows, waves, pupil, variables, iterations, objectives, focal, bench = unpack(data)
    lenses = prescription_lenses(rows)
    wavelengths = tuple(waves)
    constraint = FocalConstraint(*focal) if focal else None
    plan = Optimization(tuple(variables), iterations, tuple(Objective(*o) for o in objectives), constraint) if variables else None
    scene_from_dict(json.loads(bench))  # Validate materials, apertures and edge thicknesses.
    spec = Prescription(name, lenses, wavelengths, pupil, plan)
    object.__setattr__(spec, "_bench_json", bench)
    return spec


def validate_geometry(spec: Prescription) -> Scene:
    """Validate a programmatically constructed prescription using the same geometry as a loaded one."""
    return scene_from_dict(to_bench(spec))


def load_prescription(path: str | Path) -> Prescription:
    try:
        data = load_yaml(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SceneError(f"cannot read prescription '{path}': {exc}") from None
    return prescription_from_dict(data)
