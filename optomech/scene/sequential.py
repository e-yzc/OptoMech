"""Read an ordered prescription and validate its geometry with the native scene builder."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..sequential.bench import to_bench, unpack
from ..sequential.model import Lens, Objective, Optimization, Prescription
from .build import scene_from_dict
from .model import Scene
from .values import SceneError
from .yaml_input import load_yaml


def prescription_from_dict(data: dict) -> Prescription:
    name, rows, waves, pupil, variables, iterations, objectives, bench = unpack(data)
    lenses = tuple(Lens(*row) for row in rows)
    wavelengths = tuple(waves)
    plan = Optimization(tuple(variables), iterations, tuple(Objective(*o) for o in objectives)) if variables else None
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
