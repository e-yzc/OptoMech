"""Read an ordered prescription and validate its geometry with the native scene builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ..sequential.bench import to_bench, unpack
from ..sequential.model import FocalConstraint, Lens, Objective, Optimization, Prescription
from .build import scene_from_dict
from .model import Scene
from .values import SceneError
from .yaml_input import load_yaml

if TYPE_CHECKING:
    from ..sequential.exchange import System


def prescription_lenses(rows) -> tuple[Lens, ...]:
    return tuple(Lens(name, r1, r2, thickness, diameter, material, gap, k1, k2, tuple(a1), tuple(a2))
                 for name, r1, r2, thickness, diameter, material, gap, k1, k2, a1, a2 in rows)


def prescription_from_dict(data: dict) -> Prescription | System:
    if isinstance(data, dict) and data.get("kind") == "sequential-surfaces":
        from ..sequential.exchange import system_from_dict

        return _ordered(system_from_dict(data))
    return _singlets(data)


def _singlets(data: dict) -> Prescription:
    name, rows, waves, pupil, variables, iterations, objectives, focal, bench = unpack(data)
    lenses = prescription_lenses(rows)
    wavelengths = tuple(waves)
    constraint = FocalConstraint(*focal) if focal else None
    thermal = data.get("optimize", {}).get("thermal")
    plan = None
    if variables or thermal is not None:
        plan = Optimization(tuple(variables), iterations, tuple(Objective(*o) for o in objectives), constraint,
                            json.dumps(thermal) if thermal is not None else None)
    scene_from_dict(json.loads(bench))  # Validate materials, apertures and edge thicknesses.
    inputs = None
    if "barrel" in data:
        inputs = json.dumps({k: data[k] for k in ("barrel", "thermal") if k in data})
    fields = tuple((float(x), float(y)) for x, y in data.get("fields_deg", ()))
    weights = tuple(map(float, data.get("field_weights", [1.] * len(fields))))
    study = json.dumps(data["tolerancing"]) if "tolerancing" in data else None
    spec = Prescription(name, lenses, wavelengths, pupil, plan, fields, weights,
                        _study_json=study, _barrel_inputs=inputs)
    object.__setattr__(spec, "_bench_json", bench)
    return spec


def validate_geometry(spec: Prescription) -> Scene:
    """Validate a programmatically constructed prescription using the same geometry as a loaded one."""
    return scene_from_dict(to_bench(spec))


def load_prescription(
    path: str | Path, *, aiming: str | None = None, material_overrides: dict[str, str] | None = None,
) -> Prescription | System:
    if Path(path).suffix.lower() == ".json":
        from ..sequential.exchange import read_system

        system = read_system(Path(path), [], aiming=aiming, material_overrides=material_overrides)
        if system.import_warnings or aiming is not None:
            return system
        return _ordered(system)
    if material_overrides or aiming is not None:
        raise SceneError("import overrides require Optiland JSON")
    if Path(path).suffix.lower() in (".zmx", ".zar", ".seq"):
        return _load_system(Path(path))
    try:
        data = load_yaml(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SceneError(f"cannot read prescription '{path}': {exc}") from None
    return prescription_from_dict(data)


def _load_system(path: Path) -> Prescription | System:
    from ..sequential.exchange import read_system

    warnings: list[str] = []
    system = read_system(path, warnings)
    if warnings:
        raise SceneError(" / ".join(warnings))
    return _ordered(system)


def _ordered(system: System) -> Prescription | System:
    """Retain the legacy bench and imaging API for representable singlets."""
    from ..sequential.design import prescription_data

    try:
        legacy = system.native()
    except SceneError:
        return system
    # Keep multi-field surface inputs on the surface tracer, including its pupil and imaging conventions.
    if system.tolerancing is not None or system.import_warnings or legacy.fields_deg or any(s.comment for s in system.surfaces[2:-1:2]):
        return system
    try:
        return _singlets(prescription_data(legacy))
    except SceneError:
        # The lens builder requires mechanical edge clearance and equal
        # apertures. A surface table can instead describe clipped bundles.
        return system
