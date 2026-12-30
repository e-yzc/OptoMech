"""Read an ordered prescription and validate its geometry with the native scene builder."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from ..sequential.bench import to_bench
from ..sequential.model import Lens, Optimization, Prescription
from .build import scene_from_dict
from .model import Scene
from .values import SceneError, _check_keys, _positive, is_flat_radius, sag
from .yaml_input import load_yaml


def _mapping(value, keys: set[str], who: str, *, optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise SceneError(f"{who} must be a mapping with named keys")
    _check_keys(value, keys.union(optional), keys, who)
    if not isinstance(value["name"], str) or not value["name"].strip():
        raise SceneError(f"{who} needs a nonempty name")
    return value


def _radius(value, who: str) -> float:
    if value is not None and is_flat_radius(value):
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value == 0:
        raise SceneError(f"{who} needs a nonzero signed radius in mm or .inf for a flat face")
    return float(value)


def _lens(row, index: int) -> Lens:
    keys = {"name", "r1", "r2", "thickness", "diameter", "material", "gap_after"}
    row = _mapping(row, keys, f"lenses[{index}]", optional=("flip",))
    who = f"lens '{row['name']}'"
    material = row["material"]
    if not isinstance(material, str):
        material = _positive(row, "material", who)
    r1, r2 = _radius(row["r1"], f"{who} r1"), _radius(row["r2"], f"{who} r2")
    if not isinstance(row.get("flip", False), bool):
        raise SceneError(f"{who} needs true or false for flip")
    if row.get("flip"):
        r1, r2 = -r2, -r1
    return Lens(row["name"], r1, r2,
                _positive(row, "thickness", who), _positive(row, "diameter", who), material,
                _positive(row, "gap_after", who))


def _optimization(block, lenses: tuple[Lens, ...]) -> Optimization:
    if not isinstance(block, dict) or not all(isinstance(k, str) for k in block):
        raise SceneError("optimize needs a mapping with variables and optional max_iterations")
    _check_keys(block, {"variables", "max_iterations"}, {"variables"}, "optimize")
    count = block.get("max_iterations", 40)
    if type(count) is not int or not 1 <= count <= 500:
        raise SceneError("optimize.max_iterations must be an integer from 1 to 500")
    if not isinstance(block["variables"], list) or not block["variables"]:
        raise SceneError("optimize.variables needs a nonempty list of {of, vary, bounds}")
    by_name = {lens.name: lens for lens in lenses}
    variables: list[tuple[str, str, float, float]] = []
    seen = set()
    for index, row in enumerate(block["variables"]):
        who = f"optimize.variables[{index}]"
        if not isinstance(row, dict) or set(row) != {"of", "vary", "bounds"}:
            raise SceneError(f"{who} needs exactly of, vary and bounds")
        name, attr, bounds = row["of"], row["vary"], row["bounds"]
        if not isinstance(name, str) or name not in by_name:
            raise SceneError(f"{who} needs a lens name in 'of', got {name!r}")
        if attr not in ("r1", "r2", "gap_after"):
            raise SceneError(f"{who} for '{name}' can vary r1, r2 or gap_after")
        if (name, attr) in seen:
            raise SceneError(f"{who} repeats {name}.{attr}, give each variable once")
        seen.add((name, attr))
        if (not isinstance(bounds, list) or len(bounds) != 2
                or not all(type(x) in (float, int) and math.isfinite(x) for x in bounds)):
            raise SceneError(f"{who} needs bounds [lower, upper] in mm with two finite numbers")
        lo, hi = map(float, bounds)
        initial = getattr(by_name[name], attr)
        if not math.isfinite(initial):
            raise SceneError(f"{who} cannot vary flat {name}.{attr}, start with a finite radius")
        if lo >= hi or not lo <= initial <= hi or lo <= 0 <= hi:
            raise SceneError(f"{who} needs increasing bounds containing {name}.{attr} = {initial:g} mm "
                             "and excluding zero")
        variables.append((name, attr, lo, hi))
    return Optimization(tuple(variables), count)


def prescription_from_dict(data: dict) -> Prescription:
    keys = {"kind", "name", "lenses", "wavelengths_nm", "entrance_pupil_mm"}
    data = _mapping(data, keys, "sequential prescription", optional=("optimize",))
    if data["kind"] != "sequential":
        raise SceneError("give 'kind: sequential' for an ordered lens prescription")
    for key in ("lenses", "wavelengths_nm"):
        if not isinstance(data[key], list) or not data[key]:
            raise SceneError(f"'{key}' must be a nonempty list")
    wavelengths = tuple(_positive({"wavelengths_nm": w}, "wavelengths_nm", "prescription")
                        for w in data["wavelengths_nm"])
    if len(set(wavelengths)) != len(wavelengths):
        raise SceneError("list each wavelength only once in wavelengths_nm")
    lenses = tuple(_lens(row, i) for i, row in enumerate(data["lenses"]))
    pupil = _positive(data, "entrance_pupil_mm", "prescription")
    if pupil > lenses[0].diameter:
        raise SceneError(f"entrance_pupil_mm exceeds '{lenses[0].name}' diameter of {lenses[0].diameter:g} mm")
    plan = _optimization(data["optimize"], lenses) if "optimize" in data else None
    spec = Prescription(data["name"], lenses, wavelengths, pupil, plan)
    validate_geometry(spec)
    return spec


def validate_geometry(spec: Prescription) -> Scene:
    """Check glass, material bands and clearances before conversion."""
    lenses = spec.lenses
    scene = scene_from_dict(to_bench(spec))  # glass bands, names, face radii and edge thickness
    # For coaxial spherical faces the separation is monotone over their common radius.
    for i, lens in enumerate(lenses):
        following = lenses[i + 1] if i + 1 < len(lenses) else None
        radius = min(lens.diameter, following.diameter if following else lens.diameter) / 2
        clearance = lens.gap_after - sag(1 / lens.r2, radius)
        if following:
            clearance += sag(1 / following.r1, radius)
        if clearance <= 0:
            target = following.name if following else "the image plane"
            raise SceneError(f"'{lens.name}' reaches {target} at the rim ({clearance:g} mm clearance), "
                             "increase gap_after")
    return scene


def load_prescription(path: str | Path) -> Prescription:
    try:
        data = load_yaml(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SceneError(f"cannot read prescription '{path}': {exc}") from None
    return prescription_from_dict(data)
