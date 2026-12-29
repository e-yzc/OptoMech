"""Refractive indices. Wavelengths are in micrometres.

The dispersion data are in `materials.yaml`: a curated set of glasses, crystals and plastics from the
refractiveindex.info database (CC0), each with its formula, the wavelengths it holds for and its source. Every
formula is used as published, the way optiland and the database's own site evaluate it: catalogue glasses give the
index relative to air, most crystal data the absolute index (`n_is_absolute` in the file says which).

Names match without case, spaces, hyphens or underscores ("N-BK7", "nbk7", "n_bk7"), and each material may carry
aliases ("BK7", "UVFS", "silicon"). A number is a constant index.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
import yaml

_UNITY = ("air", "vacuum")


@dataclass(frozen=True)
class Material:
    name: str
    formula: int
    coefficients: tuple[float, ...]
    range_um: tuple[float, float]
    aliases: tuple[str, ...] = ()
    nd: float | None = None
    vd: float | None = None
    n_is_absolute: bool | None = None
    note: str = ""
    source: str = ""
    reference: str = ""


@lru_cache(maxsize=1024)
def _key(material: str) -> str:
    return re.sub(r"[\s_\-]+", "", material.strip().upper())


@lru_cache(maxsize=1)
def _database() -> tuple[dict[str, Material], dict[str, str]]:
    """The materials by name, and every normalised name or alias to that name."""
    text = Path(__file__).with_name("materials.yaml").read_text(encoding="utf-8")
    raw = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    table: dict[str, Material] = {}
    lookup: dict[str, str] = {}
    for name, r in raw.items():
        m = Material(name=name, formula=int(r["formula"]), coefficients=tuple(float(c) for c in r["coefficients"]),
                     range_um=(float(r["range_um"][0]), float(r["range_um"][1])),
                     aliases=tuple(r.get("aliases", ())), nd=r.get("nd"), vd=r.get("vd"),
                     n_is_absolute=r.get("n_is_absolute"), note=r.get("note", ""), source=r.get("source", ""),
                     reference=r.get("reference", ""))
        _check_arity(m)
        table[name] = m
        for alias in (name, *m.aliases):
            k = _key(alias)
            if lookup.get(k, name) != name:
                raise ValueError(f"materials.yaml: {alias!r} names both {lookup[k]} and {name}")
            lookup[k] = name
    for name in _UNITY:
        lookup[_key(name)] = name
    return table, lookup


def _check_arity(m: Material) -> None:
    n, f = len(m.coefficients), m.formula
    ok = {1: n % 2 == 1, 2: n % 2 == 1, 3: n % 2 == 1, 5: n % 2 == 1, 6: n % 2 == 1, 4: n >= 9 and n % 2 == 1,
          7: n >= 3, 8: n == 4, 9: n == 6}.get(f, False)
    if not ok:
        raise ValueError(f"materials.yaml: {m.name}: {n} coefficients do not fit formula {f}")


# Materials a scene defines (its `materials:` block, scene.build): content-addressed, so a name in one scene and the
# same name with other coefficients in another never meet. Registered by `register`; read wherever a name is.
_SCENE: dict[str, Material] = {}


def register(name: str, formula: int, coefficients, range_um, n_is_absolute: bool | None = None) -> str:
    """Register a material of a scene's own and return the name every engine reads it by: `name` with a hash of its
    data, '{name} [scene XXXXXXXX]'. ValueError where its coefficients do not fit the formula or the name is a known
    material's (a scene cannot redefine N-BK7)."""
    import hashlib

    if _key(name) in _database()[1]:
        raise ValueError(f"{name!r} is already a known material ({_database()[1][_key(name)]}); give yours a name "
                         "of its own")
    m = Material(name=name, formula=int(formula), coefficients=tuple(float(c) for c in coefficients),
                 range_um=(float(range_um[0]), float(range_um[1])), n_is_absolute=n_is_absolute,
                 source="the scene's materials block")
    _check_arity(m)
    digest = hashlib.sha256(repr((m.formula, m.coefficients, m.range_um, m.n_is_absolute)).encode()).hexdigest()[:8]
    internal = f"{name} [scene {digest}]"
    _SCENE[internal] = Material(**{**m.__dict__, "name": internal})
    return internal


def known_materials() -> list[str]:
    return sorted(_database()[0], key=str.upper) + list(_UNITY)


def resolve(material: str) -> str:
    """The canonical name of a material given by name or alias; KeyError naming the closest known names if none."""
    if material in _SCENE:
        return material
    key = _key(material)
    lookup = _database()[1]
    if key in lookup:
        return lookup[key]
    raise KeyError(unknown_message(material))


def unknown_message(material: str) -> str:
    table, lookup = _database()
    close = difflib.get_close_matches(_key(material), list(lookup), n=4, cutoff=0.6)
    names = list(dict.fromkeys(lookup[k] for k in close))
    hint = f"Did you mean {', '.join(names)}? " if names else ""
    return (f"unknown material {material!r}. {hint}Give a number for a constant index, or one of the "
            f"{len(table)} known materials: {', '.join(known_materials())}")


def _number(material) -> bool:
    """A constant index given as a number (bool is an int in Python, but not an index)."""
    if isinstance(material, bool):
        raise TypeError(f"a material is a name or a refractive index, not {material!r}")
    return isinstance(material, (int, float))


def is_known(material: str | float | int) -> bool:
    if isinstance(material, bool):
        return False
    if isinstance(material, (int, float)):
        return material > 0
    return isinstance(material, str) and (material in _SCENE or _key(material) in _database()[1])


def record(name: str) -> Material | None:
    """The record of a named material (None for air and vacuum)."""
    canonical = resolve(name)
    return _SCENE.get(canonical) or _database()[0].get(canonical)


def valid_range_um(material: str | float | int) -> tuple[float, float] | None:
    """Wavelengths (um) the material's formula holds for; None when any wavelength will do (a number, air)."""
    if _number(material):
        return None
    m = record(cast(str, material))  # _number refused every non-name
    return None if m is None else m.range_um


def refractive_index(material: str | float | int, wavelength_um: float | np.ndarray) -> np.ndarray:
    """Index of `material` at each wavelength. A number means a constant index. The wavelength range is not checked
    here: scene.py refuses a scene that needs a material outside its `range_um`."""
    wavelength_um = np.asarray(wavelength_um, dtype=np.float64)
    if _number(material):
        return np.full_like(wavelength_um, float(material))
    m = record(cast(str, material))  # _number refused every non-name
    if m is None:
        return np.ones_like(wavelength_um)
    return _evaluate(m.formula, m.coefficients, wavelength_um)


def _evaluate(formula: int, c: tuple[float, ...], w: np.ndarray) -> np.ndarray:
    """The refractiveindex.info dispersion formulas 1-9 (database/doc/Dispersion formulas.pdf), w in um."""
    if formula in (1, 2):  # Sellmeier; formula 1 gives the resonances as wavelengths, 2 as their squares
        w2 = w * w
        n2 = np.ones_like(w2)
        if c[0]:
            n2 = n2 + c[0]
        for i in range(1, len(c), 2):
            ci = c[i + 1] ** 2 if formula == 1 else c[i + 1]
            n2 = n2 + c[i] * w2 / (w2 - ci)
        return np.sqrt(n2)
    if formula in (3, 5):  # polynomial in n^2 (3) or Cauchy in n (5)
        v = np.full_like(w, c[0])
        for i in range(1, len(c), 2):
            v = v + c[i] * w ** c[i + 1]
        return np.sqrt(v) if formula == 3 else v
    if formula == 4:
        w2 = w * w
        v = (c[0] + c[1] * w ** c[2] / (w2 - c[3] ** c[4]) + c[5] * w ** c[6] / (w2 - c[7] ** c[8]))
        for i in range(9, len(c), 2):
            v = v + c[i] * w ** c[i + 1]
        return np.sqrt(v)
    if formula == 6:  # gases
        v = np.full_like(w, 1 + c[0])
        for i in range(1, len(c), 2):
            v = v + c[i] / (c[i + 1] - w ** -2)
        return v
    if formula == 7:  # Herzberger
        r = 1 / (w * w - 0.028)
        v = c[0] + c[1] * r + c[2] * r * r
        for i in range(3, len(c)):
            v = v + c[i] * w ** (2 * (i - 2))
        return v
    if formula == 8:  # Retro
        v = c[0] + c[1] * w * w / (w * w - c[2]) + c[3] * w * w
        return np.sqrt((1 + 2 * v) / (1 - v))
    if formula == 9:  # Exotic
        v = c[0] + c[1] / (w * w - c[2]) + c[3] * (w - c[4]) / ((w - c[4]) ** 2 + c[5])
        return np.sqrt(v)
    raise ValueError(f"unknown dispersion formula {formula}")
