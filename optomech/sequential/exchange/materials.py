"""Resolve optical database selectors to reproducible local dispersion records."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from ...parts import materials
from ...scene.values import SceneError

if TYPE_CHECKING:
    from .model import System

_LEGACY = {"F5", "LF5", "SF1", "SF4", "SF15"}


def _selector(name: str) -> tuple[str, str | None, str | None]:
    record = materials.record(name)
    if record and "data-nk/glass/" in record.source:
        catalog, filename = record.source.split("/")[-2:]
        return filename.removesuffix(".yml"), catalog, None
    if record and "data-nk/main/CaF2/" in record.source:
        return "CaF2", "CaF2", record.source.split("/")[-1].removesuffix(".yml")
    return name, None, None


def glass_catalog(name: str) -> str | None:
    """Only direct glass/<catalog>/<glass>.yml entries identify a vendor catalog."""
    record = materials.record(name) if materials.is_known(name) else None
    if record:
        path = record.source.partition("data-nk/glass/")[2].split("/")
        if len(path) == 2:
            return path[0]
    return None


def vendor_glass(name: str) -> str:
    """Use the canonical glass token, stripping a local catalog prefix exactly once."""
    catalog = glass_catalog(name)
    return materials.resolve(name).removeprefix(catalog.upper() + "-") if catalog else name


@cache
def _glass_catalogs() -> dict[str, dict[str, str]]:
    """Map a vendor glass name to the local record for each supported catalog."""
    result: dict[str, dict[str, str]] = {}
    for name in materials.known_materials():
        catalog = glass_catalog(name)
        if catalog:
            result.setdefault(vendor_glass(name).upper(), {})[catalog.upper()] = name
    return result


def zemax_glass(name: str, catalogs: list[str]) -> str:
    """A global GCAT list cannot disambiguate two models with the same GLAS token."""
    base = vendor_glass(name)
    choices = _glass_catalogs().get(base.upper())
    if not choices:
        return name
    matches = {model for key, model in choices.items() if not catalogs or key in catalogs}
    if base.upper() != name.upper():
        matches.intersection_update({materials.resolve(name)})
    if len(matches) != 1:
        problem = "ambiguous" if matches else "unavailable"
        raise SceneError(f"{problem} glass {name} in Zemax catalogs {catalogs}")
    return matches.pop()


def export_material(name: str) -> dict:
    base, catalog, reference = _selector(name) if materials.is_known(name) else (name, None, None)
    return dict(type="Material", name=base, catalog=catalog, reference=reference, match_policy="strict")


def import_material(medium: dict, override: str | None, warnings: list[str]) -> str:
    name = medium["name"]
    if not isinstance(name, str):
        raise SceneError("expected a material name")
    catalog = (medium.get("catalog") or "").casefold()
    reference = (medium.get("reference") or "").casefold()
    if override is not None:
        if not isinstance(override, str) or not materials.is_known(override) or not materials.record(override):
            raise SceneError(f"unknown dispersion override {override!r} for {name}")
        return materials.resolve(override)
    key = name.upper()
    model = name
    strict = medium.get("match_policy") == "strict" or medium.get("robust_search") is False
    if strict and (key in _LEGACY or key == "CAF2") and not reference and (not catalog or key == "CAF2"):
        raise SceneError(f"ambiguous strict material {name}, supply a catalog, reference or material override")
    if key in _LEGACY:
        if not catalog and not reference:
            warnings.append(f"{name} has no catalog or reference. Using SCHOTT {key}.")
        if (catalog or reference) == "hikari":
            model = "HIKARI-" + key
    elif key == "CAF2":
        if not reference and not catalog:
            warnings.append("CaF2 has no reference. Using Malitson. Select CaF2-Daimon-20 for Daimon at 20 °C.")
        if reference:
            model = "CaF2-" + reference
    if not materials.is_known(model):
        raise SceneError(f"unknown glass {name} (catalog {catalog!r}, reference {reference!r})")
    base, vendor, ref = _selector(model)
    if catalog and catalog != (vendor or base).casefold():
        raise SceneError(f"unknown catalog {catalog!r} for {name}")
    if reference and reference not in {v.casefold() for v in (vendor, ref, base) if v}:
        raise SceneError(f"unknown reference {reference!r} for {name}")
    bounds = materials.valid_range_um(model)
    if bounds:
        low, high = medium.get("min_wavelength"), medium.get("max_wavelength")
        if (low is not None and low < bounds[0]) or (high is not None and high > bounds[1]):
            raise SceneError(f"{model} does not cover the requested wavelength range")
    return materials.resolve(model)


def dispersion_report(system: System) -> list[dict]:
    """Report each distinct named model once, with its surface indices."""
    records: dict[str, dict] = {}
    for i, face in enumerate(system.surfaces):
        name = face.material
        if not isinstance(name, str) or not materials.is_known(name):
            continue
        record = materials.record(name)
        if record is None:
            continue
        if record.name not in records:
            records[record.name] = dict(
                model=record.name, source=record.source, reference=record.reference,
                formula=record.formula, range_um=list(record.range_um), n_is_absolute=record.n_is_absolute,
                indices=[face.index(w) for w in system.wavelengths_nm], surfaces=[],
            )
        records[record.name]["surfaces"].append(i)
    return list(records.values())
