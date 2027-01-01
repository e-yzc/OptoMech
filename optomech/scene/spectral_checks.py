"""Check dispersion, spectra and mode fields against scene wavelengths."""

from __future__ import annotations

import math

import numpy as np

from ..parts import catalog, materials
from .model import Element, Source
from .spectra import Spectrum
from .values import SceneError

# A scene's own material (_scene_materials): its index is sampled at this many wavelengths evenly over its range_nm,
# both ends included, and must be finite and at least MATERIAL_INDEX_MIN at each. The tracer takes every medium for a
# transparent dielectric (no absorption, no plasma): at least the vacuum's 1. The built-in materials all hold this
# (the lowest, LiF, 1.02 near 11 um).
MATERIAL_SAMPLES = 2001
MATERIAL_INDEX_MIN = 1.0


def _check_dispersion_ranges(sources: list[Source], elements: list[Element]) -> None:
    """Every glass must have dispersion data at every source wavelength: its formula is not extrapolated. A source's
    medium, at its own wavelength."""
    for src in sources:
        band = None if src.medium is None else materials.valid_range_um(src.medium)
        if band is not None and not band[0] <= src.wavelength_nm / 1000 <= band[1]:
            raise SceneError(f"source '{src.name}': its medium {src.medium!r} has dispersion data for "
                             f"{band[0] * 1000:g}-{band[1] * 1000:g} nm only, and the source is at "
                             f"{src.wavelength_nm:g} nm")
    for el in elements:
        mats = dict.fromkeys([m for s in el.surfaces if s.kind == "refract"
                              for m in (s.material_before, s.material_after) if isinstance(m, str)]
                             + [s.blaze_material for s in el.surfaces if isinstance(s.blaze_material, str)])
        for mat in mats:
            band = materials.valid_range_um(mat)
            if band is None:
                continue
            for src in sources:
                if not band[0] <= src.wavelength_nm / 1000 <= band[1]:
                    raise SceneError(
                        f"element '{el.name}': material {mat!r} has dispersion data for {band[0] * 1000:g}-"
                        f"{band[1] * 1000:g} nm only, and source '{src.name}' is at {src.wavelength_nm:g} nm. "
                        "Use a material made for that wavelength, or give the index as a number")


def _check_indices(sources: list[Source], elements: list[Element]) -> None:
    """Every index the tracer computes (a source's medium, every refracting material and blaze material of the
    elements: catalog glass, a scene's own material or a number) must be finite and at least MATERIAL_INDEX_MIN at
    every source wavelength that meets it. _scene_materials samples a scene's own material over its range, which can
    step over a pole of its formula; a source sitting on that pole is caught here. After _check_dispersion_ranges, so
    every wavelength is within its material's band."""
    def check(mat, src: Source, who: str) -> None:
        with np.errstate(all="ignore"):
            n = float(np.asarray(materials.refractive_index(mat, src.wavelength_nm / 1000), dtype=float))
        if math.isfinite(n) and n >= MATERIAL_INDEX_MIN:
            return
        if not isinstance(mat, str):
            raise SceneError(f"{who}: the constant index {n:g} is below {MATERIAL_INDEX_MIN:g} (source '{src.name}', "
                             f"{src.wavelength_nm:g} nm); the tracer takes every medium for a transparent dielectric, "
                             f"with an index of at least {MATERIAL_INDEX_MIN:g}")
        name = mat.split(" [scene ")[0]  # a scene's own material by the name the scene gives it
        hint = ("its formula has a pole there" if not math.isfinite(n) else
                f"the index must be at least {MATERIAL_INDEX_MIN:g} (a transparent medium, which the tracer takes it for)")
        raise SceneError(f"{who}: material '{name}' has an index of {n:.6g} at {src.wavelength_nm:g} nm, the "
                         f"wavelength of source '{src.name}': {hint}. Check its coefficients (for wavelengths in um) "
                         "and formula, move the source's wavelength, or use another material")

    for src in sources:
        if src.medium is not None:
            check(src.medium, src, f"source '{src.name}': 'medium'")
    for el in elements:
        mats = dict.fromkeys([m for s in el.surfaces if s.kind == "refract"
                              for m in (s.material_before, s.material_after)]
                             + [s.blaze_material for s in el.surfaces if s.blaze_material is not None])
        for mat in mats:
            for src in sources:
                check(mat, src, f"element '{el.name}'")


def _check_mode_fields(sources: list[Source], elements: list[Element]) -> None:
    """A fibre's mode field diameter is known only in its band (a catalog fibre: where it is single-mode; a table:
    its span), and every source must lie in it: below a fibre's cutoff it is not single-mode, and nothing is
    extrapolated."""
    for el in elements:
        mode_field = el.mode_field
        band = mode_field.band_nm if mode_field is not None else None
        if mode_field is None or band is None:
            continue
        for src in sources:
            if band[0] <= src.wavelength_nm <= band[1]:
                continue
            part = mode_field.fiber
            if part is None:
                raise SceneError(
                    f"element '{el.name}': its 'mode_field_diameter' table covers {band[0]:g}-{band[1]:g} nm only, "
                    f"and source '{src.name}' is at {src.wavelength_nm:g} nm. Extend the table to that wavelength "
                    "(it is never extrapolated)")
            vendor = catalog.load_part(part)["vendor"]
            fits = [r["part_number"] for r in catalog.list_parts(catalog.FIBER_KIND, vendor)
                    if r["optical"]["wavelength_range_nm"][0] <= src.wavelength_nm
                    <= r["optical"]["wavelength_range_nm"][1]]
            raise SceneError(
                f"element '{el.name}': fibre '{part}' is single-mode and specified from {band[0]:g} to {band[1]:g} nm "
                f"only (below its band, past the cutoff, it guides more than one mode), and source '{src.name}' is at "
                f"{src.wavelength_nm:g} nm. Choose a fibre whose band holds every source"
                + (f" ({vendor} fibres that hold this one: {', '.join(sorted(fits))})" if fits else "")
                + ", or change the source's wavelength")


def _check_spectra(sources: list[Source], elements: list[Element]) -> None:
    """A reflectance, transmittance or efficiency given as a table must cover every source wavelength: it is not
    extrapolated."""
    for el in elements:
        for s in el.surfaces:
            if s.film is not None:
                for src in sources:
                    if src.wavelength_nm not in s.film.wavelengths:
                        raise SceneError(f"element '{el.name}': add {src.wavelength_nm:g} nm for '{src.name}' "
                                         "to the tmm table. Wavelengths must match exactly")
            sfx = ".s" if s.sp_coated else ""
            fractions = [("reflectance" + sfx, s.reflectance), ("transmittance" + sfx, s.transmittance)]
            fractions += [("reflectance.p", s.reflectance_p), ("transmittance.p", s.transmittance_p)]
            fractions += [(f"orders[{j}].efficiency" if len(s.efficiencies) > 2 else
                           ("efficiency", "second_order.efficiency")[j], e) for j, e in enumerate(s.efficiencies)]
            for key, x in fractions:
                band = x.band_nm if isinstance(x, Spectrum) else None
                if band is None:
                    continue
                for src in sources:
                    if not band[0] <= src.wavelength_nm <= band[1]:
                        if el.type == "filter" and key.startswith("reflectance"):
                            # a reflecting filter's reflectance is what its table does not pass
                            key = key.replace("reflectance", "transmittance")
                        raise SceneError(
                            f"element '{el.name}': its '{key}' table covers {band[0]:g}-{band[1]:g} nm only, and "
                            f"source '{src.name}' is at {src.wavelength_nm:g} nm. Extend the table to that wavelength "
                            "(it is never extrapolated), or use an edge or band form, which hold at every wavelength")
