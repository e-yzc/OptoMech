"""First series mirrors, splitters, filters, gratings and combiners."""

from __future__ import annotations

import random
from typing import Any

from .generic_base import SEED, _part

# ---------------------------------------------------------------- flat optics


# code: (band, reflectance, name, price for 25.4 mm)
_MIRRORS = {"AL": ([400, 10000], 0.90, "protected aluminium, Ravg > 90% 400 nm - 10 um", 31.0),
            "AG": ([450, 20000], 0.97, "protected silver, Ravg > 97% 450 nm - 2 um", 54.0),
            "DV": ([420, 700], 0.995, "broadband dielectric 420-700 nm, Ravg > 99.5%", 82.0),
            "DN": ([700, 1100], 0.995, "broadband dielectric 700-1100 nm, Ravg > 99.5%", 82.0)}
_BANDS = {"V": [400, 700], "N": [700, 1100]}
# R:T code: (reflectance, transmittance) as power fractions, the rest lost in the coating
_SPLITS = {"50": (0.48, 0.48), "30": (0.29, 0.67), "10": (0.10, 0.88)}


def _flats(seed: int) -> list[dict]:
    out = []
    for diameter in (25.4, 12.7):
        for code, (band, reflectance, coating, price) in _MIRRORS.items():
            out.append(_part(seed, f"GM{int(diameter)}-{code}", "mirror",
                f"{coating.split(',')[0].capitalize()} mirror, {diameter:g} mm diameter"
                + (f", {band[0]}-{band[1]} nm" if code.startswith("D") else ""),
                optical={"wavelength_range_nm": list(band), "coating": coating, "reflectance": reflectance,
                         "clear_aperture": round(0.9 * diameter, 2)},
                mechanical={"diameter": diameter, "thickness": 6.0},
                price=price * (1.0 if diameter > 20 else 0.75),
                note="Reflectance is the lower bound over the band."))
    for split, band_code, plate in [("50", "V", False), ("50", "N", False), ("30", "V", False), ("30", "N", False),
                                    ("50", "V", True), ("50", "N", True), ("10", "N", True)]:
        (reflectance, transmittance), band = _SPLITS[split], _BANDS[band_code]
        ratio = f"{split}:{100 - int(split)} (R:T)"
        record: dict[str, Any] = _part(seed, f"GB{'P' if plate else 'C'}25-{split}{band_code}", "beamsplitter",
            (f"{ratio} plate beamsplitter, 25.4 mm diameter, UV fused silica" if plate else
             f"{ratio} non-polarizing beamsplitter cube, 25.4 mm") + f", {band[0]}-{band[1]} nm",
            optical={"wavelength_range_nm": list(band), "coating": f"{ratio}, {band[0]}-{band[1]} nm",
                     "reflectance": reflectance, "transmittance": transmittance},
            mechanical={"diameter": 25.4, "thickness": 5.0} if plate else {"diameter": 25.4, "cube_side": 25.4},
            price=(128.0 if plate else 236.0) * (1.0 if split == "50" else 1.08),
            note="Split as power fractions at 45 degrees, unpolarized; the engine models a cube as a "
                 "single ideal splitting plane." if not plate else
                 "Split as power fractions at 45 degrees, unpolarized; the coated face is the front.")
        if plate:
            record["optical"]["clear_aperture"] = 22.86
        out.append(record)
    # Long-pass dichroic plates (reflect below the edge, pass above it, at 45 degrees) and long-pass filters, one
    # each per band, as edges in wavelength (SCENE.md): the dichroic's edge sits below the filter's, as in a
    # fluorescence path where the filter cleans up what the dichroic lets through.
    for band_code, (dichroic_edge, filter_edge) in _LONGPASS.items():
        band = _BANDS[band_code]
        out.append(_part(seed, f"GDM25-{dichroic_edge}{band_code}", "beamsplitter",
            f"Long-pass dichroic mirror, {dichroic_edge} nm edge, 25.4 mm diameter, UV fused silica",
            optical={"wavelength_range_nm": list(band),
                     "coating": f"long-pass dichroic, reflects {band[0]}-{dichroic_edge - 15} nm, passes "
                                f"{dichroic_edge + 15}-{band[1]} nm",
                     "reflectance": {"edge_nm": dichroic_edge, "below": 0.95, "above": 0.04, "width_nm": 16,
                                     "n_eff": _N_EFF, "aoi_deg": 45},
                     "transmittance": {"edge_nm": dichroic_edge, "below": 0.03, "above": 0.93, "width_nm": 16,
                                       "n_eff": _N_EFF, "aoi_deg": 45},
                     "clear_aperture": 22.86},
            mechanical={"diameter": 25.4, "thickness": 1.0},
            price=214.0,
            note="Reflectance and transmittance at 45 degrees, unpolarized, as an edge at the 50% "
                 "point with a linear 16 nm transition; the coated face is the front. The edge moves "
                 "with the angle of incidence as a coating of effective index 2.0 does."))
        out.append(_part(seed, f"GLP25-{filter_edge}{band_code}", "filter",
            f"Long-pass filter, {filter_edge} nm cut-on, 25.4 mm diameter, OD 5 below",
            optical={"wavelength_range_nm": list(band), "coating": f"long-pass, cut-on {filter_edge} nm",
                     "transmittance": {"edge_nm": filter_edge, "below": 1.0e-5, "above": 0.92, "width_nm": 10,
                                       "n_eff": _N_EFF, "aoi_deg": 0},
                     "clear_aperture": 21.0},
            mechanical={"diameter": 25.4, "thickness": 3.0},
            price=118.0,
            note="Transmittance at normal incidence as an edge at the 50% point with a linear 10 nm "
                 "transition; what it does not pass it absorbs. The edge moves to shorter wavelengths "
                 "when the filter is tilted, as a coating of effective index 2.0 does."))
    return out


# The effective index of the dichroics' and filters' coatings: how far their edges move with the angle of incidence
# (scene.Spectrum; a hard oxide stack, as scene.N_EFF_DEFAULT).
_N_EFF = 2.0
# band code: (edge of the long-pass dichroic, cut-on of the long-pass filter), nm
_LONGPASS = {"V": (585, 597), "N": (865, 885)}
# band code: (groove densities in lines/mm, blaze wavelength in nm)
_GRATINGS = {"V": ((600, 1200), 500), "N": ((300, 600), 1000)}


def _gratings(seed: int) -> list[dict]:
    """Ruled reflection gratings, 25.4 mm round (they sit in the mirror mounts), two groove densities per band, with
    the efficiency of their first orders (1 and -1) as a band in wavelength."""
    out = []
    for band_code, (densities, blaze) in _GRATINGS.items():
        band = _BANDS[band_code]
        for lines in densities:
            out.append(_part(seed, f"GGR25-{lines}{band_code}", "grating",
                f"Ruled reflection grating, {lines} lines/mm, blazed for {blaze} nm, 25.4 mm diameter",
                optical={"wavelength_range_nm": list(band), "coating": "protected aluminium",
                         "lines_per_mm": lines, "reflects": True,
                         "efficiency": {"band_nm": list(band), "inside": 0.7, "outside": 0.25, "width_nm": 60},
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 6.0},
                price=150.0 + 0.05 * lines,
                note="Efficiency is the absolute efficiency of order 1 (or -1), unpolarized, as a band "
                     "with a linear 60 nm transition at each end; the grooves run along the part's y."))
    return out


# ---------------------------------------------------------------- laser-combining dichroics

# The edges of the laser-combining dichroics: a ladder across the visible band, each rung moved by up to
# COMBINER_JITTER_NM by the seed (so no edge is a catalog's familiar one). At every edge there is a long-pass plate
# (reflects below the edge, passes above it) and a short-pass plate (the other way round), both at 45 degrees.
COMBINER_LADDER_NM = (428, 455, 482, 508, 535, 561, 588, 615, 642, 668)
COMBINER_JITTER_NM = 4
COMBINER_WIDTH_NM = 8  # the transition: steep, as laser-combining dichroics are (a fluorescence dichroic's is wider)
COMBINER_BAND = [400, 700]
# (reflectance, transmittance) on the side the plate reflects, then on the side it passes
COMBINER_SHARES = {"reflect": (0.97, 0.02), "pass": (0.01, 0.95)}
COMBINER_PRICE = {"L": 168.0, "S": 186.0}  # a short-pass coating costs a little more, as in a real catalog


def combiner_edges(seed: int = SEED) -> list[int]:
    """The edges (nm) of the laser-combining dichroics: COMBINER_LADDER_NM, each moved by up to COMBINER_JITTER_NM."""
    rng = random.Random(f"combiners {seed}")
    return [r + rng.randint(-COMBINER_JITTER_NM, COMBINER_JITTER_NM) for r in COMBINER_LADDER_NM]


def _combiners(seed: int) -> list[dict]:
    """Laser-combining dichroic plates, 25.4 mm round and 1 mm thick, a long-pass (GDL25) and a short-pass (GDS25) at
    every edge of combiner_edges(seed); and the thin kinematic mount that holds a plate a beam passes through at
    45 degrees (GKM-25T: the 20 mm deep mirror mount leaves only 2.5 mm of its opening to such a beam)."""
    out = []
    (r_on, t_on), (r_off, t_off) = COMBINER_SHARES["reflect"], COMBINER_SHARES["pass"]
    for edge in combiner_edges(seed):
        for code, name in (("L", "long-pass"), ("S", "short-pass")):
            low, high = ((r_on, r_off), (t_on, t_off)) if code == "L" else ((r_off, r_on), (t_off, t_on))
            reflects = f"{COMBINER_BAND[0]}-{edge - COMBINER_WIDTH_NM // 2}" if code == "L" else \
                f"{edge + COMBINER_WIDTH_NM // 2}-{COMBINER_BAND[1]}"
            passes = f"{edge + COMBINER_WIDTH_NM // 2}-{COMBINER_BAND[1]}" if code == "L" else \
                f"{COMBINER_BAND[0]}-{edge - COMBINER_WIDTH_NM // 2}"
            out.append(_part(seed, f"GD{code}25-{edge}", "beamsplitter",
                f"Laser-combining {name} dichroic, {edge} nm edge, 25.4 mm diameter, 1 mm thick, "
                f"reflects {reflects} nm, passes {passes} nm at 45 degrees",
                optical={"wavelength_range_nm": list(COMBINER_BAND),
                         "coating": f"{name} dichroic, reflects {reflects} nm, passes {passes} nm",
                         "reflectance": {"edge_nm": edge, "below": low[0], "above": low[1],
                                         "width_nm": COMBINER_WIDTH_NM, "n_eff": _N_EFF, "aoi_deg": 45},
                         "transmittance": {"edge_nm": edge, "below": high[0], "above": high[1],
                                           "width_nm": COMBINER_WIDTH_NM, "n_eff": _N_EFF, "aoi_deg": 45},
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 1.0},
                price=COMBINER_PRICE[code],
                note="Reflectance and transmittance at 45 degrees, unpolarized, as an edge at the 50% point "
                     f"with a linear {COMBINER_WIDTH_NM} nm transition; the coated face is the front. The "
                     "edge moves with the angle of incidence as a coating of effective index 2.0 does."))
    out.append(_part(seed, "GKM-25T", "mount",
        "Thin kinematic mount for 25.4 mm plates up to 3 mm thick (dichroics, plate "
        "beamsplitters), open back, two adjusters",
        mechanical={"optic_diameter": 25.4, "axis_height": 24.0, "width": 46.0, "thickness": 10.0,
                    "seat_depth": 3.0, "post_offset": 10.0, "adjust_range_deg": 3.5,
                    "front_plate_thickness": 4.0, "gimbal_clearance_mm": 3.2,
                    "clear_aperture": 23.0, "max_optic_thickness": 3.0},
        price=47.5,
        note="Adjusters give +/-3.5 degrees; their knobs are not modelled. 10 mm deep, so a beam "
             "that passes through the plate at 45 degrees keeps about 9 mm of the opening."))
    return out


_BANDS2 = {**_BANDS, "W": [400, 1100], "I": [1000, 1600]}
