"""Parabolic mirrors and second series mirrors and splitters."""

from __future__ import annotations

import math
import random

from .generic_base import SEED, VERSION, _part, tooling
from .generic_coatings import _PBS_PRICE, _sp_band, _sp_coated
from .generic_flats import _BANDS, _BANDS2, _MIRRORS, _N_EFF, _SPLITS, COMBINER_PRICE, COMBINER_SHARES
from .generic_lenses import SIZE_PRICE

# ---------------------------------------------------------------- parabolic mirrors


# diameter: (focal length ranges the seed draws one from each, substrate thickness behind the vertex, mount)
_PARABOLAS = {25.4: (((24.0, 40.0), (52.0, 85.0), (105.0, 170.0)), 6.0, "GKM-25"),
              50.8: (((48.0, 80.0), (104.0, 170.0), (210.0, 340.0)), 10.0, "GKM-50")}


def _parabolas(seed: int) -> list[dict]:
    """On-axis concave parabolic mirrors (conic -1: no spherical aberration for light along the axis), 25.4 and 50.8
    mm across, at three seeded focal lengths each, in the coatings of the flat mirrors (_MIRRORS); and a kinematic
    mount for the 50.8 mm ones (GKM-50). The vertex radius is 2 f, to 0.1 mm; `nominal.efl` is f."""
    rng, out = random.Random(f"parabolas {seed}"), []
    for diameter, (ranges, thick, _) in _PARABOLAS.items():
        for lo, hi in ranges:
            radius = round(2 * rng.uniform(lo, hi), 1)
            f = radius / 2
            for code, (band, reflectance, coating, price) in _MIRRORS.items():
                out.append(_part(seed, f"GPM{int(diameter)}-{round(f):03d}-{code}", "mirror",
                    f"{coating.split(',')[0].capitalize()} concave parabolic mirror, on axis, "
                    f"f = {f:g} mm, {diameter:g} mm diameter",
                    nominal={"efl": f},
                    optical={"wavelength_range_nm": list(band), "coating": coating, "reflectance": reflectance,
                             "radius": radius, "conic": -1.0, "clear_aperture": round(0.9 * diameter, 2)},
                    mechanical={"diameter": diameter, "thickness": thick},
                    price=price * 3.5 * (1.0 if diameter < 40 else 2.6),
                    note="A paraboloid of vertex radius 2 f: collimated light along its axis meets at f "
                         "from the vertex. Reflectance is the lower bound over the band; the substrate "
                         "is `thickness` behind the vertex."))
    out.append(_part(seed, "GKM-50", "mount",
        "Kinematic mirror mount for 50.8 mm optics, two adjusters",
        mechanical={"optic_diameter": 50.8, "axis_height": 33.0, "width": 72.0, "thickness": 24.0,
                    "seat_depth": 10.5, "post_offset": 17.0, "adjust_range_deg": 3.5,
                    "front_plate_thickness": 10.0, "gimbal_clearance_mm": 4.5,
                    "clear_aperture": 48.0, "max_optic_thickness": 10.5},
        price=68.0,
        note="Adjusters give +/-3.5 degrees; their knobs are not modelled. The lowest beam height "
             "it reaches on the generic posts is 72 mm."))
    return out


# ---------------------------------------------------------------- second series: mirrors


# code: (band, reflectance, name, price for 25.4 mm): the flat mirrors' coatings the first series has not
_MIRRORS2 = {"AU": ([800, 20000], 0.96, "protected gold, Ravg > 96% 800 nm - 20 um", 68.0),
             "UV": ([250, 700], 0.85, "UV-enhanced aluminium, Ravg > 85% 250-700 nm", 44.0),
             "DT": ([1000, 1700], 0.995, "broadband dielectric 1000-1700 nm, Ravg > 99.5%", 92.0)}
MIRROR_THICKNESS = {12.7: 6.0, 25.4: 6.0, 50.8: 9.5}
MIRROR_SIZE_PRICE = {12.7: 0.75, 25.4: 1.0, 50.8: 2.6}
# The laser lines the line optics are made for: a ladder of common lasers' lines over 350-1600 nm, each moved by up
# to LASER_LINE_JITTER_NM by the seed (laser_lines()), so that a part made for a line still holds the laser's own
# (a 10 nm band-pass filter passes it). A line mirror reflects across 0.92 to 1.08 x its line at 45 degrees, so its
# line at any angle to 45 degrees.
LASER_LINE_LADDER_NM = (355, 405, 450, 488, 532, 590, 633, 690, 780, 850, 980, 1064, 1550)
LASER_LINE_JITTER_NM = 3


def laser_lines(seed: int = SEED) -> list[int]:
    """The lines (nm) of the generated laser-line optics: LASER_LINE_LADDER_NM, each moved by LASER_LINE_JITTER_NM."""
    rng = random.Random(f"laser lines {seed}")
    return [c + rng.randint(-LASER_LINE_JITTER_NM, LASER_LINE_JITTER_NM) for c in LASER_LINE_LADDER_NM]


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


def _mirrors2(seed: int) -> list[dict]:
    """Flat mirrors of 50.8 mm in the first series' coatings, and of every size in gold, UV-enhanced aluminium and a
    1000-1700 nm dielectric (GM); laser-line dielectric mirrors (GML, 25.4 mm at every line, 12.7 mm at every
    second); and concave spherical mirrors (GMC) of focal length f on rungs of the tooling list (radius 2 f), the
    50.8 mm ones in GKM-50."""
    v, out = VERSION, []
    flats = [(50.8, code, spec) for code, spec in _MIRRORS.items()]
    flats += [(d, code, spec) for d in (12.7, 25.4, 50.8) for code, spec in _MIRRORS2.items()]
    for diameter, code, (band, reflectance, coating, price) in flats:
        out.append(_part(seed, f"GM{int(diameter)}-{code}", "mirror",
            f"{_cap(coating.split(',')[0])} mirror, {diameter:g} mm diameter"
            + (f", {band[0]}-{band[1]} nm" if code.startswith("D") else ""),
            optical={"wavelength_range_nm": list(band), "coating": coating, "reflectance": reflectance,
                     "clear_aperture": round(0.9 * diameter, 2)},
            mechanical={"diameter": diameter, "thickness": MIRROR_THICKNESS[diameter]},
            price=price * MIRROR_SIZE_PRICE[diameter],
            note="Reflectance is the lower bound over the band.", version=v))
    for k, line in enumerate(laser_lines(seed)):
        lo, hi = round(0.92 * line, 1), round(1.08 * line, 1)
        spec = [math.ceil(0.985 * line), math.floor(1.08 * line)]  # held at every angle from 0 to 45 degrees
        for diameter in (25.4, 12.7) if k % 2 == 0 else (25.4,):
            out.append(_part(seed, f"GML{int(diameter)}-{line}", "mirror",
                f"Laser-line dielectric mirror, {line} nm, R > 99.8% at 0 to 45 degrees, {diameter:g} mm diameter",
                optical={"wavelength_range_nm": spec, "coating": f"laser-line dielectric, {line} nm",
                         "reflectance": {"band_nm": [lo, hi], "inside": 0.998, "outside": 0.3,
                                         "width_nm": round(0.02 * line, 1), "n_eff": _N_EFF, "aoi_deg": 45},
                         "clear_aperture": round(0.9 * diameter, 2)},
                mechanical={"diameter": diameter, "thickness": MIRROR_THICKNESS[diameter]},
                price=(58.0 + 0.02 * line) * MIRROR_SIZE_PRICE[diameter],
                note=f"Reflectance at 45 degrees, unpolarized, as a band from {lo:g} to {hi:g} nm (50% points) with "
                     f"a linear {round(0.02 * line, 1):g} nm transition at each edge, 30% outside it; the band moves "
                     "to longer wavelengths toward normal incidence as a coating of effective index 2.0 does, so "
                     f"{spec[0]}-{spec[1]} nm is held at every angle to 45 degrees.", version=v))
    tools = tooling(seed)
    for diameter, focal, coats in ((25.4, [r for r in tools if r >= 25][::2], ("AG", "DV", "DN")),
                                   (50.8, [r for r in tools if r >= 50][::2], ("AG", "DV")),
                                   (12.7, [r for r in tools if 15 <= r <= 80][::2], ("AG",))):
        for f in focal:
            for code in coats:
                band, reflectance, coating, price = _MIRRORS[code]
                out.append(_part(seed, f"GMC{int(diameter)}-{round(f):03d}-{code}", "mirror",
                    f"{_cap(coating.split(',')[0])} concave mirror, spherical, f = {f:g} mm, {diameter:g} mm diameter",
                    nominal={"efl": f},
                    optical={"wavelength_range_nm": list(band), "coating": coating, "reflectance": reflectance,
                             "radius": round(2 * f, 2), "clear_aperture": round(0.9 * diameter, 2)},
                    mechanical={"diameter": diameter, "thickness": MIRROR_THICKNESS[diameter]},
                    price=price * 1.8 * MIRROR_SIZE_PRICE[diameter],
                    note=f"A sphere of radius 2 f, f on the {f:g} mm rung of the seeded tooling list: paraxial "
                         "light along its axis meets at f from the vertex, the marginal light a little nearer "
                         "(spherical aberration; a parabolic mirror, GPM, has none on axis). Reflectance is the "
                         "lower bound over the band; the substrate is `thickness` behind the vertex.", version=v))
    return out


# ---------------------------------------------------------------- second series: beamsplitters and dichroics


# R:T code: (reflectance, transmittance), as _SPLITS
_SPLITS2 = {**_SPLITS, "70": (0.67, 0.29), "90": (0.88, 0.10), "01": (0.01, 0.98)}
_CUBES2 = ((25.4, "10", "V"), (25.4, "10", "N"), (25.4, "70", "V"), (25.4, "70", "N"), (25.4, "90", "V"),
           (25.4, "90", "N"), (25.4, "50", "W"), (12.7, "50", "V"), (12.7, "50", "N"), (12.7, "30", "V"),
           (12.7, "30", "N"), (12.7, "50", "W"))
_PLATES2 = ((25.4, "10", "V"), (25.4, "30", "V"), (25.4, "30", "N"), (25.4, "70", "V"), (25.4, "70", "N"),
            (25.4, "01", "V"), (25.4, "01", "N"), (50.8, "50", "V"), (50.8, "50", "N"))
# the edges (nm) of the second series' fluorescence dichroics (16 nm) and of its near-infrared laser combiners (10 nm),
# each moved by up to 4 nm by the seed
DICHROIC2_LADDER_NM = {"V": (425, 470, 505, 550), "N": (735, 790, 950, 1000)}
NIR_COMBINER_LADDER_NM = (735, 785, 835, 885, 935, 985)
NIR_COMBINER_BAND = [700, 1100]


def _edge(edge: float, below: float, above: float, width: float, aoi: float) -> dict:
    return {"edge_nm": edge, "below": below, "above": above, "width_nm": width, "n_eff": _N_EFF, "aoi_deg": aoi}


def _splitters2(seed: int) -> list[dict]:
    """Non-polarizing cubes and plates at the split ratios and sizes the first series left out (with a 400-1100 nm
    broadband cube and a 1:99 beam sampler plate), hot and cold mirrors, fluorescence dichroics at more edges, laser
    combiners for 700-1100 nm, polarizing cubes for 1000-1600 nm and laser-line ones of high extinction, and
    thin-film polarizers at laser lines."""
    v, out, rng = VERSION, [], random.Random(f"splitters2 {seed}")
    for plate, specs in ((False, _CUBES2), (True, _PLATES2)):
        for diameter, split, band_code in specs:
            (reflectance, transmittance), band = _SPLITS2[split], _BANDS2[band_code]
            ratio = f"{int(split)}:{100 - int(split)} (R:T)"
            what = (f"{ratio} plate beamsplitter, {diameter:g} mm diameter, UV fused silica" if plate else
                    f"{ratio} non-polarizing beamsplitter cube, {diameter:g} mm")
            if split == "01":
                what = f"Beam sampler, {ratio}, {diameter:g} mm diameter, UV fused silica"
            factor = (1.0 if split == "50" else 1.08) * (1.25 if band_code == "W" else 1.0)
            record = _part(seed, f"GB{'P' if plate else 'C'}{int(diameter)}-{split}{band_code}", "beamsplitter",
                f"{what}, {band[0]}-{band[1]} nm",
                optical={"wavelength_range_nm": list(band), "coating": f"{ratio}, {band[0]}-{band[1]} nm",
                         "reflectance": reflectance, "transmittance": transmittance},
                mechanical={"diameter": diameter, "thickness": 5.0 if diameter < 40 else 8.0} if plate
                else {"diameter": diameter, "cube_side": diameter},
                price=(128.0 * SIZE_PRICE[diameter] if plate else 236.0 * (0.8 if diameter < 20 else 1.0)) * factor,
                note="Split as power fractions at 45 degrees, unpolarized; the coated face is the front." if plate
                else "Split as power fractions at 45 degrees, unpolarized; the engine models a cube as a single "
                     "ideal splitting plane.", version=v)
            if plate:
                record["optical"]["clear_aperture"] = round(0.9 * diameter, 2)
            out.append(record)
    for diameter in (25.4, 50.8):  # hot mirrors pass the visible and reflect the infrared; cold mirrors the reverse
        for name, code, low, high in (("Hot", "GHM", (0.05, 0.90), (0.95, 0.04)),
                                      ("Cold", "GCD", (0.95, 0.04), (0.05, 0.90))):
            out.append(_part(seed, f"{code}{int(diameter)}", "beamsplitter",
                f"{name} mirror, {diameter:g} mm diameter, at 45 degrees: "
                + ("passes 400-690 nm, reflects 750-1100 nm" if name == "Hot" else
                   "reflects 400-690 nm, passes 750-1100 nm"),
                optical={"wavelength_range_nm": [400, 1100],
                         "coating": f"{name.lower()} mirror, edge 720 nm at 45 degrees",
                         "reflectance": _edge(720, low[0], high[0], 30, 45),
                         "transmittance": _edge(720, low[1], high[1], 30, 45),
                         "clear_aperture": round(0.9 * diameter, 2)},
                mechanical={"diameter": diameter, "thickness": 3.2},
                price=98.0 * (2.4 if diameter > 40 else 1.0),
                note="Reflectance and transmittance at 45 degrees, unpolarized, as an edge at 720 nm (the 50% "
                     "point) with a linear 30 nm transition, moving with the angle of incidence as a coating of "
                     "effective index 2.0 does; the coated face is the front.", version=v))
    for band_code, ladder in DICHROIC2_LADDER_NM.items():
        band = _BANDS[band_code]
        for rung in ladder:
            edge = rung + rng.randint(-4, 4)
            out.append(_part(seed, f"GDM25-{edge}{band_code}", "beamsplitter",
                f"Long-pass dichroic mirror, {edge} nm edge, 25.4 mm diameter, UV fused silica",
                optical={"wavelength_range_nm": list(band),
                         "coating": f"long-pass dichroic, reflects {band[0]}-{edge - 15} nm, passes "
                                    f"{edge + 15}-{band[1]} nm",
                         "reflectance": _edge(edge, 0.95, 0.04, 16, 45),
                         "transmittance": _edge(edge, 0.03, 0.93, 16, 45),
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 1.0},
                price=214.0,
                note="Reflectance and transmittance at 45 degrees, unpolarized, as an edge at the 50% "
                     "point with a linear 16 nm transition; the coated face is the front. The edge moves "
                     "with the angle of incidence as a coating of effective index 2.0 does.", version=v))
    (r_on, t_on), (r_off, t_off) = COMBINER_SHARES["reflect"], COMBINER_SHARES["pass"]
    lo_band, hi_band = NIR_COMBINER_BAND
    for rung in NIR_COMBINER_LADDER_NM:
        edge = rung + rng.randint(-4, 4)
        for code, name in (("L", "long-pass"), ("S", "short-pass")):
            low, high = ((r_on, r_off), (t_on, t_off)) if code == "L" else ((r_off, r_on), (t_off, t_on))
            reflects = f"{lo_band}-{edge - 5}" if code == "L" else f"{edge + 5}-{hi_band}"
            passes = f"{edge + 5}-{hi_band}" if code == "L" else f"{lo_band}-{edge - 5}"
            out.append(_part(seed, f"GD{code}25-{edge}", "beamsplitter",
                f"Laser-combining {name} dichroic, {edge} nm edge, 25.4 mm diameter, 1 mm thick, "
                f"reflects {reflects} nm, passes {passes} nm at 45 degrees",
                optical={"wavelength_range_nm": list(NIR_COMBINER_BAND),
                         "coating": f"{name} dichroic, reflects {reflects} nm, passes {passes} nm",
                         "reflectance": _edge(edge, low[0], low[1], 10, 45),
                         "transmittance": _edge(edge, high[0], high[1], 10, 45),
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 1.0},
                price=COMBINER_PRICE[code] + 12.0,
                note="Reflectance and transmittance at 45 degrees, unpolarized, as an edge at the 50% point "
                     "with a linear 10 nm transition; the coated face is the front. The edge moves with the "
                     "angle of incidence as a coating of effective index 2.0 does.", version=v))
    band = _BANDS2["I"]
    for side in (25.4, 12.7):
        out.append(_part(seed, f"GPBS{int(side)}-I", "beamsplitter",
            f"Polarizing beamsplitter cube, {side:g} mm, {band[0]}-{band[1]} nm, Tp:Ts 1000:1, Rs:Rp 100:1",
            optical={"wavelength_range_nm": list(band),
                     "coating": f"polarizing, {band[0]}-{band[1]} nm: passes p, reflects s",
                     "polarizing": True, "extinction_ratio": 1000, "reflected_extinction_ratio": 100},
            mechanical={"diameter": side, "cube_side": side},
            price=_PBS_PRICE[side] * 1.15,
            note="Lossless: what it does not pass it reflects, for s and for p alike. The extinction "
                 "ratios are the lower bounds over the band at 45 degrees on the splitting plane; the "
                 "engine models a cube as a single ideal splitting plane.", version=v))
    lines = laser_lines(seed)
    for line in (lines[1], lines[4], lines[8], lines[11]):
        out.append(_part(seed, f"GPBL25-{line}", "beamsplitter",
            f"Laser-line polarizing beamsplitter cube, {line} nm, 25.4 mm, Tp:Ts 3000:1, Rs:Rp 300:1",
            optical={"wavelength_range_nm": [round(0.97 * line), round(1.03 * line)],
                     "coating": f"polarizing, {line} nm: passes p, reflects s",
                     "polarizing": True, "extinction_ratio": 3000, "reflected_extinction_ratio": 300},
            mechanical={"diameter": 25.4, "cube_side": 25.4},
            price=318.0,
            note="Lossless: what it does not pass it reflects, for s and for p alike. The extinction ratios "
                 "are the lower bounds over its narrow band at 45 degrees on the splitting plane; the engine "
                 "models a cube as a single ideal splitting plane.", version=v))
    first = {r["part_number"] for r in _sp_coated(seed)}
    for line in (lines[4], lines[8], lines[9], lines[11]):
        design = line + 1 if f"GTFP25-{line}" in first else line
        out.append(_part(seed, f"GTFP25-{design}", "beamsplitter",
            f"Thin-film polarizer plate, {design} nm at 56 degrees, Tp > 96%, Rs > 99.5%, 25.4 mm "
            "diameter, UV fused silica",
            optical={"wavelength_range_nm": [round(0.98 * design), round(1.02 * design)],
                     "coating": f"thin-film polarizer, {design} nm at 56 degrees: passes p, reflects s",
                     "reflectance": {"s": _sp_band(design, 0.035 * design, 0.996, 0.12, 56.0), "p": 0.01},
                     "transmittance": {"s": _sp_band(design, 0.035 * design, 0.003, 0.86, 56.0), "p": 0.965},
                     "clear_aperture": 22.86},
            mechanical={"diameter": 25.4, "thickness": 5.0},
            price=342.0,
            note="s and p light apart at 56 degrees: s reflected and p passed across the polarizing band "
                 "(its 50% points), which moves with the angle of incidence as a coating of effective "
                 "index 2.0 does; p light is passed at every wavelength. The coated face is the "
                 "front.", version=v))
    return out
