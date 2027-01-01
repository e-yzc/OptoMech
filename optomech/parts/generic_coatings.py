"""Polarization optics and coatings with independent s and p responses."""

from __future__ import annotations

import random

from .generic_base import VERSION, _part
from .generic_flats import _BANDS, _BANDS2, _N_EFF

# ---------------------------------------------------------------- polarization optics


# band code: polarizer (type, extinction ratio Tmax / Tmin, Tmax, thickness, price); the ranges the design
# wavelengths of the waveplates and the Faraday rotator are drawn in (nm); the rotator's clear aperture, Tmax, price
_POLARIZERS = {"V": ("dichroic film", 800, 0.78, 2.5, 64.0), "N": ("nanoparticle glass", 20000, 0.90, 2.0, 228.0)}
_WAVEPLATE_DESIGN = {"V": (500, 650), "N": (760, 1060)}
_ROTATORS = {"V": ((600, 680), 4.0, 0.92, 860.0), "N": ((790, 1070), 5.0, 0.95, 720.0)}
# a polarizing cube: (Tp / Ts, Rs / Rp) per band, and its price by side
_PBS = {"V": (1000, 50), "N": (1000, 100)}
_PBS_PRICE = {25.4: 284.0, 12.7: 206.0}
ROTATOR_LENGTH = 34.0  # the Faraday rotators' housing, 25.4 mm across


def _polarization(seed: int) -> list[dict]:
    """Per band (_BANDS): a linear polarizer, a zero-order half- and quarter-wave plate (one seeded design wavelength
    for both), polarizing beamsplitter cubes of 25.4 and 12.7 mm, and a 45 degree Faraday rotator at a seeded design
    wavelength. The polarizer and the waveplates are 25.4 mm round, for the rotation mount (GRM-25); the rotator is a
    housing that stands in the housing clamp (GHC-25); the cubes stand on the platform mounts (GCM-25, GCM-12)."""
    rng, out = random.Random(f"polarization {seed}"), []
    for band_code, band in _BANDS.items():
        kind_name, ratio, tmax, thick, price = _POLARIZERS[band_code]
        out.append(_part(seed, f"GPOL25-{band_code}", "polarizer",
            f"Linear polarizer, {kind_name}, 25.4 mm diameter, {band[0]}-{band[1]} nm, "
            f"extinction {ratio}:1",
            optical={"wavelength_range_nm": list(band), "coating": f"{kind_name} polarizer, AR coated",
                     "extinction_ratio": ratio, "transmittance": tmax, "clear_aperture": 22.0},
            mechanical={"diameter": 25.4, "thickness": thick},
            price=price,
            note="Transmittance is that of light polarized along the transmission axis (Tmax), the "
                 "extinction ratio Tmax / Tmin; both are the lower bounds over the band. The scene "
                 "sets the axis (transmission_axis_deg), as the rotation mount turns it."))
        design = round(rng.uniform(*_WAVEPLATE_DESIGN[band_code]))
        for label, retardance, plate_price in (("H", "half", 236.0), ("Q", "quarter", 226.0)):
            out.append(_part(seed, f"GWP{label}25-{design}", "waveplate",
                f"Zero-order {retardance}-wave plate, {design} nm, 25.4 mm diameter",
                optical={"wavelength_range_nm": [round(0.97 * design), round(1.03 * design)],
                         "coating": f"AR coated at {design} nm", "retardance": retardance, "order": 0,
                         "design_wavelength_nm": float(design), "clear_aperture": 22.0},
                mechanical={"diameter": 25.4, "thickness": 3.0},
                price=plate_price,
                note=f"A compound zero-order plate: its retardance is a {retardance} wave at {design} nm "
                     "and scales as the design wavelength over the wavelength (the dispersion of the "
                     "birefringence is not modelled), at any angle of incidence. The scene sets the fast "
                     "axis (fast_axis_deg), as the rotation mount turns it."))
        for side in (25.4, 12.7):
            tp_ts, rs_rp = _PBS[band_code]
            out.append(_part(seed, f"GPBS{int(side)}-{band_code}", "beamsplitter",
                f"Polarizing beamsplitter cube, {side:g} mm, {band[0]}-{band[1]} nm, "
                f"Tp:Ts {tp_ts}:1, Rs:Rp {rs_rp}:1",
                optical={"wavelength_range_nm": list(band),
                         "coating": f"polarizing, {band[0]}-{band[1]} nm: passes p, reflects s",
                         "polarizing": True, "extinction_ratio": tp_ts, "reflected_extinction_ratio": rs_rp},
                mechanical={"diameter": side, "cube_side": side},
                price=_PBS_PRICE[side],
                note="Lossless: what it does not pass it reflects, for s and for p alike. The extinction "
                     "ratios are the lower bounds over the band at 45 degrees on the splitting plane; the "
                     "engine models a cube as a single ideal splitting plane."))
        (lo, hi), aperture, trans, rotator_price = _ROTATORS[band_code]
        design = round(rng.uniform(lo, hi))
        out.append(_part(seed, f"GFR{int(aperture)}-{design}", "faraday_rotator",
            f"Faraday rotator, 45 degrees at {design} nm, {aperture:g} mm clear aperture, "
            f"25.4 mm x {ROTATOR_LENGTH:g} mm housing",
            optical={"wavelength_range_nm": [design - 15, design + 15], "coating": f"AR coated at {design} nm",
                     "rotation_deg": 45.0, "transmittance": trans, "clear_aperture": aperture},
            mechanical={"diameter": 25.4, "thickness": ROTATOR_LENGTH},
            nominal={"wavelength_nm": design},
            price=rotator_price,
            note=f"Turns the polarization by 45 degrees at {design} nm, from the housing's local x toward "
                 "y for light along its axis, and the same way in the lab for light going back (a double "
                 "pass turns it by 90). The engine keeps 45 degrees at every wavelength (no Verdet "
                 "dispersion): a source outside the band is named in the report. The housing is the "
                 "body, centred on the element's position."))
    return out


# ---------------------------------------------------------------- coatings that treat s and p apart


# band code: the range the centre of an input coupler's reflection band is drawn in (nm), its half width (nm); the
# range a thin-film polarizer's design wavelength is drawn in (nm)
_COUPLER_BANDS = {"V": ((500, 640), 45.0), "N": ((780, 1060), 60.0)}
_TFP_DESIGN = {"V": (515, 660), "N": (790, 1070)}


def _sp_band(centre: float, half: float, inside: float, outside: float, aoi: float) -> dict:
    """A fraction that is `inside` across a coating's reflection band (centre +- half, nm; 50% points), `outside` beyond
    it, 2% of the centre wide at each edge, moving with the angle of incidence from `aoi` (SCENE.md)."""
    return {"band_nm": [round(centre - half, 1), round(centre + half, 1)], "inside": inside, "outside": outside,
            "width_nm": round(0.02 * centre, 1), "n_eff": _N_EFF, "aoi_deg": aoi}


def _sp_coated(seed: int) -> list[dict]:
    """Per band (_BANDS): two partially reflecting plates for a cavity's input (GIC25), specified at a seeded angle of
    incidence near 45 degrees with their s and p transmittance apart (an oblique dielectric stack passes p several
    times more than s: Tp from 5 to 12 x Ts), and a thin-film polarizer plate at 56 degrees (GTFP25: passes p, reflects
    s, across a narrow band around a seeded design wavelength). Each fraction is a band that moves with the angle of
    incidence; the p light's reflection band is narrower than the s light's, as an oblique stack's is. Both stand in
    the ring mount (GLM-25)."""
    rng, out = random.Random(f"sp coatings {seed}"), []
    for band_code in _BANDS:
        (lo, hi), half = _COUPLER_BANDS[band_code]
        for level, (t_lo, t_hi) in (("L", (0.002, 0.005)), ("H", (0.006, 0.012))):
            centre, aoi = round(rng.uniform(lo, hi)), float(round(rng.uniform(40, 48)))
            ts = round(rng.uniform(t_lo, t_hi), 4)
            tp = round(ts * rng.uniform(5, 12), 4)
            out.append(_part(seed, f"GIC25-{centre}{level}", "beamsplitter",
                f"Partially reflecting plate (cavity input coupler), {centre} nm, at {aoi:g} degrees: "
                f"Ts {100 * ts:.2f}%, Tp {100 * tp:.2f}%, 25.4 mm diameter, UV fused silica",
                optical={"wavelength_range_nm": [round(centre - 0.8 * half), round(centre + 0.8 * half)],
                         "coating": f"partially reflecting dielectric, {centre} nm at {aoi:g} degrees",
                         "reflectance": {"s": _sp_band(centre, half, round(1 - ts, 4), 0.05, aoi),
                                         "p": _sp_band(centre, 0.8 * half, round(1 - tp, 4), 0.05, aoi)},
                         "transmittance": {"s": _sp_band(centre, half, ts, 0.94, aoi),
                                           "p": _sp_band(centre, 0.8 * half, tp, 0.94, aoi)},
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 6.35},
                price=196.0 if level == "L" else 168.0,
                note=f"s and p light apart at {aoi:g} degrees: reflectance and transmittance inside the "
                     "reflection band (50% points), what passes and reflects beyond it, each moving with "
                     "the angle of incidence as a coating of effective index 2.0 does; the rest of the "
                     "light is lost in the coating. The coated face is the front."))
        design = round(rng.uniform(*_TFP_DESIGN[band_code]))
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
                 "front."))
    return out


# ---------------------------------------------------------------- second series: polarization optics


# part number: (type, band code, diameter, extinction ratio, Tmax, thickness, price)
_POLARIZERS2 = {"GPOL12-V": ("dichroic film", "V", 12.7, 800, 0.78, 2.5, 48.0),
                "GPOL12-N": ("nanoparticle glass", "N", 12.7, 20000, 0.90, 2.0, 168.0),
                "GPOL50-V": ("dichroic film", "V", 50.8, 800, 0.78, 3.0, 148.0),
                "GPOL25-I": ("nanoparticle glass", "I", 25.4, 10000, 0.88, 2.0, 248.0),
                "GPOL25-W": ("wire grid", "W", 25.4, 1000, 0.82, 1.5, 186.0)}
GLAN = ("GGL10", 10.0, [350, 2300], 100000, 0.90, 22.0, 420.0)  # Glan-Taylor: clear aperture, band, ER, T, length
# the ranges the second series' zero-order waveplates are designed in (nm); the 12.7 mm ones and the multi-order ones
# are made at some of the same design wavelengths (by index)
WAVEPLATE2_RANGES = ((340, 370), (395, 415), (440, 470), (480, 500), (525, 545), (620, 640), (680, 720), (770, 800),
                     (840, 870), (960, 990), (1040, 1070), (1520, 1570))
WAVEPLATE12_AT, MULTI_ORDER_AT, MULTI_ORDER = (1, 4, 7, 10), (4, 5, 10), 4
# the Faraday rotators': (clear aperture, design range in nm, Tmax, price)
_ROTATORS2 = ((4.0, (500, 560), 0.90, 920.0), (5.0, (830, 870), 0.95, 720.0), (5.0, (1040, 1070), 0.95, 690.0),
              (5.0, (1530, 1570), 0.94, 980.0))


def _polarization2(seed: int) -> list[dict]:
    """Polarizers (12.7 mm for the small rotation mount GRM-12, 50.8 mm film, 1000-1600 nm, a broadband wire grid and a
    calcite Glan-Taylor in the housing clamp), zero-order half- and quarter-wave plates at twelve seeded design
    wavelengths (and 12.7 mm ones at four), multi-order plates at three, and Faraday rotators at four."""
    v, out, rng = VERSION, [], random.Random(f"polarization2 {seed}")
    for pn, (kind_name, band_code, diameter, ratio, tmax, thick, price) in _POLARIZERS2.items():
        band = _BANDS2[band_code]
        out.append(_part(seed, pn, "polarizer",
            f"Linear polarizer, {kind_name}, {diameter:g} mm diameter, {band[0]}-{band[1]} nm, extinction {ratio}:1",
            optical={"wavelength_range_nm": list(band), "coating": f"{kind_name} polarizer, AR coated",
                     "extinction_ratio": ratio, "transmittance": tmax,
                     "clear_aperture": round(0.866 * diameter, 1)},
            mechanical={"diameter": diameter, "thickness": thick},
            price=price,
            note="Transmittance is that of light polarized along the transmission axis (Tmax), the "
                 "extinction ratio Tmax / Tmin; both are the lower bounds over the band. The scene "
                 "sets the axis (transmission_axis_deg), as a rotation mount turns it.", version=v))
    pn, aperture, band, ratio, tmax, length, price = GLAN
    out.append(_part(seed, pn, "polarizer",
        f"Glan-Taylor polarizer, calcite, {aperture:g} mm clear aperture, {band[0]}-{band[1]} nm, extinction "
        f"{ratio}:1, 25.4 mm x {length:g} mm housing",
        optical={"wavelength_range_nm": list(band), "coating": "uncoated calcite, air-spaced",
                 "extinction_ratio": ratio, "transmittance": tmax, "clear_aperture": aperture},
        mechanical={"diameter": 25.4, "thickness": length},
        price=price,
        note="Transmittance is that of light polarized along the transmission axis (Tmax), the extinction "
             "ratio Tmax / Tmin. The trace treats it as a plane at the front of its housing (the rejected "
             "beam that leaves its side is not traced); it stands in the housing clamp (GHC-25).", version=v))
    taken = {r["part_number"] for r in _polarization(seed)}
    designs = []
    for lo, hi in WAVEPLATE2_RANGES:
        d = round(rng.uniform(lo, hi))
        while f"GWPH25-{d}" in taken:
            d += 1
        designs.append(d)
    plates = [(25.4, d, 0) for d in designs] + [(12.7, designs[k], 0) for k in WAVEPLATE12_AT] \
        + [(25.4, designs[k], MULTI_ORDER) for k in MULTI_ORDER_AT]
    for diameter, design, order in plates:
        for label, retardance, plate_price in (("H", "half", 236.0), ("Q", "quarter", 226.0)):
            spread = 0.03 if order == 0 else 0.01
            name = f"{'Zero' if order == 0 else 'Multi'}-order {retardance}-wave plate, {design} nm, " \
                   f"{diameter:g} mm diameter"
            out.append(_part(seed, f"GW{'P' if order == 0 else 'M'}{label}{int(diameter)}-{design}", "waveplate",
                name,
                optical={"wavelength_range_nm": [round((1 - spread) * design), round((1 + spread) * design)],
                         "coating": f"AR coated at {design} nm", "retardance": retardance, "order": order,
                         "design_wavelength_nm": float(design), "clear_aperture": round(0.866 * diameter, 1)},
                mechanical={"diameter": diameter, "thickness": 3.0 if diameter > 20 else 2.0},
                price=(plate_price if order == 0 else 0.4 * plate_price) * (0.85 if diameter < 20 else 1.0),
                note=(f"A compound zero-order plate: its retardance is a {retardance} wave at {design} nm "
                      if order == 0 else
                      f"A multi-order quartz plate: {order} whole waves and a {retardance} wave at {design} nm, "
                      "so its retardance drifts from the design wavelength several times faster than a zero-order "
                      "plate's; it ")
                     + "scales as the design wavelength over the wavelength (the dispersion of the "
                       "birefringence is not modelled), at any angle of incidence. The scene sets the fast "
                       "axis (fast_axis_deg), as the rotation mount turns it.", version=v))
    for aperture, (lo, hi), trans, rotator_price in _ROTATORS2:
        design = round(rng.uniform(lo, hi))
        out.append(_part(seed, f"GFR{int(aperture)}-{design}", "faraday_rotator",
            f"Faraday rotator, 45 degrees at {design} nm, {aperture:g} mm clear aperture, "
            f"25.4 mm x {ROTATOR_LENGTH:g} mm housing",
            optical={"wavelength_range_nm": [design - 15, design + 15], "coating": f"AR coated at {design} nm",
                     "rotation_deg": 45.0, "transmittance": trans, "clear_aperture": aperture},
            mechanical={"diameter": 25.4, "thickness": ROTATOR_LENGTH},
            nominal={"wavelength_nm": design},
            price=rotator_price,
            note=f"Turns the polarization by 45 degrees at {design} nm, from the housing's local x toward "
                 "y for light along its axis, and the same way in the lab for light going back (a double "
                 "pass turns it by 90). The engine keeps 45 degrees at every wavelength (no Verdet "
                 "dispersion): a source outside the band is named in the report. The housing is the "
                 "body, centred on the element's position.", version=v))
    return out
