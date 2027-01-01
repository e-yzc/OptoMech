"""Spectral and graded filters, gratings and phase plates."""

from __future__ import annotations

import math
import random
from typing import cast

from .generic_base import AR_RESIDUAL, COATINGS, SEED, VERSION, _part, index, tooling
from .generic_flats import _BANDS, _BANDS2, _N_EFF
from .generic_lenses import SIZE_PRICE
from .generic_reflectors import MIRROR_SIZE_PRICE, MIRROR_THICKNESS, _edge, laser_lines

# ---------------------------------------------------------------- soft apertures (graded filters)


# The 1/e^2 radii of the soft apertures' Gaussian transmission: a ladder, each rung moved up or down by between
# SOFT_JITTER[0] and SOFT_JITTER[1] of itself by the seed and rounded to two figures.
SOFT_LADDER_MM = (0.8, 1.5, 3.0, 5.0)
SOFT_JITTER = (0.07, 0.15)
SOFT_PEAK = 0.96  # the transmission on the axis: an AR-coated fused silica substrate and its graded metal film


def soft_aperture_radii(seed: int = SEED) -> list[float]:
    """The 1/e^2 radii (mm) of the generated soft apertures' transmission: SOFT_LADDER_MM, each moved by SOFT_JITTER."""
    rng = random.Random(f"soft apertures {seed}")
    out = []
    for a in SOFT_LADDER_MM:
        v = a * (1 + rng.choice((-1, 1)) * rng.uniform(*SOFT_JITTER))
        out.append(round(v, 1 - math.floor(math.log10(v))))
    return out


def _soft_apertures(seed: int) -> list[dict]:
    """Gaussian soft apertures (graded neutral density apodizers, GSA25), 25.4 mm round, by band (_BANDS): a filter
    whose power transmission is SOFT_PEAK exp(-2 r^2 / w^2) (`transmission_profile: {gaussian: {radius: w}}`), w from
    soft_aperture_radii(seed); what it does not pass it absorbs. They sit in the ring mount (GLM-25)."""
    out = []
    for w in soft_aperture_radii(seed):
        for band_code, band in _BANDS.items():
            out.append(_part(seed, f"GSA25-{round(w * 100):03d}{band_code}", "filter",
                f"Gaussian soft aperture (graded ND apodizer), transmission 1/e^2 radius {w:g} mm, "
                f"{100 * SOFT_PEAK:g}% on axis, 25.4 mm diameter, {band[0]}-{band[1]} nm",
                optical={"wavelength_range_nm": list(band),
                         "coating": f"graded neutral density film, AR coated {band[0]}-{band[1]} nm",
                         "transmittance": SOFT_PEAK, "transmission_profile": {"gaussian": {"radius": w}},
                         "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 3.0},
                price=248.0 + 40.0 / w + (22.0 if band_code == "N" else 0.0),
                note=f"Power transmission {SOFT_PEAK:g} exp(-2 r^2 / w^2) with w = {w:g} mm, r from the "
                     "centre, the same across the band and at every angle; the rest is absorbed in the "
                     "film. A Gaussian beam of 1/e^2 radius a centred on it passes "
                     f"{SOFT_PEAK:g} w^2 / (a^2 + w^2) and leaves Gaussian of radius "
                     "(1 / a^2 + 1 / w^2)^(-1/2). The engine treats it as an ideal plane."))
    return out


# ---------------------------------------------------------------- second series: filters


# the cut-ons of the long-pass filters and the cut-offs of the short-pass ones (nm), each moved by up to 4 nm
LONGPASS2_LADDER_NM = {"V": (420, 455, 490, 525, 560, 640, 675), "N": (720, 760, 810, 850, 935, 990)}
SHORTPASS_LADDER_NM = {"V": (450, 500, 550, 600, 650), "N": (750, 800, 875, 950, 1000)}
FLUORESCENCE_LADDER_NM = (450, 520, 590, 670, 760)  # the centres of the 40 nm band-pass filters, moved as above
ND_DENSITIES = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0)
REFLECTIVE_ND_DENSITIES = (0.5, 1.0, 2.0, 3.0)


def _filters2(seed: int) -> list[dict]:
    """Long- and short-pass edge filters across both bands, band-pass filters (10 nm at every laser line, 40 nm for
    fluorescence), notch filters at six lines, absorptive and reflective neutral density filters, and UV fused silica
    windows (as filters that pass their share)."""
    v, out, rng = VERSION, [], random.Random(f"filters2 {seed}")
    for band_code, ladder in LONGPASS2_LADDER_NM.items():
        band = _BANDS[band_code]
        for rung in ladder:
            edge = rung + rng.randint(-4, 4)
            out.append(_part(seed, f"GLP25-{edge}{band_code}", "filter",
                f"Long-pass filter, {edge} nm cut-on, 25.4 mm diameter, OD 5 below",
                optical={"wavelength_range_nm": list(band), "coating": f"long-pass, cut-on {edge} nm",
                         "transmittance": _edge(edge, 1.0e-5, 0.92, 10, 0), "clear_aperture": 21.0},
                mechanical={"diameter": 25.4, "thickness": 3.0},
                price=118.0,
                note="Transmittance at normal incidence as an edge at the 50% point with a linear 10 nm "
                     "transition; what it does not pass it absorbs. The edge moves to shorter wavelengths "
                     "when the filter is tilted, as a coating of effective index 2.0 does.", version=v))
    for band_code, ladder in SHORTPASS_LADDER_NM.items():
        band = _BANDS[band_code]
        for rung in ladder:
            edge = rung + rng.randint(-4, 4)
            out.append(_part(seed, f"GSP25-{edge}{band_code}", "filter",
                f"Short-pass filter, {edge} nm cut-off, 25.4 mm diameter, OD 5 above",
                optical={"wavelength_range_nm": list(band), "coating": f"short-pass, cut-off {edge} nm",
                         "transmittance": _edge(edge, 0.92, 1.0e-5, 10, 0), "clear_aperture": 21.0},
                mechanical={"diameter": 25.4, "thickness": 3.0},
                price=124.0,
                note="Transmittance at normal incidence as an edge at the 50% point with a linear 10 nm "
                     "transition; what it does not pass it absorbs. The edge moves to shorter wavelengths "
                     "when the filter is tilted, as a coating of effective index 2.0 does.", version=v))
    lines = laser_lines(seed)
    centres = [(line, 10) for line in lines] + [(c + rng.randint(-4, 4), 40) for c in FLUORESCENCE_LADDER_NM]
    for centre, fwhm in centres:
        lo, hi, width = centre - fwhm / 2, centre + fwhm / 2, max(2.0, 0.2 * fwhm)
        out.append(_part(seed, f"GBF25-{centre}-{fwhm}", "filter",
            f"Band-pass filter, {centre} nm centre, {fwhm} nm FWHM, 25.4 mm diameter, OD 4 outside",
            optical={"wavelength_range_nm": [round(0.7 * centre), round(1.4 * centre)],
                     "coating": f"band-pass, {centre} nm, {fwhm} nm FWHM",
                     "transmittance": {"band_nm": [lo, hi], "inside": 0.85 if fwhm < 20 else 0.92,
                                       "outside": 1.0e-4, "width_nm": width, "n_eff": _N_EFF, "aoi_deg": 0},
                     "clear_aperture": 21.0},
            mechanical={"diameter": 25.4, "thickness": 3.5},
            price=96.0 + (40.0 if fwhm < 20 else 0.0) + (30.0 if centre > 1200 else 0.0),
            note=f"Transmittance at normal incidence as a band from {lo:g} to {hi:g} nm (50% points) with a "
                 f"linear {width:g} nm transition at each edge, OD 4 across the rest of "
                 "`wavelength_range_nm`; what it does not pass it absorbs. The band moves to shorter "
                 "wavelengths when the filter is tilted, as a coating of effective index 2.0 does.", version=v))
    for line in (lines[1], lines[3], lines[4], lines[6], lines[8], lines[11]):
        fwhm = round(0.04 * line)
        lo, hi = line - fwhm / 2, line + fwhm / 2
        out.append(_part(seed, f"GNF25-{line}", "filter",
            f"Notch filter, {line} nm, {fwhm} nm FWHM, OD 6 at the line, 25.4 mm diameter",
            optical={"wavelength_range_nm": [round(0.7 * line), round(1.4 * line)],
                     "coating": f"notch, {line} nm, {fwhm} nm FWHM",
                     "transmittance": {"band_nm": [lo, hi], "inside": 1.0e-6, "outside": 0.92,
                                       "width_nm": round(0.01 * line, 1), "n_eff": _N_EFF, "aoi_deg": 0},
                     "clear_aperture": 21.0},
            mechanical={"diameter": 25.4, "thickness": 3.5},
            price=318.0,
            note=f"Transmittance at normal incidence: 1e-6 from {lo:g} to {hi:g} nm (50% points) with a linear "
                 f"{round(0.01 * line, 1):g} nm transition at each edge, 92% outside; what it does not pass it "
                 "absorbs. The notch moves to shorter wavelengths when the filter is tilted, as a coating of "
                 "effective index 2.0 does.", version=v))
    for reflective, densities in ((False, ND_DENSITIES), (True, REFLECTIVE_ND_DENSITIES)):
        for od in densities:
            t = float(f"{10 ** -od:.4g}")
            band = [350, 1100] if reflective else [400, 1000]
            out.append(_part(seed, f"GN{'R' if reflective else 'D'}25-{round(10 * od):02d}", "filter",
                f"{'Reflective' if reflective else 'Absorptive'} neutral density filter, OD {od:g}, 25.4 mm "
                f"diameter, {band[0]}-{band[1]} nm",
                optical={"wavelength_range_nm": band,
                         "coating": "metallic (Inconel) film on UV fused silica" if reflective
                         else "absorbing neutral density glass",
                         "transmittance": t, **({"reflects": True} if reflective else {}),
                         "clear_aperture": 22.0},
                mechanical={"diameter": 25.4, "thickness": 1.0 if reflective else 2.0},
                price=(62.0 if reflective else 48.0) + 4.0 * od,
                note=f"Transmits 10^-{od:g} = {t:g} across the band, the same at every wavelength and angle; "
                     + ("what it does not pass it reflects (the coated face is the front: tilt it to send the "
                        "reflection aside)." if reflective else "what it does not pass it absorbs."),
                version=v))
    for diameter, thick in ((12.7, 2.0), (25.4, 3.0), (50.8, 5.0)):
        for coat in ("", "A", "B"):
            coated, _, coating = COATINGS[coat]
            n = index("FUSED_SILICA", 587.6 if not coat else COATINGS[coat][1])
            r = AR_RESIDUAL if coat else ((n - 1) / (n + 1)) ** 2
            t = round((1 - r) ** 2, 4)
            out.append(_part(seed, f"GWN{int(diameter)}" + (f"-{coat}" if coat else ""), "filter",
                f"Optical window, UV fused silica, {diameter:g} mm diameter, {thick:g} mm thick, "
                + (f"AR coated {cast(list[int], coated)[0]}-{cast(list[int], coated)[1]} nm" if coat else "uncoated"),
                optical={"wavelength_range_nm": list(coated) if coated else [200, 2100],
                         "coating": coating if coat else "uncoated UV fused silica", "transmittance": t,
                         "clear_aperture": round(0.9 * diameter, 2)},
                mechanical={"diameter": diameter, "thickness": thick},
                price=(26.0 if not coat else 41.0) * SIZE_PRICE[diameter],
                note=f"Passes {t:g}: two faces of {'its coating' if coat else 'bare glass'} at normal incidence"
                     f" (reflectance {r:.4f} each). The trace treats it as a plane and counts what the faces "
                     "reflect as lost.", version=v))
    return out


# ---------------------------------------------------------------- second series: gratings and phase plates


# (diameter, lines/mm, band code, blaze nm, reflects)
_GRATINGS2 = ((25.4, 300, "V", 500, True), (25.4, 1800, "V", 500, True), (25.4, 2400, "V", 400, True),
              (25.4, 150, "N", 1000, True), (25.4, 1200, "N", 750, True), (25.4, 300, "I", 1600, True),
              (25.4, 600, "I", 1250, True), (50.8, 600, "V", 500, True), (50.8, 1200, "V", 500, True),
              (50.8, 300, "N", 1000, True), (50.8, 600, "N", 1000, True), (12.7, 600, "V", 500, True),
              (12.7, 1200, "V", 500, True), (12.7, 600, "N", 1000, True),
              (25.4, 300, "V", 500, False), (25.4, 600, "V", 500, False), (25.4, 1200, "V", 500, False),
              (25.4, 300, "N", 850, False), (25.4, 600, "N", 850, False))
VORTEX_CHARGES = (1, 2, 4, 8)


def _gratings2(seed: int) -> list[dict]:
    """Ruled reflection gratings at more groove densities and in 12.7 and 50.8 mm (in the mirror mounts), and
    transmission gratings (GTG) of UV fused silica, each with the efficiency of its first orders as a band."""
    v, out = VERSION, []
    for diameter, lines, band_code, blaze, reflects in _GRATINGS2:
        band = _BANDS2[band_code]
        thick = MIRROR_THICKNESS[diameter] if reflects else 2.5
        what = "Ruled reflection grating" if reflects else "Transmission grating, UV fused silica"
        out.append(_part(seed, f"{'GGR' if reflects else 'GTG'}{int(diameter)}-{lines}{band_code}", "grating",
            f"{what}, {lines} lines/mm, blazed for {blaze} nm, {diameter:g} mm diameter",
            optical={"wavelength_range_nm": list(band),
                     "coating": "protected aluminium" if reflects else "uncoated UV fused silica",
                     "lines_per_mm": lines, "reflects": reflects,
                     "efficiency": {"band_nm": list(band), "inside": 0.7 if reflects else 0.75, "outside": 0.25,
                                    "width_nm": 60},
                     "clear_aperture": round(0.9 * diameter, 2)},
            mechanical={"diameter": diameter, "thickness": thick},
            price=(150.0 + 0.05 * lines) * MIRROR_SIZE_PRICE[diameter] * (1.0 if reflects else 1.3),
            note="Efficiency is the absolute efficiency of order 1 (or -1), unpolarized, as a band "
                 "with a linear 60 nm transition at each end; the grooves run along the part's y."
                 + ("" if reflects else " The light passes through the substrate; the grooves are on the "
                    "front face."), version=v))
    return out


def _phase_plates2(seed: int) -> list[dict]:
    """Vortex phase plates (charges 1 to 8 at two laser lines) and diffractive lenses (8-level, focal lengths on
    rungs of the tooling list doubled), UV fused silica, 25.4 mm, in the ring mount (GLM-25)."""
    v, out = VERSION, []
    lines = laser_lines(seed)
    for design in (lines[4], lines[8]):
        for charge in VORTEX_CHARGES:
            out.append(_part(seed, f"GVP25-{design}-{charge}", "phase_plate",
                f"Vortex phase plate, charge {charge} at {design} nm, UV fused silica, 25.4 mm diameter",
                optical={"wavelength_range_nm": [round(0.97 * design), round(1.03 * design)],
                         "coating": f"AR coated at {design} nm",
                         "phase": {"vortex": {"charge": charge}},
                         "design_wavelength_nm": float(design), "dispersion": "refractive", "reflects": False,
                         "efficiency": 0.97, "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": 3.0},
                price=480.0 + 40.0 * charge,
                note=f"A spiral step of {charge} x 2 pi about the axis at {design} nm (a surface relief whose "
                     "optical path is set at that wavelength): a Gaussian beam centred on it becomes a ring of "
                     f"charge {charge}. The engine adds the phase in the plane of the front face; the glass lies "
                     "beyond it.", version=v))
    for r in [r for r in tooling(seed) if 40 <= r <= 160][::2]:
        f, design = round(2 * r, 1), lines[4]
        out.append(_part(seed, f"GDF25-{round(f):03d}", "phase_plate",
            f"Diffractive lens, f = {f:g} mm at {design} nm, 8-level, UV fused silica, 25.4 mm diameter",
            optical={"wavelength_range_nm": [round(0.9 * design), round(1.1 * design)],
                     "coating": f"AR coated at {design} nm", "phase": {"lens": {"focal_length": f}},
                     "design_wavelength_nm": float(design), "dispersion": "diffractive", "reflects": False,
                     "efficiency": 0.9, "clear_aperture": 22.86},
            mechanical={"diameter": 25.4, "thickness": 3.0},
            price=268.0,
            note=f"A diffractive (kinoform) lens of f = {f:g} mm at {design} nm, on twice the {r:g} mm rung of "
                 "the seeded tooling list: its focal length goes as the design wavelength over the "
                 "wavelength (diffractive dispersion, the opposite way to glass's). Efficiency is its first "
                 "order's; the rest is not traced. The engine adds the phase in the plane of the front face.",
            version=v))
    return out
