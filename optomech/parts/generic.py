"""The generated vendor: an open, synthetic parts catalog ("Generic") written as ordinary records.

The Generic vendor is a collection of synthetic parts generated against sensible specifications. No such parts are
sold: they are a set for free exploration. The lenses are ground on a seeded list of tooling radii, so their focal
lengths fall where they fall, as a real catalog's do.

`records(seed)` is the whole catalog as data; `write()` puts it in `catalog/generic/` and `stale()` names the files
that differ from what the generator gives. The committed files are `records(SEED)`: change the rules here, then run
`optomech generic --write`. Never edit a generated record by hand.

Rules (all lengths mm):
- Lenses are singlets, 25.4 and 12.7 mm across: plano-convex, plano-concave and biconvex spheres in N-BK7, some in
  fused silica and N-SF11, and a plano-hyperbolic asphere. A radius is used only at or above 0.6 x the diameter.
  Centre thickness follows from the edge thickness (positive lenses) or is fixed (negative ones); the clear
  aperture is 90% of the diameter. `nominal` is the thick-lens paraxial focal length at the design wavelength.
- The asphere is flat towards the collimated beam and a hyperboloid of conic -n^2 towards the focus, which is
  free of spherical aberration on axis at its design wavelength (closed form), with its back focal length equal
  to its focal length, measured from the curved vertex.
- Coatings set the band a part is specified for (`wavelength_range_nm`) and, on a lens, a residual reflectance per
  face inside it (`ar_reflectance`, AR_RESIDUAL); an uncoated lens reflects as bare glass (Fresnel).
- Cylindrical lenses are plano-convex N-BK7, coated A, square (25.4 and 12.7 mm), on every third rung of the same
  tooling from 1.5 x their size, curved along their width (`cylinder_deg` 90); they stand in a clamp holder.
- Flat optics come by band (400-700 and 700-1100 nm): mirrors, beamsplitters, and per band a long-pass dichroic
  plate and a long-pass filter whose reflectance and transmittance are edges in wavelength; and per band two ruled
  reflection gratings, 25.4 mm round, whose first-order efficiency is a band in wavelength.
- Laser-combining dichroic plates: a long-pass (GDL25) and a short-pass (GDS25) at each of ten seeded edges
  across 400-700 nm, 8 nm transitions, and a thin kinematic mount (GKM-25T) a beam can pass through at 45 degrees.
- Polarization optics by band: a linear polarizer, a zero-order half- and quarter-wave plate at a seeded design
  wavelength, polarizing beamsplitter cubes (25.4 and 12.7 mm, lossless, by their extinction ratios) and a 45 degree
  Faraday rotator at a seeded design wavelength; a rotation mount turns the polarizers and waveplates.
- Coatings that treat s and p light apart, by band: partially reflecting plates for a cavity's input (GIC25), with
  their s and p transmittance at a seeded angle near 45 degrees, and a thin-film polarizer plate at 56 degrees (GTFP25).
- Silicon photodiode power sensors (25.4 and 12.7 mm housings) and a beam dump, held in the ring mounts: the housing
  is the part's diameter, the sensitive (absorbing) area its clear aperture; the face around it stops light.
- On-axis concave parabolic mirrors (GPM, conic -1), 25.4 and 50.8 mm, at three seeded focal lengths per size, in
  the flat mirrors' coatings; the 50.8 mm ones sit in their own kinematic mount (GKM-50, from 72 mm beam height).
- Prisms (`_prisms`): equilateral dispersing prisms in N-BK7 and N-SF11, N-BK7 wedge plates at four seeded small
  angles, a dove prism whose length maps its axis onto itself, and two N-SF11 anamorphic prisms at seeded apex
  angles (sold singly, used in pairs), all standing on a prism table (GPT-25, a platform mount).
- Axicons (GAX25) by band: fused silica cones of six seeded base angles from about 0.5 to 20 degrees, each the
  phase plate of its cone (`phase: {axicon: {cone_deg, material}}`), in the ring mount.
- Acousto-optic cells: three AOMs (TeO2 per band, fused silica in the near infrared) and a TeO2 slow-shear AOD
  with a seeded centre frequency (80-200 MHz), aperture and peak efficiency, in round housings for the housing clamp.
- Gaussian soft apertures (GSA25) by band: graded neutral density filters whose transmission falls as a Gaussian of
  four seeded 1/e^2 radii from about 0.8 to 5 mm (`transmission_profile: {gaussian: {radius}}`), in the ring mount.
- Hardware is one family on 12.7 mm posts. Its dimensions are the engine's own model, so there is no vendor body.
- Prices are a formula (kind, glass, size, shape, coating), set so that the trade-offs of a real catalog remain:
  a coating costs, an asphere costs about nine singlets, a kinematic mount about two and a half fixed ones.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, cast

import yaml

from . import catalog

VENDOR = "Generic"
SEED = 1
VERSION = 2  # the generator's version: the series a part added now carries (source.generator)
FIRST = 1  # the first series: the 275 parts of version 1, which no later version may change (first_series())
DIRECTORY = catalog.CATALOG_DIR / "generic"
GENERATOR = "optomech.parts.generic"  # this module, as source.generator and the header name it
HEADER = ("# Generated by " + GENERATOR + " (version {version}, seed {seed}): a synthetic part, not a vendor's.\n"
          "# Do not edit: change the generator and run `optomech generic --write`.\n")

# glass: (code in the part number, price factor, band of the uncoated glass in nm, name in a description)
GLASSES = {"N-BK7": ("", 1.0, [350, 2000], "N-BK7"),
           "FUSED_SILICA": ("Q", 3.0, [200, 2100], "UV fused silica"),
           "N-SF11": ("H", 1.6, [420, 2300], "N-SF11")}
# coating: (band in nm or None for the bare glass, design wavelength in nm, name)
COATINGS: dict[str, tuple[list[int] | None, float, str]] = {"": (None, 587.6, "uncoated"),
            "A": ([350, 700], 587.6, "A: broadband AR 350-700 nm"),
            "B": ([650, 1050], 780.0, "B: broadband AR 650-1050 nm"),
            "C": ([1050, 1700], 1310.0, "C: broadband AR 1050-1700 nm"),
            "U": ([245, 400], 355.0, "U: broadband AR 245-400 nm")}  # second series: fused silica only
AR_RESIDUAL = 0.005  # reflectance per face of every AR coating inside its band (`optical.ar_reflectance`)
MIN_RADIUS_PER_DIAMETER = 0.6
EDGE = {25.4: 2.0, 12.7: 1.5, 50.8: 3.0}  # least edge thickness of a positive lens
NEGATIVE_CENTRE = {25.4: 3.0, 12.7: 2.0, 50.8: 5.0}
LONGEST_RADIUS = {25.4: 330.0, 12.7: 80.0, 50.8: 330.0}


def index(material: str, wavelength_nm: float) -> float:

    from .materials import refractive_index

    return float(refractive_index(material, wavelength_nm / 1000.0))


def tooling(seed: int = SEED) -> list[float]:
    """The radii the lenses are ground on: a geometric ladder from 7.6 mm, each rung moved by up to 5% by the seed
    and rounded to 0.05 mm."""
    rng, out, r = random.Random(seed), [], 7.6
    while r < 330.0:
        out.append(round(round(r * (1 + (2 * rng.random() - 1) * 0.05) / 0.05) * 0.05, 2))
        r *= 1.19
    return out


def _sag(radius: float, r: float, conic: float = 0.0) -> float:
    c = 1.0 / radius
    return c * r * r / (1 + math.sqrt(1 - (1 + conic) * c * c * r * r))


def paraxial(r1: float, r2: float, t: float, n: float) -> tuple[float, float]:
    """(effective, back) focal length of a thick lens in air; the back one is from the second vertex."""
    c1, c2 = (0.0 if math.isinf(r) else 1.0 / r for r in (r1, r2))
    power = (n - 1) * (c1 - c2 + (n - 1) * t * c1 * c2 / n)
    return 1 / power, (1 - (n - 1) * t * c1 / n) / power


def _part(seed: int, number: str, kind: str, description: str, *, price: float, note: str, version: int = FIRST,
          **specs: dict) -> dict:
    """Wrap each prescription in the same catalog fields, preserving its section order for YAML. `version` is the
    generator version that added the part (its series): FIRST for the first 275, VERSION for those added since."""
    source = {"synthetic": True, "generator": f"{GENERATOR} {version}", "seed": seed,
              "note": "Synthetic part: this record is its definition, so there is no vendor drawing, STEP body or "
                      "item page to check it against, and it cannot be ordered. " + note}
    return {"part_number": number, "vendor": VENDOR, "description": description, "kind": kind, **specs,
            "commercial": {"price_usd": round(price, 2)}, "source": source}


# ---------------------------------------------------------------- lenses


_SHAPES = {"PX": "plano-convex", "PC": "plano-concave", "BX": "biconvex", "MX": "positive meniscus",
           "CC": "biconcave"}
SIZE_PRICE = {12.7: 0.92, 25.4: 1.0, 50.8: 2.4}  # an optic's price against its 25.4 mm twin
_SHAPE_PRICE = {"PX": 1.0, "PC": 1.0, "BX": 1.05, "MX": 1.1, "CC": 1.05}
_COAT_PRICE = {"": 1.0, "A": 1.45, "B": 1.45, "C": 1.45, "U": 1.7}


def _lens(shape: str, diameter: float, radius: float, glass: str, coat: str, seed: int, back: float | None = None,
          version: int = FIRST) -> dict:
    """A singlet: plano-convex (PX), plano-concave (PC), biconvex (BX), biconcave (CC), or a positive meniscus (MX)
    whose concave back face is ground on the tool `back`."""
    code, glass_price, bare_band, glass_name = GLASSES[glass]
    band, design_nm, coating = COATINGS[coat]
    half = diameter / 2
    if shape in ("PC", "CC"):
        r1, r2, t = -radius, (radius if shape == "CC" else math.inf), NEGATIVE_CENTRE[diameter]
        edge = t + _sag(radius, half) * (2 if shape == "CC" else 1)
    elif shape == "MX":
        assert back is not None and back > radius
        r1, r2 = radius, back
        sags = _sag(radius, half) - _sag(back, half)
        t = math.ceil((sags + EDGE[diameter]) * 10 - 1e-9) / 10
        edge = t - sags
    else:
        r1, r2 = radius, (-radius if shape == "BX" else math.inf)
        sags = _sag(radius, half) * (2 if shape == "BX" else 1)
        t = math.ceil((sags + EDGE[diameter]) * 10 - 1e-9) / 10
        edge = t - sags
    efl, bfl = paraxial(r1, r2, t, index(glass, design_nm))
    label = round(abs(paraxial(r1, r2, t, index(glass, 587.6))[0]))  # the same for every coating of one lens
    price = 23.0 * glass_price * (1 + 0.12 * diameter / radius) * SIZE_PRICE[diameter] \
        * _SHAPE_PRICE[shape] * _COAT_PRICE[coat]
    return _part(seed, f"G{shape}{int(diameter)}{code}-{label:03d}" + (f"-{coat}" if coat else ""), "lens",
        f"{glass_name} {_SHAPES[shape]} lens, {diameter:g} mm diameter, f = {efl:.1f} mm, "
        + ("uncoated" if not coat else f"AR coated {cast(list[int], band)[0]}-{cast(list[int], band)[1]} nm"),
        optical={"wavelength_range_nm": list(band or bare_band), "coating": coating if coat else f"uncoated {glass_name}",
                 **({"ar_reflectance": AR_RESIDUAL} if coat else {}),
                 "r1": r1, "r2": r2, "thickness": round(t, 2), "material": glass,
                 "clear_aperture": round(0.9 * diameter, 2)},
        mechanical={"diameter": diameter, "edge_thickness": round(edge, 2)},
        nominal={"wavelength_nm": design_nm, "efl": round(efl, 2), "bfl": round(bfl, 2)},
        price=price,
        note=(f"Ground on the {radius:g} mm tool of the seeded tooling list" if back is None else
              f"Ground on the {radius:g} and {back:g} mm tools of the seeded tooling list")
             + f"; focal lengths are the thick-lens paraxial values at {design_nm:g} nm.",
        version=version)


def _asphere(diameter: float, radius: float, coat: str, seed: int, version: int = FIRST) -> dict:
    glass = "N-BK7"
    band, design_nm, coating = COATINGS[coat]
    assert band is not None  # every asphere is coated
    n = index(glass, design_nm)
    conic = round(-n * n, 6)
    t = math.ceil((_sag(radius, diameter / 2, conic) + EDGE[diameter]) * 10 - 1e-9) / 10
    efl = radius / (n - 1)
    label = round(radius / (index(glass, 587.6) - 1))
    na = math.sin(math.atan(0.45 * diameter / efl))
    return _part(seed, f"GAS{int(diameter)}-{label:03d}-{coat}", "lens",
        f"N-BK7 plano-hyperbolic asphere, {diameter:g} mm diameter, f = {efl:.1f} mm, NA {na:.2f}, "
        f"AR coated {band[0]}-{band[1]} nm",
        optical={"wavelength_range_nm": list(band), "coating": coating, "ar_reflectance": AR_RESIDUAL,
                 "r1": math.inf, "r2": -radius, "conic2": conic,
                 "thickness": round(t, 2), "material": glass, "clear_aperture": round(0.9 * diameter, 2)},
        mechanical={"diameter": diameter, "edge_thickness": round(t - _sag(radius, diameter / 2, conic), 2)},
        nominal={"wavelength_nm": design_nm, "efl": round(efl, 3), "bfl": round(efl, 3)},
        price=23.0 * 9.0 * SIZE_PRICE[diameter],
        note=f"Flat face (r1) towards the collimated beam, hyperboloid of conic -n^2 at {design_nm:g} nm "
             "towards the focus: no spherical aberration on axis at that wavelength. The back focal "
             "length is from the curved vertex and equals the focal length.",
        version=version)


def _lenses(seed: int) -> list[dict]:
    out, tools = [], tooling(seed)
    for diameter in (25.4, 12.7):
        big = diameter > 20
        radii = [r for r in tools if MIN_RADIUS_PER_DIAMETER * diameter <= r <= LONGEST_RADIUS[diameter]]
        for i, r in enumerate(radii):
            out.append(_lens("PX", diameter, r, "N-BK7", "", seed))
            if i % 2 == 0:
                out += [_lens("PX", diameter, r, "N-BK7", coat, seed) for coat in (("A", "B") if big else ("B",))]
            if big and i % 4 == 0:
                out.append(_lens("PX", diameter, r, "N-BK7", "C", seed))
            if i % (2 if big else 3) == 1 and r <= 165:
                out.append(_lens("PC", diameter, r, "N-BK7", "", seed))
            if big and i % 2 == 0 and r >= 20:
                out.append(_lens("BX", diameter, r, "N-BK7", "", seed))
            if big and i % 2 == 1:
                out.append(_lens("PX", diameter, r, "FUSED_SILICA", "", seed))
            if big and i % 3 == 0:
                out.append(_lens("PX", diameter, r, "N-SF11", "", seed))
        steep = [r for r in tools if r >= 0.75 * diameter]  # NA about 0.3 at the first of them
        for r in ((steep[0], steep[2]) if not big else (steep[1],)):
            out += [_asphere(diameter, r, coat, seed) for coat in ("A", "B")]
    return out


def _cylinder(size: float, radius: float, seed: int, coat: str = "A", negative: bool = False,
              version: int = FIRST) -> dict:
    """A plano-convex cylindrical lens, square (`size` along the curve and along the cylinder axis), N-BK7, coated A:
    curved along its width, flat face last; centre thickness from the least edge thickness, as a round singlet. A
    `negative` one is plano-concave (GCN), its concave face first and its centre thickness that of a round one."""
    glass = "N-BK7"
    band, design_nm, coating = COATINGS[coat]
    assert band is not None  # coated
    sag = _sag(radius, size / 2)
    if negative:
        r1, t = -radius, NEGATIVE_CENTRE[size]
        edge = t + sag
    else:
        r1, t = radius, math.ceil((sag + EDGE[size]) * 10 - 1e-9) / 10
        edge = t - sag
    efl, bfl = paraxial(r1, math.inf, t, index(glass, design_nm))
    label = round(abs(paraxial(r1, math.inf, t, index(glass, 587.6))[0]))
    return _part(seed, f"GC{'N' if negative else 'Y'}{int(size)}-{label:03d}-{coat}", "lens",
        f"N-BK7 plano-{'concave' if negative else 'convex'} cylindrical lens, {size:g} x {size:g} mm, "
        f"f = {efl:.1f} mm, AR coated {band[0]}-{band[1]} nm",
        optical={"wavelength_range_nm": list(band), "coating": coating, "ar_reflectance": AR_RESIDUAL,
                 "r1": r1, "r2": math.inf, "thickness": round(t, 2), "material": glass,
                 "cylinder_deg": 90, "size": [size, size]},
        mechanical={"edge_thickness": round(edge, 2)},
        nominal={"wavelength_nm": design_nm, "efl": round(efl, 2), "bfl": round(bfl, 2)},
        price=23.0 * 1.6 * (1 + 0.12 * size / radius) * SIZE_PRICE[size] * 1.45,
        note=f"Ground on the {radius:g} mm tool of the seeded tooling list, curved along its width "
             f"(cylinder_deg 90: the curve stands up, a horizontal line {'source' if negative else 'focus'}); "
             "the whole outline passes "
             f"light. Focal lengths are the thick-lens paraxial values at {design_nm:g} nm in the "
             "curved plane.",
        version=version)


def _cylinders(seed: int) -> list[dict]:
    """Cylindrical lenses, 25.4 and 12.7 mm square, on every third rung of the tooling list from 1.5 x the size
    (focal lengths of about 3 to 40 sizes), for a light sheet or a one-axis expander."""
    out = []
    for size in (25.4, 12.7):
        radii = [r for r in tooling(seed) if 1.5 * size <= r <= LONGEST_RADIUS[size]]
        out += [_cylinder(size, r, seed) for r in radii[::3]]
    return out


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


# ---------------------------------------------------------------- single-mode fibres


# code: (cutoff drawn in this range, nm; the single-mode band as multiples of the cutoff; what it is for)
_FIBERS = {"B": ((395, 420), (1.07, 1.45), "blue-green"),
           "R": ((535, 585), (1.07, 1.40), "red"),
           "N": ((690, 720), (1.07, 1.38), "near infrared"),
           "W": ((606, 625), (1.05, 1.72), "broadband visible to near infrared"),
           "I": ((870, 900), (1.06, 1.70), "1 um to 1.6 um"),
           "T": ((1150, 1220), (1.07, 1.40), "telecom")}
FIBER_NA = (0.115, 0.150)  # the NA is drawn in this range; the core radius follows from it and the cutoff


def _fibers(seed: int) -> list[dict]:
    """Single-mode step-index fibres, one per band (_FIBERS): a seeded cutoff and NA, so a core radius
    a = 2.405 lambda_c / (2 pi NA), and the mode field diameter fiber.py's model gives (Marcuse's fit) stated at two
    wavelengths of the band, as a vendor states it. The model fitted to those two points (fiber.fit) is the fibre
    the engine uses; it agrees with these numbers to the rounding of the MFD."""
    from .fiber import V_CUTOFF, mfd_um

    rng, out = random.Random(f"fibers {seed}"), []
    for code, ((c_lo, c_hi), (b_lo, b_hi), use) in _FIBERS.items():
        cutoff = round(rng.uniform(c_lo, c_hi))
        na = round(rng.uniform(*FIBER_NA), 3)
        radius = V_CUTOFF * cutoff * 1e-3 / (2 * math.pi * na)  # um
        band = [int(math.ceil(b_lo * cutoff / 10) * 10), int(math.floor(b_hi * cutoff / 10) * 10)]
        points = [round(band[0] + f * (band[1] - band[0]), -1) for f in (0.2, 0.8)]
        out.append(_part(seed, f"GSM{code}-{cutoff}", "fiber",
            f"Single-mode fibre, {band[0]}-{band[1]} nm ({use}), cutoff {cutoff} nm, 125 um cladding",
            optical={"wavelength_range_nm": band, "cutoff_nm": cutoff, "na": na,
                     "core_diameter_um": round(2 * radius, 2),
                     "mode_field_diameter_um": [{"wavelength_nm": int(w), "value": round(mfd_um(radius, cutoff, w), 2),
                                                 "tolerance": 0.5} for w in points]},
            mechanical={"cladding_diameter": 0.125, "coating_diameter": 0.245},
            price=2.5 + 2500.0 / cutoff,
            note="A step-index fibre: the core, NA and cutoff are its definition and the MFD points what "
                 "Marcuse's fit gives for them (1/e^2 intensity diameter). The price is per metre. A fibre "
                 "is the mode of a detector's face (`fiber: PART`), not a part on the table."))
    return out


# ---------------------------------------------------------------- detectors and beam dumps


# part number: (housing diameter, sensitive (or absorbing) diameter, housing depth behind the face, band in nm, price)
_PHOTODIODES = {"GPD25-10": (25.4, 10.0, 8.0, [350, 1100], 96.0),
                "GPD12-03": (12.7, 3.0, 6.0, [350, 1100], 72.0)}
_DUMPS = {"GBD25-20": (25.4, 20.0, 9.5, [200, 12000], 58.0)}


def _sensors(seed: int) -> list[dict]:
    """Silicon photodiode power sensors and a beam dump, round housings that the ring mounts hold (GLM-25, GLM-12):
    the housing is `mechanical.diameter` and `thickness`, behind the sensitive face; `optical.clear_aperture` is
    the sensitive (or absorbing) area, and the ring around it, out to the housing, stops light (a detector counts
    only what lands inside it)."""
    out = []
    for pn, (diameter, area, depth, band, price) in _PHOTODIODES.items():
        out.append(_part(seed, pn, "detector",
            f"Silicon photodiode power sensor, {area:g} mm sensitive diameter, {band[0]}-{band[1]} nm, "
            f"{diameter:g} mm housing",
            optical={"wavelength_range_nm": list(band), "coating": "silicon, AR coated window",
                     "clear_aperture": area},
            mechanical={"diameter": diameter, "thickness": depth},
            price=price,
            note=f"The sensitive area is the {area:g} mm disc at the front of the housing (the element's "
                 "position, its axis the way the light must travel); the housing's face around it stops "
                 "light, and its body lies behind the face. It measures power: no responsivity curve "
                 "is modelled."))
    for pn, (diameter, area, depth, band, price) in _DUMPS.items():
        out.append(_part(seed, pn, "block",
            f"Beam dump, {area:g} mm absorbing aperture, {band[0]}-{band[1]} nm, {diameter:g} mm housing",
            optical={"wavelength_range_nm": list(band), "coating": "black anodized absorber",
                     "clear_aperture": area},
            mechanical={"diameter": diameter, "thickness": depth},
            price=price,
            note=f"Absorbs what enters its {area:g} mm aperture; the housing's face around it stops the "
                 "rest. Neither reflects or scatters in the trace."))
    return out


# ---------------------------------------------------------------- pinholes and irises


# Pinholes: a hole in a thin disc that the 25.4 mm ring mount (GLM-25) holds. Hole diameters in um; the part number
# is the hole in um. A spatial filter or a confocal's pinhole is chosen from these.
_PINHOLE_HOLES_UM = (10, 20, 30, 50, 75, 100, 150, 200, 300)
_PINHOLE_DISC = (25.4, 1.5)  # disc diameter and thickness, mm
# Irises: part number: (housing diameter, opening range [min, max], housing depth, price). Each in the ring mount of
# its housing's diameter (GLM-25, GLM-12); the scene sets how far it is open (`opening`).
_IRISES = {"GID25": (25.4, (0.8, 20.0), 6.0, 52.0),
           "GID12": (12.7, (0.6, 9.0), 4.5, 44.0)}


def _apertures(seed: int) -> list[dict]:
    """Pinholes (a fixed hole, `optical.hole_diameter`) and irises (an opening the scene sets within
    `optical.hole_range`): blocks whose hole passes light while the rest of the part stops it. Both are thin round
    housings that the ring mounts hold, as the photodiodes are (_sensors)."""
    out = []
    disc, depth = _PINHOLE_DISC
    for um in _PINHOLE_HOLES_UM:
        out.append(_part(seed, f"GPH25-{um:03d}", "block",
            f"Precision pinhole, {um} um hole in a {disc:g} mm disc, 200-12000 nm",
            optical={"wavelength_range_nm": [200, 12000], "coating": "blackened stainless steel foil",
                     "hole_diameter": um / 1000},
            mechanical={"diameter": disc, "thickness": depth},
            price=38.0 + 160.0 / um ** 0.5,
            note=f"A {um} um hole in a {disc:g} mm disc {depth:g} mm thick: light through the hole "
                 "passes, the disc around it stops the rest. The hole is an edge in the trace: no "
                 "diffraction at it (the traced field's power through it is not taken)."))
    for pn, (diameter, (lo, hi), depth, price) in _IRISES.items():
        out.append(_part(seed, pn, "block",
            f"Iris diaphragm, {lo:g} to {hi:g} mm opening, {diameter:g} mm housing",
            optical={"wavelength_range_nm": [200, 12000], "coating": "black anodized leaves",
                     "hole_range": [lo, hi]},
            mechanical={"diameter": diameter, "thickness": depth},
            price=price,
            note=f"The scene sets its opening ({lo:g} to {hi:g} mm, `opening`): light through it passes, "
                 f"the leaves and the housing face out to {diameter:g} mm stop the rest. The opening is "
                 "round (no leaf polygon)."))
    return out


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


# ---------------------------------------------------------------- acousto-optic cells


# The sound in each cell: (m/s, crystal index, what it is). TeO2's slow shear wave makes a deflector of wide angle.
_SOUND = {"T": (4200.0, 2.26, "TeO2, longitudinal"), "Q": (5960.0, 1.45, "fused silica, longitudinal"),
          "S": (650.0, 2.26, "TeO2, slow shear")}
# AOMs: (sound, band code, centre frequency drawn in MHz, clear aperture drawn in mm, peak efficiency drawn, price)
_AOMS = (("T", "V", (80, 130), (1.5, 2.5), (0.80, 0.88), 1150.0),
         ("T", "N", (80, 130), (2.0, 3.0), (0.82, 0.90), 1180.0),
         ("Q", "N", (110, 200), (1.0, 2.0), (0.75, 0.85), 1320.0))
_AOD = ("S", "N", (80, 120), (6.0, 8.0), (0.60, 0.72), 2450.0)
AOM_Q = (8.0, 12.0)  # Klein and Cook's Q at the band's shortest wavelength, drawn: deep in the Bragg regime
AOM_HOUSING = 25.4  # the cells' housing is round, for the housing clamp (GHC-25)


def _acousto_optics(seed: int) -> list[dict]:
    """Acousto-optic cells in round 25.4 mm housings for the housing clamp (GHC-25): three AOMs (TeO2 for each band,
    fused silica for the near infrared) and a TeO2 slow-shear AOD, each with a seeded centre frequency, clear aperture
    and peak efficiency. An AOM's interaction length gives a seeded Klein-Cook Q (2 pi lambda L / (n Lambda^2)) at the
    band's shortest wavelength; the AOD's sets its half-power RF band (its centre frequency +-25%) at the band's
    centre (L = 1.77 n v^2 / (lambda f df), isotropic Bragg diffraction). The housing is 10 mm longer than L."""
    rng, out = random.Random(f"acousto-optics {seed}"), []
    for i, (sound, band_code, (f_lo, f_hi), (a_lo, a_hi), (e_lo, e_hi), price) in enumerate((*_AOMS, _AOD)):
        deflector = i == len(_AOMS)
        v, n, what = _SOUND[sound]
        band = _BANDS[band_code]
        fc = 5 * round(rng.uniform(f_lo, f_hi) / 5)
        aperture = round(rng.uniform(a_lo, a_hi), 1)
        eta = round(rng.uniform(e_lo, e_hi), 2)
        period = v / (fc * 1e3)  # mm
        if deflector:
            df = 0.5 * fc
            lam = (band[0] + band[1]) / 2 * 1e-9  # m
            length = round(1.77 * n * v ** 2 / (lam * fc * 1e6 * df * 1e6) * 1e3, 2)  # mm
            rf_band = [fc - df / 2, fc + df / 2]
        else:
            q = rng.uniform(*AOM_Q)
            length = min(max(round(2 * q * n * period ** 2 / (2 * math.pi * band[0] * 1e-6)) / 2, 3.0), 25.0)
            rf_band = [round(0.85 * fc), round(1.15 * fc)]
        housing = float(math.ceil(length + 10))
        name = "deflector" if deflector else "modulator"
        pn = f"GAO{'D' if deflector else 'M'}{fc}{sound}-{band_code}"
        out.append(_part(seed, pn, "aom",
            f"Acousto-optic {name}, {what}, {fc} MHz, {aperture:g} mm aperture, {band[0]}-{band[1]} "
            f"nm, {AOM_HOUSING:g} mm x {housing:g} mm housing",
            optical={"wavelength_range_nm": list(band), "coating": f"AR coated, {band[0]}-{band[1]} nm",
                     "rf_mhz": float(fc), "rf_band_mhz": [float(rf_band[0]), float(rf_band[1])],
                     "acoustic_velocity_m_s": v, "crystal_index": n, "interaction_length": length,
                     "efficiency": eta, "clear_aperture": aperture},
            mechanical={"diameter": AOM_HOUSING, "thickness": housing},
            price=price,
            note=f"The sound ({v:g} m/s) crosses the aperture along the housing's x; the light passes along "
                 f"z through {length:g} mm of it. Efficiency is the first order's at the Bragg angle at "
                 "full RF power, the same at every wavelength of the band; a scene may set a lower one. "
                 "The light keeps its frequency in the trace. The housing is the body, centred on the "
                 "element's position."))
    return out


# ---------------------------------------------------------------- hardware


POST_LENGTHS = (25, 40, 60, 80, 100)
HOLDER_HEIGHTS = (25, 40, 60, 80)


def _clamps(seed: int) -> list[dict]:
    """A clamp holder for the rectangular lenses (the generated cylinders), on the same posts: two arms that close on
    the lens's top and bottom edges, two rods beside it, the post under the bottom arm at the rod end (part frame of
    audit.CLAMP_FRAME for `style: clamp`)."""
    return [_part(seed, "GCH-25", "mount",
        "Clamp holder for rectangular lenses up to 27 mm tall, M4 counterbore",
        mechanical={"style": "clamp", "max_optic_height": 27.0, "base_height": 9.0, "top_height": 6.0,
                    "seat_x": -3.5, "seat_y": 10.0, "body_x": [-10.0, 5.0], "body_y": [-10.0, 30.0],
                    "rods": {"x": [-9.0, -3.0], "y": [-9.0, 9.0]}, "width": 40.0, "thickness": 15.0},
        price=48.0,
        note="The lens rests on the bottom arm 9 mm above the post's top with its near side 10 mm "
             "from the post axis, its mid-plane 3.5 mm behind it; the top arm closes on it. A fixed "
             "holder: no tilt adjustment.")]


def _hardware(seed: int) -> list[dict]:
    def part(pn, description, kind, mechanical, price, note):
        return _part(seed, pn, kind, description, mechanical=mechanical, price=price, note=note)

    out = [part(f"GP-{length}", f"Optical post, 12.7 mm diameter, {length} mm long, M4 stud and M6 tap", "post",
                {"length": float(length), "diameter": 12.7}, 4.4 + 0.03 * length, "A plain cylinder.") for length in POST_LENGTHS]
    out += [part(f"GH-{height}", f"Post holder for 12.7 mm posts, thumbscrew, L = {height} mm", "post_holder",
                 {"height": float(height), "bore_depth": float(height - 6), "diameter": 24.0, "bore_diameter": 12.8,
                  "direct_bolt_clearance_mm": 0.25}, 7.4 + 0.03 * height,
                 "The bore stops 6 mm above the bottom face. The direct M6 bolt has 0.25 mm radial clearance. "
                 "The thumbscrew is not modelled.")
            for height in HOLDER_HEIGHTS]
    out.append(part("GB-60", "Mounting base, 24 mm x 60 mm x 8 mm, slotted", "base",
                    {"thickness": 8.0, "width": 24.0, "length": 60.0, "hole_from_end": 12.0, "reach_min": 18.0, "reach_max": 42.0},
                    5.6, "The holder hole is 12 mm from the closed end; the slot takes an M6 bolt 18 to 42 mm from it."))
    # fixed ring mounts: the optic sits mid-body over the post
    out.append(part("GLM-25", "Lens mount with retaining ring for 25.4 mm optics, M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 21.0, "width": 32.0, "thickness": 12.0,
                     "max_optic_thickness": 10.0, "clear_aperture": 23.0}, 16.4, "A fixed mount: no tilt adjustment."))
    out.append(part("GLM-12", "Lens mount with retaining ring for 12.7 mm optics, M4 tap", "mount",
                    {"optic_diameter": 12.7, "axis_height": 15.0, "width": 19.0, "thickness": 9.0,
                     "max_optic_thickness": 7.0, "clear_aperture": 11.5}, 16.9, "A fixed mount: no tilt adjustment."))
    for label, diameter, height, width, thickness, optic_t, clear, price in (
        (12, 12.7, 18., 20., 8., 7., 11.5, 79.), (25, 25.4, 25., 34., 11., 10., 23., 92.),
    ):
        xy = {"style": "xy", "optic_diameter": diameter, "axis_height": height, "width": width,
              "thickness": thickness, "max_optic_thickness": optic_t, "clear_aperture": clear,
              "xy_travel": {"transverse_mm": .5, "vertical_mm": .5, "setting_error_mm": .005,
                            "back_thickness_mm": 3., "guide_land_mm": 2., "back_aperture_mm": clear+1.6,
                            "foot_height_mm": 3., "foot_clearance_mm": .75}}
        out.append(part(f"GXY-{label}", f"Transverse two-axis carrier for {diameter:g} mm optics, M4 tap", "mount",
                        xy, price,
                        "A retaining ring moves ±0.5 mm along the local transverse and vertical axes. "
                        "The rear guide and the M4 foot stay fixed. The adjustment repeatability half-width is 0.005 mm."))
        xyz = dict(xy, style="xyz",
                   axial_travel={"axial_mm": .5, "setting_error_mm": .005, "rail_height_mm": 3.})
        out.append(part(f"GXYZ-{label}", f"Three-axis translation carrier for {diameter:g} mm optics, M4 tap",
                        "mount", xyz, price+45.,
                        "The XY guide slides on a fixed axial rail. The ring travels ±0.5 mm on each local axis "
                        "with 0.005 mm setting error half-width. Positive axial_mm follows the optic axis."))
    out.append(part("GAX-12", "Axial translation carrier for 12.7 mm optics, M4 tap", "mount",
                    {"style": "axial", "optic_diameter": 12.7, "axis_height": 18., "width": 20.,
                     "thickness": 8., "max_optic_thickness": 7., "clear_aperture": 11.5,
                     "axial_travel": {"axial_mm": .5, "setting_error_mm": .005, "rail_height_mm": 3.}}, 65.,
                    "The retaining ring travels ±0.5 mm along the optic axis. Positive axial_mm follows the "
                    "element axis. The M4 rail stays fixed. Setting error half-width is 0.005 mm."))
    # kinematic mounts: front-loading, the front plate turns with the optic
    out.append(part("GKM-25", "Kinematic mirror mount for 25.4 mm optics, two adjusters", "mount",
                    {"optic_diameter": 25.4, "axis_height": 24.0, "width": 46.0, "thickness": 20.0, "seat_depth": 6.5,
                     "post_offset": 15.0, "adjust_range_deg": 3.5, "front_plate_thickness": 8.0,
                     "gimbal_clearance_mm": 3.2, "clear_aperture": 23.5,
                     "max_optic_thickness": 6.5},
                    41.5, "Adjusters give +/-3.5 degrees; their knobs are not modelled."))
    out.append(part("GKM-12", "Kinematic mirror mount for 12.7 mm optics, two adjusters", "mount",
                    {"optic_diameter": 12.7, "axis_height": 16.0, "width": 30.0, "thickness": 16.0, "seat_depth": 6.5,
                     "post_offset": 12.0, "adjust_range_deg": 3.5, "front_plate_thickness": 6.5,
                     "gimbal_clearance_mm": 2.2, "clear_aperture": 11.5,
                     "max_optic_thickness": 6.5},
                    39.5, "Adjusters give +/-3.5 degrees; their knobs are not modelled."))
    out.append(part("GCM-25", "Platform mount for 25.4 mm beamsplitter cubes, M4 tap", "mount",
                    {"style": "platform", "optic_diameter": 25.4, "axis_height": 20.0, "width": 36.0, "thickness": 36.0,
                     "height": 7.3}, 52.0, "The cube stands on the platform; axis_height is to the cube centre."))
    out.append(part("GCM-12", "Platform mount for 12.7 mm beamsplitter cubes, M4 tap", "mount",
                    {"style": "platform", "optic_diameter": 12.7, "axis_height": 12.35, "width": 24.0,
                     "thickness": 24.0, "height": 6.0}, 41.0,
                    "The cube stands on the platform; axis_height is to the cube centre."))
    # a rotation mount for polarizers and waveplates, and a clamp for a long cylindrical housing (a Faraday rotator)
    out.append(part("GRM-25", "Rotation mount for 25.4 mm optics, 360 degrees graduated in 2 degrees, retaining ring, "
                    "M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 25.0, "width": 40.0, "thickness": 14.0,
                     "max_optic_thickness": 6.0, "clear_aperture": 22.5, "rotates": True}, 58.0,
                    "The optic turns in it about its axis (a polarizer's transmission axis, a waveplate's fast axis); "
                    "the axis itself is fixed: no tilt adjustment."))
    out.append(part("GHC-25", "Housing clamp for 25.4 mm cylindrical housings up to 40 mm long, M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 22.0, "width": 36.0, "thickness": 20.0,
                     "max_optic_thickness": 40.0, "clear_aperture": 23.0}, 26.0,
                    "A V-clamp: the housing lies in it, centred over the post. A fixed mount: no tilt adjustment."))
    for x, y in ((450, 300), (600, 450)):
        out.append(part(f"GT-{y // 10}{x // 10}", f"Aluminium breadboard, {y} mm x {x} mm x 12.7 mm, M6 taps", "breadboard",
                        {"size": [x, y], "thickness": 12.7, "pitch": 25.0, "hole_inset": 12.5}, 0.0017 * x * y,
                        "M6 holes on 25 mm centres, the first 12.5 mm from each edge."))
    return out


# ---------------------------------------------------------------- prisms


PRISM_GLASSES = {"N-BK7": "B", "N-SF11": "H"}
EQUILATERAL_SIDE = 25.0
WEDGE_DEG = ((0.4, 0.6), (0.9, 1.1), (1.8, 2.2), (3.6, 4.4))  # the wedge angles are drawn in these ranges
WEDGE_SIZE, WEDGE_CENTRE = 25.4, 5.0  # a square plate and its thickness at the middle
DOVE_APERTURE = 10.0
ANAMORPHIC_APEX_DEG = ((21.0, 24.0), (29.0, 32.0))
ANAMORPHIC_FACE, ANAMORPHIC_HEIGHT, ANAMORPHIC_NM = 10.0, 12.0, 780.0


def _centred(points: list[tuple[float, float]]) -> list[list[float]]:
    """An outline moved so that the middle of its bounding box is [0, 0], rounded to 0.1 um."""
    a0, a1 = min(p[0] for p in points), max(p[0] for p in points)
    b0, b1 = min(p[1] for p in points), max(p[1] for p in points)
    return [[round(a - (a0 + a1) / 2, 4) + 0.0, round(b - (b0 + b1) / 2, 4) + 0.0] for a, b in points]


def _prism_record(pn: str, description: str, optical: dict, nominal: dict, price: float, note: str, seed: int,
                  version: int = FIRST) -> dict:
    pts = optical["profile"]
    size = [round(max(p[i] for p in pts) - min(p[i] for p in pts), 3) for i in (0, 1)]
    return _part(seed, pn, "prism",
        description,
        optical=optical,
        mechanical={"size": [*size, optical["height"]]},
        nominal=nominal,
        price=price,
        note="The profile is the outline seen from above at roll 0 (a along the element axis, b to "
             "its left), centred on the middle of its bounding box: the element's position. " + note,
        version=version)


def _prisms(seed: int) -> list[dict]:
    """Equilateral dispersing prisms in two glasses, wedge plates at seeded small angles, a dove prism and two
    anamorphic prisms (one apex each, sold singly and used in pairs), and the prism table they stand on (GPT-25)."""
    rng, out = random.Random(f"prisms {seed}"), []
    s = EQUILATERAL_SIDE
    for glass, code in PRISM_GLASSES.items():
        n = index(glass, 587.6)
        deviation = math.degrees(2 * math.asin(n / 2) - math.pi / 3)  # at minimum deviation, apex 60 degrees
        out.append(_prism_record(
            f"GEP25-{code}", f"Equilateral dispersing prism, {GLASSES[glass][3]}, 25 mm faces, 25 mm tall, uncoated",
            {"wavelength_range_nm": list(GLASSES[glass][2]), "coating": f"uncoated {GLASSES[glass][3]}",
             "profile": _centred([(-s / 2, 0.0), (s / 2, 0.0), (0.0, s * math.sqrt(3) / 2)]), "height": 25.0,
             "material": glass, "ground_faces": [1]},
            {"wavelength_nm": 587.6, "min_deviation_deg": round(deviation, 3),
             "incidence_deg": round((deviation + 60) / 2, 3)},
            92.0 * (1.6 if code == "H" else 1.0),
            "The base (side 1, along the axis) is ground; the apex points to the left. A beam along the axis meets "
            f"side 3 at 30 degrees; turn the prism by yaw_deg = 30 - incidence_deg (minimum deviation at 587.6 nm "
            f"is {deviation:.3f} degrees, toward the base).", seed))
    for lo, hi in WEDGE_DEG:
        angle = round(rng.uniform(lo, hi), 2)
        w, t, rise = WEDGE_SIZE, WEDGE_CENTRE, math.tan(math.radians(angle)) * WEDGE_SIZE / 2
        n = index("N-BK7", 587.6)
        out.append(_prism_record(
            f"GWD25-{round(angle * 60):03d}", f"Wedge prism, {angle:g} degree wedge, N-BK7, 25.4 mm square, "
            "AR coated 350-700 nm",
            {"wavelength_range_nm": [350, 700], "coating": "A: broadband AR 350-700 nm", "ar_reflectance": AR_RESIDUAL,
             "profile": _centred([(-t / 2, -w / 2), (t / 2 - rise, -w / 2), (t / 2 + rise, w / 2), (-t / 2, w / 2)]),
             "height": w, "material": "N-BK7", "ground_faces": [1, 3]},
            {"wavelength_nm": 587.6, "wedge_deg": angle,
             "deviation_deg": round(math.degrees(math.asin(n * math.sin(math.radians(angle)))) - angle, 4)},
            64.0 * (1 + 0.05 * angle) * 1.45,
            "Side 4 (the front, square to the axis) and side 2 (the back, turned by the wedge angle) are polished, "
            "the thin and the thick edge (sides 1 and 3) ground; the thick edge is on the left, toward which the beam "
            "is deviated.", seed))
    n = index("N-BK7", 587.6)
    inside = math.pi / 4 - math.asin(math.sin(math.pi / 4) / n)  # the ray's slope inside, toward the base
    a = DOVE_APERTURE
    length = round(a * (1 + 1 / math.tan(inside)), 2)
    out.append(_prism_record(
        "GDV10", f"Dove prism, N-BK7, {a:g} mm x {a:g} mm aperture, {length:g} mm long, AR coated 350-700 nm",
        {"wavelength_range_nm": [350, 700], "coating": "A: broadband AR 350-700 nm", "ar_reflectance": AR_RESIDUAL,
         "profile": _centred([(-length / 2, -a / 2), (length / 2, -a / 2), (length / 2 - a, a / 2),
                              (-length / 2 + a, a / 2)]), "height": a, "material": "N-BK7", "ground_faces": [3]},
        {"wavelength_nm": 587.6, "length": length},
        118.0,
        "45 degree ends (sides 2 and 4); the beam reflects totally inside the base (side 1); the top (side 3) is "
        "ground. Its length makes the axis (b = 0) map onto itself at 587.6 nm, so the image is mirrored across it "
        "(left for right at roll 0) and turns by twice roll_deg.", seed))
    n = index("N-SF11", ANAMORPHIC_NM)
    for lo, hi in ANAMORPHIC_APEX_DEG:
        apex = round(rng.uniform(lo, hi), 2)
        w = ANAMORPHIC_FACE
        run = w * math.tan(math.radians(apex))
        incidence = math.degrees(math.asin(n * math.sin(math.radians(apex))))
        gain = math.cos(math.radians(apex)) / math.cos(math.radians(incidence))
        out.append(_prism_record(
            f"GAP10-{round(10 * gain * gain):02d}", f"Anamorphic prism, N-SF11, {apex:g} degree apex, {w:g} mm exit "
            f"face, AR coated 650-1050 nm; x{gain:.2f} at {ANAMORPHIC_NM:g} nm, x{gain * gain:.2f} as a pair",
            {"wavelength_range_nm": [650, 1050], "coating": "B: broadband AR 650-1050 nm", "ar_reflectance": AR_RESIDUAL,
             "profile": _centred([(0.0, 0.0), (run, 0.0), (run, w)]), "height": ANAMORPHIC_HEIGHT,
             "material": "N-SF11", "ground_faces": [1]},
            {"wavelength_nm": ANAMORPHIC_NM, "apex_deg": apex, "incidence_deg": round(incidence, 3),
             "deviation_deg": round(incidence - apex, 3), "magnification": round(gain, 4)},
            112.0,
            f"The beam enters the long face (side 3) at {incidence:.2f} degrees and leaves the exit face (side 2) "
            f"along the axis, square to it, widened {gain:.3f} times across (along b) at {ANAMORPHIC_NM:g} nm: it "
            f"arrives turned {incidence - apex:.2f} degrees toward +b from the axis. A second one turned round "
            "(roll_deg 180) behind it widens the beam again and sends it on parallel to where it came from; used "
            "backwards, the pair narrows it (a diode laser's beam made round).", seed))
    out.append(_part(seed, "GPT-25", "mount",
        "Prism table, 30 mm x 30 mm platform with a clamp arm, for prisms up to 25 mm, M4 tap",
        mechanical={"style": "platform", "optic_diameter": 25.4, "axis_height": 20.5, "width": 30.0,
                    "thickness": 30.0, "height": 8.0},
        price=46.0,
        note="The prism stands on the platform, which sits under the middle of its outline; "
             "axis_height is to the middle of a 25 mm tall prism (a prism's own height sets its "
             "axis). The clamp arm is not modelled. A fixed mount: no tilt adjustment."))
    return out


# ---------------------------------------------------------------- axicons


# The base angles of the axicons' glass cones: a ladder, each rung moved up or down by between AXICON_JITTER[0] and
# AXICON_JITTER[1] of itself by the seed and rounded to two figures (so no angle is a catalog's familiar one).
AXICON_LADDER_DEG = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
AXICON_JITTER = (0.07, 0.15)
AXICON_EDGE = 3.0  # the glass at the rim, mm: the centre is AXICON_EDGE + radius tan(alpha)
AXICON_DESIGN = {"V": 550, "N": 900}  # nm: where a band's axicons are stated to deflect by their angle
AXICON_EFFICIENCY = 0.99  # two AR-coated faces


def axicon_cones(seed: int = SEED) -> list[float]:
    """The base angles (deg) of the generated axicons' cones: AXICON_LADDER_DEG, each moved by AXICON_JITTER."""
    rng = random.Random(f"axicons {seed}")
    out = []
    for a in AXICON_LADDER_DEG:
        v = a * (1 + rng.choice((-1, 1)) * rng.uniform(*AXICON_JITTER))
        out.append(round(v, 1 - math.floor(math.log10(v))))
    return out


def _axicons(seed: int) -> list[dict]:
    """Fused silica axicons, 25.4 mm round, flat on the side the light enters and a cone of base angle alpha
    (axicon_cones(seed)) on the other, AR coated by band (_BANDS). Each is the phase plate of its cone
    (`phase: {axicon: {cone_deg, material}}`, dispersion refractive): every ray turned towards the axis by
    beta = asin(n sin alpha) - alpha, n at the band's AXICON_DESIGN wavelength. They sit in the ring mounts (GLM-25)."""
    from . import materials

    out = []
    for alpha in axicon_cones(seed):
        for band_code, band in _BANDS.items():
            design = AXICON_DESIGN[band_code]
            n = float(materials.refractive_index("fused silica", design / 1000))
            beta = math.degrees(math.asin(n * math.sin(math.radians(alpha)))) - alpha
            out.append(_part(seed, f"GAX25-{round(alpha * 10):03d}{band_code}", "phase_plate",
                f"Axicon, UV fused silica, {alpha:g} deg cone, 25.4 mm diameter, AR coated "
                f"{band[0]}-{band[1]} nm: turns the light {beta:.3g} deg towards the axis at {design} nm",
                optical={"wavelength_range_nm": list(band), "coating": f"AR coated {band[0]}-{band[1]} nm",
                         "phase": {"axicon": {"cone_deg": alpha, "material": "fused silica"}},
                         "design_wavelength_nm": float(design), "dispersion": "refractive", "reflects": False,
                         "efficiency": AXICON_EFFICIENCY, "clear_aperture": 22.86},
                mechanical={"diameter": 25.4, "thickness": round(AXICON_EDGE + 12.7 * math.tan(math.radians(alpha)), 2)},
                price=196.0 + 6.0 * alpha + (24.0 if band_code == "N" else 0.0),
                note=f"A cone of {alpha:g} deg base angle (the angle between its flat face and its cone) "
                     f"in UV fused silica, flat face towards the light: it turns each ray by "
                     f"asin(n sin alpha) - alpha = {beta:.4g} deg at {design} nm, the same at every "
                     "wavelength (the glass's dispersion is not modelled), so a collimated beam of radius "
                     "w makes a Bessel zone out to w / tan(beta). The engine treats it as a thin phase in "
                     "the plane of its flat face; the glass lies beyond it. The apex is a point (a real "
                     "tip is rounded over some tens of um)."))
    return out


# ---------------------------------------------------------------- the catalog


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


# ================================================================ the second series (generator version 2)
#
# The second series uses generator version 2 and its own seeded streams. first_series() still lists
# the original 275 records. Only their generator metadata changed when the module was renamed.


def first_series(kind: str | None = None) -> list[dict]:
    """The generated parts of the first series (generator version FIRST, 275 records), of one kind or all, in catalog
    order. Parts added by a later version are not among them, so a selection drawn from this list stays what it was
    when the catalog grows."""
    first = f"{GENERATOR} {FIRST}"
    return [r for r in catalog.list_parts(kind, VENDOR) if r["source"]["generator"] == first]


def _rungs(diameter: float, seed: int) -> list[float]:
    """The tools a round singlet of this diameter is ground on (as _lenses takes them)."""
    return [r for r in tooling(seed) if MIN_RADIUS_PER_DIAMETER * diameter <= r <= LONGEST_RADIUS[diameter]]


def _lenses2(seed: int) -> list[dict]:
    """More singlets on the same tooling: the coatings the first series left out (A and B on every rung of the 25.4
    mm plano-convex, A on the 12.7 mm ones), coated plano-concave and biconvex lenses, UV fused silica coated for the
    UV (U), positive meniscus lenses (the back on the tool five rungs up, about 2.4 x the front: the bending of least
    spherical aberration for a focusing lens), biconcave lenses, and 50.8 mm lenses for the larger ring mount
    (GLM-50)."""
    v, out = VERSION, []
    big = _rungs(25.4, seed)
    for i, r in enumerate(big):
        out += [_lens("PX", 25.4, r, "N-BK7", coat, seed, version=v) for coat in ("A", "B") if i % 2 == 1]
        if i % 4 == 2:
            out.append(_lens("PX", 25.4, r, "N-BK7", "C", seed, version=v))
        if r <= 165:
            out += [_lens("PC", 25.4, r, "N-BK7", coat, seed, version=v)
                    for coat in (("", "A", "B") if i % 2 == 0 else ("A",))]
        if r >= 20:
            out.append(_lens("BX", 25.4, r, "N-BK7", "" if i % 2 == 1 else "A", seed, version=v))
        if i % 2 == 0:
            out += [_lens("PX", 25.4, r, "FUSED_SILICA", coat, seed, version=v) for coat in ("", "U")]
        if i % 3 == 0:
            out.append(_lens("PX", 25.4, r, "N-SF11", "B", seed, version=v))
        if i % 2 == 0 and i + 5 < len(big):
            out += [_lens("MX", 25.4, r, "N-BK7", coat, seed, back=big[i + 5], version=v) for coat in ("A", "B")]
        if 34 <= r <= 165:
            out.append(_lens("CC", 25.4, r, "N-BK7", "", seed, version=v))
    for i, r in enumerate(_rungs(12.7, seed)):
        out += [_lens("PX", 12.7, r, "N-BK7", coat, seed, version=v) for coat in ("A", "B") if coat == "A" or i % 2]
        out += [_lens("PC", 12.7, r, "N-BK7", coat, seed, version=v) for coat in ("", "B") if coat or i % 3 != 1]
        out.append(_lens("BX", 12.7, r, "N-BK7", "", seed, version=v))
        if i % 2 == 0:
            out.append(_lens("PX", 12.7, r, "FUSED_SILICA", "U", seed, version=v))
        if r <= 16:
            out.append(_lens("PX", 12.7, r, "N-SF11", "B", seed, version=v))
    for i, r in enumerate(_rungs(50.8, seed)):
        out += [_lens("PX", 50.8, r, "N-BK7", coat, seed, version=v) for coat in ("", "A", "B") if coat != "B" or i % 2 == 0]
        if 40 <= r <= 165:
            out += [_lens("PC", 50.8, r, "N-BK7", coat, seed, version=v) for coat in ("", "A")]
        if r >= 60:
            out += [_lens("BX", 50.8, r, "N-BK7", coat, seed, version=v) for coat in ("", "A") if coat == "" or i % 2 == 0]
    return out


def _aspheres2(seed: int) -> list[dict]:
    """More plano-hyperbolic aspheres on the steep rungs (NA 0.2 to 0.5): other focal lengths at 25.4 and 12.7 mm, C
    coatings for 1.0 to 1.7 um, and 50.8 mm condensers."""
    v, out = VERSION, []
    for diameter, coated in ((25.4, {0: "AB", 1: "C", 2: "AB", 3: "ABC"}), (12.7, {0: "C", 1: "AB", 2: "C", 3: "AB"}),
                             (50.8, {0: "AB", 1: "AB", 2: "AB"})):
        steep = [r for r in tooling(seed) if r >= 0.75 * diameter]
        for k, coats in coated.items():
            out += [_asphere(diameter, steep[k], coat, seed, version=v) for coat in coats]
    return out


def _cylinders2(seed: int) -> list[dict]:
    """Cylindrical lenses on the rungs the first series skipped, B coated ones for the near infrared (a diode laser's
    beam), and plano-concave ones (GCN) for a one-axis Galilean expander."""
    v, out = VERSION, []
    for size in (25.4, 12.7):
        radii = [r for r in tooling(seed) if 1.5 * size <= r <= LONGEST_RADIUS[size]]
        for i, r in enumerate(radii):
            if i % 3:
                out.append(_cylinder(size, r, seed, version=v))
            if i % 2 == 0:
                out.append(_cylinder(size, r, seed, coat="B", version=v))
            if i % 2 == 0 and i < 8:
                out.append(_cylinder(size, r, seed, negative=True, version=v))
    return out


# Cemented achromatic doublets: a crown and a flint glass, the crown's front on a rung of the tooling list. The
# cemented face is chosen for the least spherical aberration of the marginal ray, the back face so that the back
# focus is the same at the two wavelengths of the coating's band (thick-lens paraxial).
ACHROMAT_GLASSES = ("N-BAK4", "N-SF8")
ACHROMAT_COLOURS = {"A": (486.1, 656.3), "B": (706.5, 1014.0)}  # nm, the colours whose foci the doublet joins
FLINT_CENTRE = {12.7: 1.5, 25.4: 2.5, 50.8: 4.0}
_ACHROMAT_R1 = {25.4: (25.0, 200.0), 12.7: (11.0, 64.0), 50.8: (60.0, 200.0)}  # the crown's front tools, mm


def focal_lengths(radii: list[float], thicknesses: list[float], indices: list[float]) -> tuple[float, float]:
    """(effective, back) focal length of spherical faces in air (a paraxial y-nu trace); the back one is from the
    last vertex."""
    ns = [1.0, *indices, 1.0]
    y, nu = 1.0, 0.0
    for i, r in enumerate(radii):
        nu -= y * (ns[i + 1] - ns[i]) * (0.0 if math.isinf(r) else 1.0 / r)
        if i < len(thicknesses):
            y += thicknesses[i] * nu / ns[i + 1]
    return -1.0 / nu, -y / nu


def _real_focus(radii: list[float], thicknesses: list[float], indices: list[float], h: float) -> float | None:
    """Where a ray parallel to the axis at height h crosses it beyond the last face, from that face's vertex (a
    meridional trace through the spheres); None where it misses a face or is reflected totally."""
    ns = [1.0, *indices, 1.0]
    z, y, dz, dy, vertex = -1.0, h, 1.0, 0.0, 0.0
    for i, r in enumerate(radii):
        if math.isinf(r):  # a flat face
            s = (vertex - z) / dz
            z, y, nz, ny = vertex, y + s * dy, -1.0, 0.0
            cos_i, eta = dz, ns[i] / ns[i + 1]
            k = 1 - eta * eta * (1 - cos_i * cos_i)
            if k < 0:
                return None
            dz, dy = eta * dz + (eta * cos_i - math.sqrt(k)) * nz, eta * dy
            vertex += thicknesses[i] if i < len(thicknesses) else 0.0
            continue
        oz, b = z - vertex - r, (z - vertex - r) * dz + y * dy
        disc = b * b - (oz * oz + y * y - r * r)
        if disc < 0:
            return None
        s = -b - math.copysign(math.sqrt(disc), r)
        z, y = z + s * dz, y + s * dy
        nz, ny = (z - vertex - r) / r, y / r  # the normal, against the ray
        cos_i, eta = -(nz * dz + ny * dy), ns[i] / ns[i + 1]
        k = 1 - eta * eta * (1 - cos_i * cos_i)
        if k < 0:
            return None
        dz, dy = eta * dz + (eta * cos_i - math.sqrt(k)) * nz, eta * dy + (eta * cos_i - math.sqrt(k)) * ny
        vertex += thicknesses[i] if i < len(thicknesses) else 0.0
    return None if dy >= 0 else z - y * dz / dy - vertex


def _achromat_design(diameter: float, r1: float, coat: str) -> tuple[float, float, float] | None:
    """(r2, r3, crown centre thickness) of the doublet on front tool r1 for the coating, or None where no buildable
    bending (no face steeper than 0.6 x the diameter) is free of marginal spherical aberration."""
    crown, flint = ACHROMAT_GLASSES
    short, long_ = ACHROMAT_COLOURS[coat]
    design = COATINGS[coat][1]
    half, steepest, t2 = diameter / 2, MIN_RADIUS_PER_DIAMETER * diameter, FLINT_CENTRE[diameter]
    n = {w: (index(crown, w), index(flint, w)) for w in (short, long_, design)}

    def shape(b: float) -> tuple[float, float, float] | None:
        r2 = -b * r1
        if -r2 < steepest or -r2 < half * 1.02:
            return None
        t1 = math.ceil((_sag(r1, half) + _sag(-r2, half) + EDGE[diameter]) * 10 - 1e-9) / 10

        def gap(c3: float) -> float:
            r3 = math.inf if c3 == 0 else 1 / c3
            return (focal_lengths([r1, r2, r3], [t1, t2], list(n[short]))[1]
                    - focal_lengths([r1, r2, r3], [t1, t2], list(n[long_]))[1])

        # thin lenses: the flint's power cancels the crown's colour (phi1 / V1 + phi2 / V2 = 0)
        v1, v2 = ((n[design][j] - 1) / (n[short][j] - n[long_][j]) for j in (0, 1))
        phi2 = -(n[design][0] - 1) * (1 / r1 - 1 / r2) * v2 / v1
        c3a = 1 / r2 - phi2 / (n[design][1] - 1)
        c3b, ga = c3a * 1.02 + 1e-4, gap(c3a)
        for _ in range(8):  # the gap is nearly linear in c3: the secant converges in a few steps
            gb = gap(c3b)
            if gb == ga:
                break
            c3a, c3b, ga = c3b, c3b - gb * (c3b - c3a) / (gb - ga), gb
        r3 = math.inf if c3b == 0 else 1 / c3b
        return (r2, r3, t1) if abs(r3) >= steepest and abs(r3) > half * 1.02 else None

    def aberration(b: float) -> float | None:
        s = shape(b)
        if s is None:
            return None
        r2, r3, t1 = s
        idx = list(n[design])
        real = _real_focus([r1, r2, r3], [t1, t2], idx, 0.4 * diameter)
        return None if real is None else real - focal_lengths([r1, r2, r3], [t1, t2], idx)[1]

    grid = [0.35 * 1.06 ** k for k in range(40)]
    values = [(b, aberration(b)) for b in grid]
    roots = []
    for (b0, a0), (b1, a1) in zip(values, values[1:]):
        if a0 is not None and a1 is not None and a0 * a1 <= 0:
            for _ in range(30):
                bm = (b0 + b1) / 2
                am = aberration(bm)
                if am is None:
                    break
                b0, a0, b1, a1 = (b0, a0, bm, am) if a0 * am <= 0 else (bm, am, b1, a1)
            roots.append((b0 + b1) / 2)
    if not roots:  # a front this steep has no buildable bending free of it: no doublet on this tool
        return None
    # of the bendings free of marginal spherical aberration, the one with the gentler faces
    s = shape(min(roots, key=lambda b: sum(abs(1 / r) for r in cast(tuple, shape(b))[:2])))
    return None if s is None else (round(s[0], 2), round(s[1], 2), s[2])


def _achromat(diameter: float, r1: float, coat: str, seed: int) -> dict | None:
    s = _achromat_design(diameter, r1, coat)
    if s is None:
        return None
    r2, r3, t1 = s
    crown, flint = ACHROMAT_GLASSES
    band, design_nm, coating = COATINGS[coat]
    assert band is not None
    t2, half = FLINT_CENTRE[diameter], diameter / 2
    radii, thicknesses = [r1, r2, r3], [t1, t2]
    efl, bfl = focal_lengths(radii, thicknesses, [index(crown, design_nm), index(flint, design_nm)])
    back = _sag(-r3, half) if r3 < 0 else -_sag(r3, half)  # how far the back face's rim lies before its vertex
    edge = t1 + t2 - _sag(r1, half) - back
    short, long_ = ACHROMAT_COLOURS[coat]
    return _part(seed, f"GAC{int(diameter)}-{round(efl):03d}-{coat}", "lens",
        f"Cemented achromatic doublet, {diameter:g} mm diameter, f = {efl:.1f} mm, {crown}/{flint}, "
        f"AR coated {band[0]}-{band[1]} nm",
        optical={"wavelength_range_nm": list(band), "coating": coating, "ar_reflectance": AR_RESIDUAL,
                 "radii": radii, "thicknesses": thicknesses, "materials": [crown, flint],
                 "clear_aperture": round(0.9 * diameter, 2)},
        mechanical={"diameter": diameter, "edge_thickness": round(edge, 2)},
        nominal={"wavelength_nm": design_nm, "efl": round(efl, 2), "bfl": round(bfl, 2)},
        price=23.0 * 3.3 * (1 + 0.06 * diameter / r1) * SIZE_PRICE[diameter],
        note=f"The crown's front is ground on the {r1:g} mm tool of the seeded tooling list. The cemented face "
             "gives the marginal ray (at 0.4 x the diameter) the least spherical aberration at "
             f"{design_nm:g} nm, and the back face makes the back focal length the same at {short:g} and "
             f"{long_:g} nm (thick-lens paraxial). Focal lengths are the thick-lens paraxial values at "
             f"{design_nm:g} nm, the back one from the last vertex; r1 faces the collimated beam.",
        version=VERSION)


def _achromats(seed: int) -> list[dict]:
    """Cemented achromatic doublets (GAC), 12.7, 25.4 and 50.8 mm, A and B coated (each its own design), the crown's
    front on the rungs of the tooling list in _ACHROMAT_R1 (B on every second rung at 50.8 mm)."""
    out = []
    for diameter, (lo, hi) in _ACHROMAT_R1.items():
        for i, r1 in enumerate(r for r in tooling(seed) if lo <= r <= hi):
            for coat in ("A", "B"):
                if coat == "B" and diameter > 40 and i % 2:
                    continue
                record = _achromat(diameter, r1, coat, seed)
                if record is not None:
                    out.append(record)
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


_BANDS2 = {**_BANDS, "W": [400, 1100], "I": [1000, 1600]}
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


# ---------------------------------------------------------------- second series: prisms


# glass: (code, band of the bare glass, name, price factor) for the 18 mm equilateral prisms and the right-angle prisms
PRISM2_GLASSES = {"N-BK7": ("B", [350, 2000], "N-BK7", 1.0), "N-SF11": ("H", [420, 2300], "N-SF11", 1.6),
                  "F2": ("F", [350, 2300], "F2", 1.3), "N-SF10": ("T", [400, 2300], "N-SF10", 1.5),
                  "fused silica": ("Q", [200, 2100], "UV fused silica", 2.2), "CaF2": ("C", [180, 8000], "CaF2", 4.0)}
EQUILATERAL2_SIDE, RIGHT_ANGLE_LEGS = 18.0, (12.0, 18.0)
WEDGE2_DEG = ((0.25, 0.35), (1.3, 1.6), (2.6, 3.2), (5.5, 6.5))
ANAMORPHIC2_APEX_DEG = ((17.0, 19.0), (25.5, 27.0))
DOVE2_APERTURE = 18.0


def _prisms2(seed: int) -> list[dict]:
    """Equilateral prisms of 18 mm in six glasses, right-angle prisms of 12 and 18 mm legs (a beam turned 90 degrees
    by total internal reflection), A- and B-coated wedges at four more seeded angles, an 18 mm dove prism and two more
    anamorphic prisms; all for the prism table (GPT-25)."""
    v, out, rng = VERSION, [], random.Random(f"prisms2 {seed}")
    s = EQUILATERAL2_SIDE
    for glass, (code, band, name, factor) in PRISM2_GLASSES.items():
        n = index(glass, 587.6)
        deviation = math.degrees(2 * math.asin(n / 2) - math.pi / 3)
        out.append(_prism_record(
            f"GEP18-{code}", f"Equilateral dispersing prism, {name}, {s:g} mm faces, {s:g} mm tall, uncoated",
            {"wavelength_range_nm": list(band), "coating": f"uncoated {name}",
             "profile": _centred([(-s / 2, 0.0), (s / 2, 0.0), (0.0, s * math.sqrt(3) / 2)]), "height": s,
             "material": glass, "ground_faces": [1]},
            {"wavelength_nm": 587.6, "min_deviation_deg": round(deviation, 3),
             "incidence_deg": round((deviation + 60) / 2, 3)},
            72.0 * factor,
            "The base (side 1, along the axis) is ground; the apex points to the left. A beam along the axis meets "
            f"side 3 at 30 degrees; turn the prism by yaw_deg = 30 - incidence_deg (minimum deviation at 587.6 nm "
            f"is {deviation:.3f} degrees, toward the base).", seed, v))
    for leg in RIGHT_ANGLE_LEGS:
        for glass, coat in (("N-BK7", ""), ("N-BK7", "A"), ("N-BK7", "B"), ("fused silica", "")):
            code, bare, name, factor = PRISM2_GLASSES[glass]
            coated, _, coating = COATINGS[coat]
            out.append(_prism_record(
                f"GRP{int(leg)}-{code}" + (f"-{coat}" if coat else ""),
                f"Right-angle prism, {name}, {leg:g} mm legs, {leg:g} mm tall, "
                + (f"AR coated {cast(list[int], coated)[0]}-{cast(list[int], coated)[1]} nm on the legs" if coat
                   else "uncoated"),
                {"wavelength_range_nm": list(coated or bare), "coating": coating if coat else f"uncoated {name}",
                 **({"ar_reflectance": AR_RESIDUAL} if coat else {}),
                 "profile": _centred([(0.0, 0.0), (leg, 0.0), (0.0, leg)]), "height": leg, "material": glass},
                {"wavelength_nm": 587.6, "deviation_deg": -90.0},
                (34.0 + 1.6 * leg) * factor * (1.45 if coat else 1.0),
                "Side 3 (a leg, square to the axis) takes the beam, the hypotenuse (side 2) reflects it totally at "
                "45 degrees, and it leaves through side 1 (the other leg) turned 90 degrees to the right (-b); used "
                "the other way, into the hypotenuse, it sends a beam back parallel to itself.", seed, v))
    for lo, hi in WEDGE2_DEG:
        angle = round(rng.uniform(lo, hi), 2)
        w, t, rise = WEDGE_SIZE, WEDGE_CENTRE, math.tan(math.radians(angle)) * WEDGE_SIZE / 2
        for coat in ("A", "B"):
            coated, design, coating = COATINGS[coat]
            assert coated is not None
            n = index("N-BK7", design)
            out.append(_prism_record(
                f"GWD25-{round(angle * 60):03d}-{coat}", f"Wedge prism, {angle:g} degree wedge, N-BK7, 25.4 mm "
                f"square, AR coated {coated[0]}-{coated[1]} nm",
                {"wavelength_range_nm": list(coated), "coating": coating, "ar_reflectance": AR_RESIDUAL,
                 "profile": _centred([(-t / 2, -w / 2), (t / 2 - rise, -w / 2), (t / 2 + rise, w / 2), (-t / 2, w / 2)]),
                 "height": w, "material": "N-BK7", "ground_faces": [1, 3]},
                {"wavelength_nm": design, "wedge_deg": angle,
                 "deviation_deg": round(math.degrees(math.asin(n * math.sin(math.radians(angle)))) - angle, 4)},
                64.0 * (1 + 0.05 * angle) * 1.45,
                "Side 4 (the front, square to the axis) and side 2 (the back, turned by the wedge angle) are "
                "polished, the thin and the thick edge (sides 1 and 3) ground; the thick edge is on the left, toward "
                "which the beam is deviated.", seed, v))
    n = index("N-BK7", 587.6)
    inside = math.pi / 4 - math.asin(math.sin(math.pi / 4) / n)
    a = DOVE2_APERTURE
    length = round(a * (1 + 1 / math.tan(inside)), 2)
    out.append(_prism_record(
        f"GDV{int(a)}", f"Dove prism, N-BK7, {a:g} mm x {a:g} mm aperture, {length:g} mm long, AR coated 350-700 nm",
        {"wavelength_range_nm": [350, 700], "coating": "A: broadband AR 350-700 nm", "ar_reflectance": AR_RESIDUAL,
         "profile": _centred([(-length / 2, -a / 2), (length / 2, -a / 2), (length / 2 - a, a / 2),
                              (-length / 2 + a, a / 2)]), "height": a, "material": "N-BK7", "ground_faces": [3]},
        {"wavelength_nm": 587.6, "length": length},
        168.0,
        "45 degree ends (sides 2 and 4); the beam reflects totally inside the base (side 1); the top (side 3) is "
        "ground. Its length makes the axis (b = 0) map onto itself at 587.6 nm, so the image is mirrored across it "
        "(left for right at roll 0) and turns by twice roll_deg.", seed, v))
    n = index("N-SF11", ANAMORPHIC_NM)
    for lo, hi in ANAMORPHIC2_APEX_DEG:
        apex = round(rng.uniform(lo, hi), 2)
        w = ANAMORPHIC_FACE
        run = w * math.tan(math.radians(apex))
        incidence = math.degrees(math.asin(n * math.sin(math.radians(apex))))
        gain = math.cos(math.radians(apex)) / math.cos(math.radians(incidence))
        out.append(_prism_record(
            f"GAP10-{round(10 * gain * gain):02d}", f"Anamorphic prism, N-SF11, {apex:g} degree apex, {w:g} mm exit "
            f"face, AR coated 650-1050 nm; x{gain:.2f} at {ANAMORPHIC_NM:g} nm, x{gain * gain:.2f} as a pair",
            {"wavelength_range_nm": [650, 1050], "coating": "B: broadband AR 650-1050 nm", "ar_reflectance": AR_RESIDUAL,
             "profile": _centred([(0.0, 0.0), (run, 0.0), (run, w)]), "height": ANAMORPHIC_HEIGHT,
             "material": "N-SF11", "ground_faces": [1]},
            {"wavelength_nm": ANAMORPHIC_NM, "apex_deg": apex, "incidence_deg": round(incidence, 3),
             "deviation_deg": round(incidence - apex, 3), "magnification": round(gain, 4)},
            112.0,
            f"The beam enters the long face (side 3) at {incidence:.2f} degrees and leaves the exit face (side 2) "
            f"along the axis, square to it, widened {gain:.3f} times across (along b) at {ANAMORPHIC_NM:g} nm: it "
            f"arrives turned {incidence - apex:.2f} degrees toward +b from the axis. A second one turned round "
            "(roll_deg 180) behind it widens the beam again and sends it on parallel to where it came from; used "
            "backwards, the pair narrows it (a diode laser's beam made round).", seed, v))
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


# ---------------------------------------------------------------- second series: apertures, sensors, fibres, cells


_PINHOLE2_HOLES_UM = (5, 15, 25, 40, 500, 1000)
_FIXED_APERTURES_MM = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
# part number: (housing diameter, sensitive diameter, housing depth, band, price, what it is)
_SENSORS2 = {"GPD25-10U": (25.4, 10.0, 8.0, [200, 1100], 128.0, "UV-enhanced silicon photodiode power sensor"),
             "GPD12-01I": (12.7, 1.0, 6.0, [800, 1700], 118.0, "InGaAs photodiode power sensor"),
             "GPD25-03I": (25.4, 3.0, 8.0, [800, 1700], 236.0, "InGaAs photodiode power sensor"),
             "GPD25-05G": (25.4, 5.0, 8.0, [800, 1800], 168.0, "Germanium photodiode power sensor"),
             "GPD50-18": (50.8, 18.0, 12.0, [350, 1100], 214.0, "Large-area silicon photodiode power sensor"),
             "GTH50-25": (50.8, 25.0, 14.0, [190, 20000], 520.0, "Thermal (thermopile) power sensor")}
# cameras: part number: (sensor pixels, pixel um, band, housing width, height, thickness, price, what it is)
_CAMERAS = {"GCAM-13M": ((1280, 1024), 5.2, [350, 1000], 30.0, 30.0, 30.0, 420.0, "1.3 MP monochrome CMOS camera"),
            "GCAM-50M": ((2448, 2048), 3.45, [350, 1000], 40.0, 40.0, 32.0, 760.0, "5 MP monochrome CMOS camera"),
            "GCAM-120M": ((4096, 3000), 3.45, [350, 1000], 50.0, 50.0, 40.0, 1480.0, "12 MP monochrome CMOS camera"),
            "GCAM-SW03": ((640, 512), 15.0, [900, 1700], 50.0, 50.0, 70.0, 6800.0, "0.3 MP InGaAs SWIR camera")}
CAMERA_FRONT = 6.0  # the housing's front face (its window) before the sensor plane, mm
# fibres of the second series: as _FIBERS. Their bands stay clear of 660-1040 nm, where the scene's diagnostic would
# name them beside the first series' fibres (scene.build: the fibres of the vendor whose band holds a source).
_FIBERS2 = {"U": ((300, 320), (1.07, 1.38), "ultraviolet to violet"),
            "G": ((440, 465), (1.07, 1.38), "green"),
            "E": ((1290, 1330), (1.07, 1.28), "1.4 um to 1.7 um"),
            "M": ((1650, 1720), (1.07, 1.24), "2 um")}
_AOMS2 = (("T", "V", (170, 200), (0.8, 1.2), (0.70, 0.80), 1450.0),
          ("Q", "V", (80, 100), (1.5, 2.5), (0.75, 0.85), 1280.0),
          ("T", "I", (80, 110), (2.0, 3.0), (0.80, 0.88), 1350.0))
_AOD2 = ("S", "V", (80, 120), (4.0, 6.0), (0.55, 0.68), 2600.0)


def _apertures2(seed: int) -> list[dict]:
    """Pinholes at more hole sizes, fixed precision apertures of 1 to 12 mm (GFA), a 50.8 mm iris, and beam dumps of
    12.7 and 50.8 mm, all in the ring mount of their housing's diameter."""
    v, out = VERSION, []
    disc, depth = _PINHOLE_DISC
    for um in _PINHOLE2_HOLES_UM:
        out.append(_part(seed, f"GPH25-{um:03d}", "block",
            f"Precision pinhole, {um} um hole in a {disc:g} mm disc, 200-12000 nm",
            optical={"wavelength_range_nm": [200, 12000], "coating": "blackened stainless steel foil",
                     "hole_diameter": um / 1000},
            mechanical={"diameter": disc, "thickness": depth},
            price=38.0 + 160.0 / um ** 0.5,
            note=f"A {um} um hole in a {disc:g} mm disc {depth:g} mm thick: light through the hole "
                 "passes, the disc around it stops the rest. The hole is an edge in the trace: no "
                 "diffraction at it (the traced field's power through it is not taken).", version=v))
    for mm in _FIXED_APERTURES_MM:
        out.append(_part(seed, f"GFA25-{round(10 * mm):03d}", "block",
            f"Precision fixed aperture, {mm:g} mm hole in a {disc:g} mm disc, 200-12000 nm",
            optical={"wavelength_range_nm": [200, 12000], "coating": "black anodized aluminium",
                     "hole_diameter": mm},
            mechanical={"diameter": disc, "thickness": depth},
            price=26.0 + 2.0 * mm,
            note=f"A {mm:g} mm hole in a {disc:g} mm disc {depth:g} mm thick, a stop of fixed size: light "
                 "through the hole passes, the disc around it stops the rest.", version=v))
    out.append(_part(seed, "GID50", "block",
        "Iris diaphragm, 1.5 to 42 mm opening, 50.8 mm housing",
        optical={"wavelength_range_nm": [200, 12000], "coating": "black anodized leaves", "hole_range": [1.5, 42.0]},
        mechanical={"diameter": 50.8, "thickness": 8.0},
        price=96.0,
        note="The scene sets its opening (1.5 to 42 mm, `opening`): light through it passes, the leaves and the "
             "housing face out to 50.8 mm stop the rest. The opening is round (no leaf polygon).", version=v))
    for pn, diameter, area, deep, price in (("GBD12-08", 12.7, 8.0, 7.0, 42.0), ("GBD50-40", 50.8, 40.0, 14.0, 128.0)):
        out.append(_part(seed, pn, "block",
            f"Beam dump, {area:g} mm absorbing aperture, 200-12000 nm, {diameter:g} mm housing",
            optical={"wavelength_range_nm": [200, 12000], "coating": "black anodized absorber",
                     "clear_aperture": area},
            mechanical={"diameter": diameter, "thickness": deep},
            price=price,
            note=f"Absorbs what enters its {area:g} mm aperture; the housing's face around it stops the "
                 "rest. Neither reflects or scatters in the trace.", version=v))
    return out


def _sensors2(seed: int) -> list[dict]:
    """Power sensors in ring-mount housings (UV-enhanced silicon, InGaAs, germanium, a large silicon one and a thermal
    head), and cameras with their own M4 tap, which stand on a post with no optic mount."""
    v, out = VERSION, []
    for pn, (diameter, area, depth, band, price, what) in _SENSORS2.items():
        out.append(_part(seed, pn, "detector",
            f"{what}, {area:g} mm {'absorbing' if pn.startswith('GTH') else 'sensitive'} diameter, "
            f"{band[0]}-{band[1]} nm, {diameter:g} mm housing",
            optical={"wavelength_range_nm": list(band),
                     "coating": "thermopile, black absorber" if pn.startswith("GTH") else "AR coated window",
                     "clear_aperture": area},
            mechanical={"diameter": diameter, "thickness": depth},
            price=price,
            note=f"The sensitive area is the {area:g} mm disc at the front of the housing (the element's "
                 "position, its axis the way the light must travel); the housing's face around it stops "
                 "light, and its body lies behind the face. It measures power: no responsivity curve "
                 "is modelled.", version=v))
    for pn, ((nx, ny), pixel, band, width, height, thick, price, what) in _CAMERAS.items():
        size = [round(nx * pixel / 1000, 3), round(ny * pixel / 1000, 3)]
        body = thick / 2 - CAMERA_FRONT  # the housing's middle, behind the sensor plane
        out.append(_part(seed, pn, "detector",
            f"{what}, {nx} x {ny} pixels of {pixel:g} um, {band[0]}-{band[1]} nm, M4 tap",
            optical={"wavelength_range_nm": list(band), "coating": "AR coated window", "size": size,
                     "pixel_um": pixel},
            mechanical={"width": width, "thickness": thick, "height": height, "axis_height": height / 2,
                        "tap_offset": round(body, 2), "body_offset": round(body, 2),
                        "clear_aperture": round(min(width, height) - 8.0, 1)},
            price=price,
            note=f"Sensor {size[0]:g} mm x {size[1]:g} mm, its long side level. The housing is {width:g} mm "
                 f"across, {height:g} mm tall and {thick:g} mm deep, its front face {CAMERA_FRONT:g} mm before "
                 "the sensor plane; the M4 tap in its bottom face is under the housing's middle, so it stands "
                 "on a post with no optic mount. It counts the light on its sensor: no responsivity curve "
                 "is modelled.", version=v))
    return out


def _fibers2(seed: int) -> list[dict]:
    """More single-mode fibres (_FIBERS2), as _fibers makes them."""
    from .fiber import V_CUTOFF, mfd_um

    v, out, rng = VERSION, [], random.Random(f"fibers2 {seed}")
    for code, ((c_lo, c_hi), (b_lo, b_hi), use) in _FIBERS2.items():
        cutoff = round(rng.uniform(c_lo, c_hi))
        na = round(rng.uniform(*FIBER_NA), 3)
        radius = V_CUTOFF * cutoff * 1e-3 / (2 * math.pi * na)
        band = [int(math.ceil(b_lo * cutoff / 10) * 10), int(math.floor(b_hi * cutoff / 10) * 10)]
        points = [round(band[0] + f * (band[1] - band[0]), -1) for f in (0.2, 0.8)]
        out.append(_part(seed, f"GSM{code}-{cutoff}", "fiber",
            f"Single-mode fibre, {band[0]}-{band[1]} nm ({use}), cutoff {cutoff} nm, 125 um cladding",
            optical={"wavelength_range_nm": band, "cutoff_nm": cutoff, "na": na,
                     "core_diameter_um": round(2 * radius, 2),
                     "mode_field_diameter_um": [{"wavelength_nm": int(w), "value": round(mfd_um(radius, cutoff, w), 2),
                                                 "tolerance": 0.5} for w in points]},
            mechanical={"cladding_diameter": 0.125, "coating_diameter": 0.245},
            price=2.5 + 2500.0 / cutoff,
            note="A step-index fibre: the core, NA and cutoff are its definition and the MFD points what "
                 "Marcuse's fit gives for them (1/e^2 intensity diameter). The price is per metre. A fibre "
                 "is the mode of a detector's face (`fiber: PART`), not a part on the table.", version=v))
    return out


def _acousto_optics2(seed: int) -> list[dict]:
    """More acousto-optic cells, as _acousto_optics makes them: a fast TeO2 and a fused silica AOM for the visible,
    a TeO2 AOM for 1000-1600 nm, and a TeO2 slow-shear AOD for the visible."""
    v, rng, out = VERSION, random.Random(f"acousto-optics2 {seed}"), []
    for i, (sound, band_code, (f_lo, f_hi), (a_lo, a_hi), (e_lo, e_hi), price) in enumerate((*_AOMS2, _AOD2)):
        deflector = i == len(_AOMS2)
        vel, n, what = _SOUND[sound]
        band = _BANDS2[band_code]
        fc = 5 * round(rng.uniform(f_lo, f_hi) / 5)
        aperture = round(rng.uniform(a_lo, a_hi), 1)
        eta = round(rng.uniform(e_lo, e_hi), 2)
        period = vel / (fc * 1e3)
        if deflector:
            df = 0.5 * fc
            lam = (band[0] + band[1]) / 2 * 1e-9
            length = round(1.77 * n * vel ** 2 / (lam * fc * 1e6 * df * 1e6) * 1e3, 2)
            rf_band = [fc - df / 2, fc + df / 2]
        else:
            q = rng.uniform(*AOM_Q)
            length = min(max(round(2 * q * n * period ** 2 / (2 * math.pi * band[0] * 1e-6)) / 2, 3.0), 25.0)
            rf_band = [round(0.85 * fc), round(1.15 * fc)]
        housing = float(math.ceil(length + 10))
        name = "deflector" if deflector else "modulator"
        out.append(_part(seed, f"GAO{'D' if deflector else 'M'}{fc}{sound}-{band_code}", "aom",
            f"Acousto-optic {name}, {what}, {fc} MHz, {aperture:g} mm aperture, {band[0]}-{band[1]} "
            f"nm, {AOM_HOUSING:g} mm x {housing:g} mm housing",
            optical={"wavelength_range_nm": list(band), "coating": f"AR coated, {band[0]}-{band[1]} nm",
                     "rf_mhz": float(fc), "rf_band_mhz": [float(rf_band[0]), float(rf_band[1])],
                     "acoustic_velocity_m_s": vel, "crystal_index": n, "interaction_length": length,
                     "efficiency": eta, "clear_aperture": aperture},
            mechanical={"diameter": AOM_HOUSING, "thickness": housing},
            price=price,
            note=f"The sound ({vel:g} m/s) crosses the aperture along the housing's x; the light passes along "
                 f"z through {length:g} mm of it. Efficiency is the first order's at the Bragg angle at "
                 "full RF power, the same at every wavelength of the band; a scene may set a lower one. "
                 "The light keeps its frequency in the trace. The housing is the body, centred on the "
                 "element's position.", version=v))
    return out


def _hardware2(seed: int) -> list[dict]:
    """The mounts the second series' optics need (a ring mount for 50.8 mm optics, a rotation mount for 12.7 mm
    polarization optics) and two more breadboards. No post, holder or base: the first series' stack serves."""
    v = VERSION
    out = [_part(seed, "GLM-50", "mount", "Lens mount with retaining ring for 50.8 mm optics, M4 tap",
                 mechanical={"optic_diameter": 50.8, "axis_height": 34.0, "width": 66.0, "thickness": 18.0,
                             "max_optic_thickness": 16.0, "clear_aperture": 47.0},
                 price=28.5,
                 note="A fixed mount: no tilt adjustment. The lowest beam height it reaches on the generic "
                      "posts is 73 mm.", version=v),
           _part(seed, "GRM-12", "mount", "Rotation mount for 12.7 mm optics, 360 degrees graduated in 2 degrees, "
                 "retaining ring, M4 tap",
                 mechanical={"optic_diameter": 12.7, "axis_height": 18.0, "width": 28.0, "thickness": 11.0,
                             "max_optic_thickness": 5.0, "clear_aperture": 11.0, "rotates": True},
                 price=49.0,
                 note="The optic turns in it about its axis (a polarizer's transmission axis, a waveplate's fast "
                      "axis); the axis itself is fixed: no tilt adjustment.", version=v)]
    for x, y in ((300, 300), (900, 600)):
        out.append(_part(seed, f"GT-{y // 10}{x // 10}", "breadboard",
                         f"Aluminium breadboard, {y} mm x {x} mm x 12.7 mm, M6 taps",
                         mechanical={"size": [x, y], "thickness": 12.7, "pitch": 25.0, "hole_inset": 12.5},
                         price=0.0017 * x * y, note="M6 holes on 25 mm centres, the first 12.5 mm from each edge.",
                         version=v))
    return out


def _series2(seed: int) -> list[dict]:
    """The second series (generator version 2), in a fixed order."""
    return (_lenses2(seed) + _aspheres2(seed) + _cylinders2(seed) + _achromats(seed) + _mirrors2(seed)
            + _splitters2(seed) + _filters2(seed) + _polarization2(seed) + _prisms2(seed) + _gratings2(seed)
            + _phase_plates2(seed) + _apertures2(seed) + _sensors2(seed) + _fibers2(seed) + _acousto_optics2(seed)
            + _hardware2(seed))


def records(seed: int = SEED) -> list[dict]:
    """Every generated record, in a fixed order. Part numbers are unique (checked)."""
    out = (_lenses(seed) + _cylinders(seed) + _flats(seed) + _gratings(seed) + _polarization(seed) + _fibers(seed)
           + _sensors(seed) + _apertures(seed) + _hardware(seed) + _clamps(seed) + _combiners(seed) + _parabolas(seed)
           + _prisms(seed) + _axicons(seed)
           + _acousto_optics(seed) + _sp_coated(seed) + _soft_apertures(seed)
           + _series2(seed))
    names = [r["part_number"] for r in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise catalog.CatalogError(f"the generator gives these part numbers twice with seed {seed}: {', '.join(twice)}")
    return out


class _Dumper(yaml.SafeDumper):
    """Mappings as blocks, lists on one line: the layout of the hand-written records."""


_Dumper.add_representer(list, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True))


def render(record: dict, seed: int = SEED) -> str:
    version = record["source"]["generator"].rsplit(" ", 1)[1]  # the series that added the part
    return HEADER.format(version=version, seed=seed) + yaml.dump(record, Dumper=_Dumper, sort_keys=False,
                                                                 default_flow_style=False, width=110)


def _files(seed: int) -> dict[str, str]:
    return {r["part_number"].replace("/", "_") + ".yaml": render(r, seed) for r in records(seed)}


def stale(directory: Path | None = None, seed: int = SEED) -> list[str]:
    """Files in the directory that are not what the generator gives: changed, missing or left over."""
    directory = Path(directory or DIRECTORY)
    want = _files(seed)
    have = {p.name: p.read_text(encoding="utf-8").replace("\r\n", "\n") for p in directory.glob("*.yaml")} if directory.is_dir() else {}
    return sorted(name for name in set(want) | set(have) if want.get(name) != have.get(name))


def write(directory: Path | None = None, seed: int = SEED) -> dict:
    """Replace the directory's records by the generator's. Returns what changed."""
    directory = Path(directory or DIRECTORY)
    changed = stale(directory, seed)
    want = _files(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for name in changed:
        if name in want:
            (directory / name).write_text(want[name], encoding="utf-8", newline="\n")
        else:
            (directory / name).unlink()
    catalog._records.cache_clear()
    return {"directory": str(directory), "seed": seed, "parts": len(want), "written": changed}
