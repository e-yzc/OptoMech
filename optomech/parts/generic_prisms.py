"""Prisms and axicons."""

from __future__ import annotations

import math
import random
from typing import cast

from .generic_base import AR_RESIDUAL, COATINGS, FIRST, GLASSES, SEED, VERSION, _part, index
from .generic_flats import _BANDS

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
