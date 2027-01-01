"""Fibres, sensors, apertures and acousto-optic cells."""

from __future__ import annotations

import math
import random

from .generic_base import VERSION, _part
from .generic_flats import _BANDS, _BANDS2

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
