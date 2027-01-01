"""Singlets, cylinders, aspheres and achromatic doublets."""

from __future__ import annotations

import math
from typing import cast

from .generic_base import (
    AR_RESIDUAL,
    COATINGS,
    EDGE,
    FIRST,
    GLASSES,
    LONGEST_RADIUS,
    MIN_RADIUS_PER_DIAMETER,
    NEGATIVE_CENTRE,
    VERSION,
    _part,
    _sag,
    index,
    paraxial,
    tooling,
)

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
