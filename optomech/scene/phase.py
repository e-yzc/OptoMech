"""Thin phase surfaces: a grating (groove density, orders, efficiencies, blaze) or a phase plate (ramp, lens,
Zernike terms by Noll index, vortex, axicon, polynomial) as one plane that adds a phase (kernels._diffract)."""

from __future__ import annotations

import math

import numpy as np

from ..parts import materials
from .model import Element, Surface
from .spectra import _SPECTRUM_FORMS, Spectrum, _check_sum, _spectrum, _value_at
from .values import SceneError, Vec, _is_number, _number, _positive, _turned

ZERNIKE_MAX = 28  # Noll indices 1..28: radial orders up to 6


def noll(j: int) -> tuple[int, int]:
    """Noll's index j (1, 2, ...) as the radial order n and the azimuthal order m (negative: a sine term)."""
    n = int(math.sqrt(2 * j - 1) + 0.5) - 1
    m = 2 * ((2 * (j + 1) - n * (n + 1)) // 4) - 1 if n % 2 else 2 * ((2 * j + 1 - n * (n + 1)) // 4)
    return n, m * (-1) ** (j % 2)


def _noll_waves(waves: dict) -> dict | None:
    """A Zernike `waves` mapping with its Noll indices as integers: a key may be an integer (YAML `4:`) or a whole
    number written as text (JSON `"4":`, since JSON keys are text). None where a key is neither, or where one index
    is given twice (`4` and `"4"`)."""
    out: dict = {}
    for key, w in waves.items():
        if isinstance(key, int) and not isinstance(key, bool):
            j = key
        elif isinstance(key, str) and key.strip().isascii() and key.strip().isdigit():
            j = int(key.strip())
        else:
            return None
        if j in out:
            return None
        out[j] = w
    return out


def _poly_mul(a: dict, b: dict) -> dict:
    out: dict = {}
    for (i, j), c in a.items():
        for (k, l), d in b.items():
            out[(i + k, j + l)] = out.get((i + k, j + l), 0.0) + c * d
    return out


def zernike_terms(j: int, radius: float) -> dict[tuple[int, int], float]:
    """Noll's Zernike polynomial Z_j over a disc of this radius (mm), normalised to an RMS of 1 over it, as
    polynomial coefficients {(i, j): c} of x^i y^j (x, y in mm). Exact."""
    n, m = noll(j)
    am = abs(m)
    norm = math.sqrt(n + 1) if m == 0 else math.sqrt(2 * (n + 1))
    # rho^|m| cos(m theta) R^|m| = Re (x + i y)^|m|, sin: Im; i^b = (-1)^(b / 2) for even b, i (-1)^((b - 1) / 2) odd.
    angular: dict[tuple[int, int], float] = {}
    for b in range(am + 1):
        if (b % 2 == 0) == (m >= 0):
            sign = (-1) ** (b // 2)
            angular[(am - b, b)] = angular.get((am - b, b), 0.0) + math.comb(am, b) * sign
    out: dict = {}
    for k in range((n - am) // 2 + 1):
        c = (-1) ** k * math.factorial(n - k) / (math.factorial(k) * math.factorial((n + am) // 2 - k)
                                                * math.factorial((n - am) // 2 - k))
        p = (n - am) // 2 - k  # rho^(n - 2k) = rho^|m| (r^2)^p / R^(2p)
        r2p = {(2 * a, 2 * (p - a)): float(math.comb(p, a)) for a in range(p + 1)}
        for key, v in _poly_mul(angular, r2p).items():
            out[key] = out.get(key, 0.0) + norm * c * v / radius ** (n - 2 * k)
    return {key: v for key, v in out.items() if v != 0.0}


ORDERS_MAX = 8  # kernels.NORD_MAX: the orders a phase surface traces at a hit


def _whole(m) -> bool:
    return _is_number(m) and float(m).is_integer()


def _check_total(effs: list, names: list[str], who: str) -> None:
    """The efficiencies of a phase surface's orders sum to at most 1 at every wavelength (_check_sum for two)."""
    given = [(e, n) for e, n in zip(effs, names) if e is not None]
    if len(given) < 2:
        return
    if all(_is_number(e) for e, _ in given):
        total = sum(float(e) for e, _ in given)
        if not total <= 1 + 1e-9:
            raise SceneError(f"{who}: the efficiencies of the orders sum to {total:.4g} "
                             f"({', '.join(f'{n} {float(e):g}' for e, n in given)}); they must sum to at most 1 (the "
                             "rest is absorbed)")
        return
    pts = sorted({p for e, _ in given if isinstance(e, Spectrum) for p in e.breakpoints()})
    for e, _ in given:
        if isinstance(e, Spectrum) and e.band_nm is not None:
            pts = [p for p in pts if e.band_nm[0] <= p <= e.band_nm[1]]
    if not pts:
        raise SceneError(f"{who}: the efficiency tables of the orders do not overlap in wavelength")
    wl = np.array(pts)
    sums = np.sum([_value_at(e, wl) for e, _ in given], axis=0)
    i = int(np.argmax(sums))
    if sums[i] > 1 + 1e-9:
        raise SceneError(f"{who}: the efficiencies of the orders sum to {sums[i]:.4g} at {wl[i]:g} nm "
                         f"({', '.join(f'{n} {_value_at(e, wl[i:i + 1])[0]:.4g}' for e, n in given)}); they must sum "
                         "to at most 1 at every wavelength")


def _orders(spec: dict, who: str, default_order: float | None, from_part: bool, blazed: bool = False):
    """The orders a phase surface traces and the efficiency of each: ((m1, m2, ...), (eff1, eff2, ...)), at most
    ORDERS_MAX; an efficiency is None on a blazed grating (its facet sets it). Written as 'order' (with 'efficiency'
    and a 'second_order') or as 'orders', a list."""
    part_eff = spec.get("efficiency") if from_part else None
    if blazed and "efficiency" in spec:
        raise SceneError(f"{who}: a blazed grating's efficiencies come from its facet ('blaze'); drop 'efficiency'")
    if "orders" in spec:
        clash = [key for key in ("order", "second_order") if key in spec] + \
            (["efficiency"] if "efficiency" in spec and not from_part else [])
        if clash:
            raise SceneError(f"{who}: give the orders either as 'orders' (a list: [{{order: 1, efficiency: 0.4}}, "
                             f"{{order: 0, efficiency: 0.1}}, ...]) or as 'order' with 'efficiency' and a "
                             f"'second_order', not both; drop {clash}")
        lst = spec["orders"]
        form = (f"'orders' is a list of 1 to {ORDERS_MAX} orders, the first that propagates the one the light goes on "
                "in and every later one a ray of its own: each a whole number or {order: m, efficiency: e} "
                f"(efficiency: {_SPECTRUM_FORMS})")
        if not (isinstance(lst, list) and 1 <= len(lst) <= ORDERS_MAX):
            raise SceneError(f"{who}: {form}; got {lst!r}")
        orders, effs, names = [], [], []
        for i, entry in enumerate(lst):
            item = {"order": entry} if not isinstance(entry, dict) else entry
            if not (set(item) <= {"order", "efficiency"} and "order" in item and _whole(item["order"])):
                raise SceneError(f"{who}: orders[{i}] is {entry!r}; {form}")
            m = float(item["order"])
            if m in orders:
                raise SceneError(f"{who}: order {m:g} is listed twice in 'orders'; list each order once")
            name = f"orders[{i}].efficiency"
            if blazed:
                if "efficiency" in item:
                    raise SceneError(f"{who}: a blazed grating's efficiencies come from its facet ('blaze'); drop "
                                     f"{name}")
                eff = None
            elif from_part and abs(m) == 1 and part_eff is not None:
                if "efficiency" in item:
                    raise SceneError(f"{who}: the efficiency of orders 1 and -1 is that of part '{spec['part']}'; drop "
                                     f"{name}")
                eff = _spectrum(part_eff, "efficiency", who)
            else:
                eff = _spectrum(item.get("efficiency", 1.0), name, who)
            orders.append(m)
            effs.append(eff)
            names.append(name)
        _check_total(effs, names, who)
        return tuple(orders), tuple(effs)
    m1 = spec.get("order", default_order)
    if not _whole(m1):
        raise SceneError(f"{who}: 'order' is the diffraction order the light goes on in, a whole number (1, -1, 2, ...; "
                         f"0 is the undeviated order), or give 'orders' (a list of up to {ORDERS_MAX}); got {m1!r}")
    assert m1 is not None  # _whole refused None
    if from_part and abs(m1) != 1 and part_eff is not None:
        raise SceneError(f"{who}: the efficiency of part '{spec['part']}' is that of its first orders (1 or -1), not of "
                         f"order {m1:g}; use order 1 or -1, or give the grating without a part")
    eff1 = None if blazed else _spectrum(spec.get("efficiency", 1.0), "efficiency", who)
    orders, effs = [float(m1)], [eff1]
    second = spec.get("second_order")
    if second is not None:
        if not (isinstance(second, dict) and set(second) <= {"order", "efficiency"} and "order" in second):
            raise SceneError(f"{who}: 'second_order' is {{order: 0, efficiency: 0.1}}: a second order traced as a ray of "
                             f"its own (the order, and its power fraction: {_SPECTRUM_FORMS}); got {second!r}")
        m2 = second["order"]
        if not _whole(m2) or m2 == m1:
            raise SceneError(f"{who}: 'second_order': 'order' must be a whole number other than 'order' ({m1:g}); "
                             f"got {m2!r}")
        if blazed and "efficiency" in second:
            raise SceneError(f"{who}: a blazed grating's efficiencies come from its facet ('blaze'); drop "
                             "second_order.efficiency")
        eff2 = None if blazed else _spectrum(second.get("efficiency", 1.0), "second_order.efficiency", who)
        if not blazed:
            _check_sum(eff1, eff2, who, ("efficiency", "second_order.efficiency"))
        orders.append(float(m2))
        effs.append(eff2)
    return tuple(orders), tuple(effs)


def _blaze(spec: dict, who: str, reflects: bool, period: float, orders: tuple[float, ...]):
    """A grating's 'blaze' as (tan of the facet angle, (peak along the grooves, peak across them), tooth material):
    the facet angle given, or the wavelength it is blazed for (in Littrow on a reflection grating; at normal incidence
    on a transmission one) in its blaze order (default: the first traced order other than 0, as +-1)."""
    b = spec["blaze"]
    form = ("'blaze' is {angle_deg: 8.6} or {wavelength_nm: 500, order: 1} (the wavelength its facet is blazed for, in "
            "Littrow on a reflection grating, at normal incidence on a transmission one, in that order), with "
            "'peak' (the efficiency at the blaze: a number, or {s: 0.9, p: 0.6} along and across the grooves; "
            "default 1) and, for a transmission grating, 'material' (the glass of its teeth)")
    if not (isinstance(b, dict) and set(b) <= {"angle_deg", "wavelength_nm", "order", "peak", "material"}
            and len([key for key in ("angle_deg", "wavelength_nm") if key in b]) == 1):
        raise SceneError(f"{who}: {form}; got {b!r}")
    material = b.get("material")
    if reflects and material is not None:
        raise SceneError(f"{who}: 'blaze': 'material' is the glass of a transmission grating's teeth; a reflection "
                         "grating's facets are mirrors. Drop it")
    if not reflects:
        if material is None:
            raise SceneError(f"{who}: 'blaze' of a transmission grating needs 'material', the glass of its teeth "
                             "(e.g. N-BK7): their index sets the facet's delay")
        if not materials.is_known(material):
            raise SceneError(f"{who}: 'blaze': {materials.unknown_message(str(material))}")
    peak = b.get("peak", 1.0)
    if _is_number(peak):
        peaks = (float(peak), float(peak))
    elif isinstance(peak, dict) and set(peak) == {"s", "p"} and all(_is_number(v) for v in peak.values()):
        peaks = (float(peak["s"]), float(peak["p"]))
    else:
        peaks = (-1.0, -1.0)
    if not all(0 <= v <= 1 for v in peaks):
        raise SceneError(f"{who}: 'blaze': 'peak' is the efficiency at the blaze, from 0 to 1, or {{s: 0.9, p: 0.6}} "
                         f"for light polarized along and across the grooves; got {peak!r}")
    if "angle_deg" in b:
        if "order" in b:
            raise SceneError(f"{who}: 'blaze': 'order' goes with 'wavelength_nm' (the order it is blazed for); with "
                             "'angle_deg' the sign of the angle says which orders it favours. Drop 'order'")
        a = b["angle_deg"]
        if not (_is_number(a) and abs(a) < 89):
            raise SceneError(f"{who}: 'blaze': 'angle_deg' is the facet angle, between -89 and 89 deg (positive "
                             f"favours the positive orders); got {a!r}")
        return math.tan(math.radians(a)), peaks, material
    lam = b["wavelength_nm"]
    if not (_is_number(lam) and lam > 0):
        raise SceneError(f"{who}: 'blaze': 'wavelength_nm' must be a positive number; got {lam!r}")
    nonzero = [m for m in orders if m != 0]
    mb = b.get("order", (1.0 if not nonzero or nonzero[0] > 0 else -1.0))
    if not (_whole(mb) and mb != 0):
        raise SceneError(f"{who}: 'blaze': 'order' is the order the wavelength is blazed in, a whole number other "
                         f"than 0; got {mb!r}")
    lam_mm = float(lam) * 1e-6
    sine = abs(mb) * lam_mm / period
    if reflects:  # Littrow: 2 d sin(theta_B) = |m| lambda
        if sine / 2 >= 1:
            raise SceneError(f"{who}: 'blaze': {lam:g} nm in order {mb:g} has no Littrow angle on a grating of "
                             f"{period * 1e3:g} um period (|m| lambda / 2 d = {sine / 2:.3g} > 1)")
        return math.copysign(math.tan(math.asin(sine / 2)), mb), peaks, material
    # transmission at normal incidence: the facet's delay h (n_g - cos theta_m) is m lambda
    assert material is not None  # a transmission grating's blaze needs one (checked above)
    band = materials.valid_range_um(material)
    if band is not None and not band[0] <= lam / 1000 <= band[1]:
        raise SceneError(f"{who}: 'blaze': material {material!r} has dispersion data for {band[0] * 1000:g}-"
                         f"{band[1] * 1000:g} nm only, not the blaze wavelength {lam:g} nm")
    if sine >= 1:
        raise SceneError(f"{who}: 'blaze': order {mb:g} of {lam:g} nm does not leave a grating of "
                         f"{period * 1e3:g} um period at normal incidence (|m| lambda / d = {sine:.3g} >= 1)")
    ng = float(materials.refractive_index(material, lam / 1000))
    excess = ng - math.sqrt(1 - sine * sine)
    if excess <= 0:
        raise SceneError(f"{who}: 'blaze': material {material!r} (index {ng:.4g}) cannot delay the light: give a "
                         "glass denser than the air around it")
    h = abs(mb) * lam_mm / excess
    return math.copysign(h / period, mb), peaks, material


def axicon_angle(spec, design_nm: float, who: str) -> float:
    """An axicon term's deflection half-angle in degrees at the design wavelength (positive: towards the axis): given
    as {angle_deg} or as the glass cone it stands for, {cone_deg, material} (the cone's base angle alpha, light
    entering the flat face at normal incidence: beta = asin(n sin alpha) - alpha, n at the design wavelength)."""
    form = ("'axicon' is {angle_deg: 1.0} (the deflection half-angle at 'design_wavelength_nm', towards the axis; "
            "negative: away from it) or {cone_deg: 2.0, material: fused silica} (a glass cone of that base angle, "
            "light entering its flat face)")
    if isinstance(spec, dict) and set(spec) == {"angle_deg"} and _is_number(spec["angle_deg"]) \
            and 0 < abs(spec["angle_deg"]) < 90:
        return float(spec["angle_deg"])
    if not (isinstance(spec, dict) and set(spec) == {"cone_deg", "material"} and _is_number(spec["cone_deg"])
            and 0 < spec["cone_deg"] < 90):
        raise SceneError(f"{who}: {form}; got {spec!r}")
    mat = spec["material"]
    if not materials.is_known(mat):
        raise SceneError(f"{who}: axicon: {materials.unknown_message(str(mat))}")
    band = materials.valid_range_um(mat)
    if band is not None and not band[0] <= design_nm / 1000 <= band[1]:
        raise SceneError(f"{who}: axicon: material {mat!r} has dispersion data for {band[0] * 1000:g}-"
                         f"{band[1] * 1000:g} nm only, not the design wavelength {design_nm:g} nm")
    alpha = math.radians(float(spec["cone_deg"]))
    s = float(materials.refractive_index(mat, design_nm / 1000)) * math.sin(alpha)
    if s >= 1:
        raise SceneError(f"{who}: axicon: a cone of {spec['cone_deg']:g} deg in {mat!r} reflects all the light "
                         f"inside (n sin(alpha) = {s:.3g} >= 1); give a smaller 'cone_deg'")
    return math.degrees(math.asin(s) - alpha)


def _reflects(spec: dict, kind: str, who: str) -> bool:
    v = spec["reflects"]
    if not isinstance(v, bool):
        raise SceneError(f"{who}: 'reflects' is true (a reflecting {kind}: the orders go back to the side the light came "
                         f"from) or false (a transmitting one); got {v!r}")
    return v


def _phase_surface(spec: dict, kind: str, name: str, pos: Vec, frame, radius: float, ap, el: Element,
                   who: str) -> Surface:
    """The surface of a grating or a phase plate: a plane that adds a phase across the beam (kernels._diffract)."""
    reflects = _reflects(spec, kind, who)
    blaze: tuple = (None, (1.0, 1.0), None)
    terms: dict[tuple[int, int], float] = {}
    vortex, axicon, design = 0.0, 0.0, None
    if kind == "grating":
        given = [k for k in ("lines_per_mm", "period_um") if k in spec]
        if len(given) != 1:
            raise SceneError(f"{who}: give the groove density as exactly one of 'lines_per_mm' (e.g. 1200) or "
                             f"'period_um' (the groove spacing, e.g. 0.8333); got {given or 'none'}")
        period = 1.0 / _positive(spec, "lines_per_mm", who) if given == ["lines_per_mm"] else \
            _positive(spec, "period_um", who) / 1000
        # Grooves along local y, turned about the axis by groove_deg: the phase grows along local x.
        el.turn_deg = _number(spec, "groove_deg", who, 0.0)  # scene.derive turns a moved grating's frame by it
        frame = _turned(frame, el.turn_deg)
        terms[(1, 0)] = 2 * math.pi / period
        blazed = "blaze" in spec
        orders, effs = _orders(spec, who, None, el.part is not None, blazed)
        if blazed:
            blaze = _blaze(spec, who, reflects, period, orders)
    else:
        mode = spec.get("dispersion", "diffractive")
        if mode not in ("diffractive", "refractive"):
            raise SceneError(f"{who}: 'dispersion' is 'diffractive' (the phase in radians acts at every wavelength, so "
                             "its deflection grows with the wavelength: an SLM, a diffractive optic) or 'refractive' "
                             f"(the phase is an optical path set at 'design_wavelength_nm': a deformable mirror, a "
                             f"refractive phase plate); got {mode!r}")
        if "design_wavelength_nm" in spec:
            design = _positive(spec, "design_wavelength_nm", who)
        phase = spec["phase"]
        forms = ("ramp: {period_um, angle_deg}, lens: {focal_length}, zernike: {radius_mm, waves: {noll index: "
                 "waves}}, vortex: {charge}, axicon: {angle_deg} or {cone_deg, material}, "
                 "polynomial: [[i, j, rad per mm^(i + j)], ...]")
        if not (isinstance(phase, dict) and phase
                and set(phase) <= {"ramp", "lens", "zernike", "vortex", "axicon", "polynomial"}):
            raise SceneError(f"{who}: 'phase' is a mapping of one or more terms, which add: {forms}; got {phase!r}")
        needs = [t for t in ("lens", "zernike", "axicon") if t in phase] + \
            (["dispersion: refractive"] if mode == "refractive" else [])
        if needs and design is None:
            raise SceneError(f"{who}: {', '.join(needs)} need(s) 'design_wavelength_nm', the wavelength the phase is "
                             "designed for (a lens's focal length holds there, Zernike waves are counted there)")
        lam0 = None if design is None else design * 1e-6

        def add(key, c):
            terms[key] = terms.get(key, 0.0) + c

        if "ramp" in phase:
            r = phase["ramp"]
            if not (isinstance(r, dict) and set(r) <= {"period_um", "angle_deg"} and "period_um" in r):
                raise SceneError(f"{who}: 'ramp' is {{period_um: 20, angle_deg: 0}}: a blazed ramp of 2 pi per period, "
                                 f"rising along local x turned by angle_deg toward local y; got {r!r}")
            period = _positive(r, "period_um", who + " ramp") / 1000
            a = math.radians(_number(r, "angle_deg", who + " ramp", 0.0))
            add((1, 0), 2 * math.pi * math.cos(a) / period)
            add((0, 1), 2 * math.pi * math.sin(a) / period)
        if "lens" in phase:
            r = phase["lens"]
            if not (isinstance(r, dict) and set(r) == {"focal_length"} and _is_number(r["focal_length"])
                    and r["focal_length"] != 0):
                raise SceneError(f"{who}: 'lens' is {{focal_length: 200}} (mm at 'design_wavelength_nm', negative to "
                                 f"diverge); got {r!r}")
            assert lam0 is not None  # 'lens' needs design_wavelength_nm (checked above)
            c = -math.pi / (lam0 * float(r["focal_length"]))
            add((2, 0), c)
            add((0, 2), c)
        if "zernike" in phase:
            r = phase["zernike"]
            raw = r.get("waves") if isinstance(r, dict) else None
            waves = _noll_waves(raw) if isinstance(raw, dict) else None
            if not (isinstance(r, dict) and set(r) == {"radius_mm", "waves"} and waves
                    and all(1 <= j <= ZERNIKE_MAX and _is_number(w) for j, w in waves.items())):
                raise SceneError(f"{who}: 'zernike' is {{radius_mm: 5, waves: {{4: 0.25, 11: -0.1}}}}: Noll indices "
                                 f"(1 to {ZERNIKE_MAX}, each once; as JSON, the index as text: {{\"4\": 0.25}}) and "
                                 f"their coefficients in waves RMS at 'design_wavelength_nm', normalised over that "
                                 f"radius; got {r!r}")
            rad = _positive(r, "radius_mm", who + " zernike")
            for j, w in waves.items():
                for key, c in zernike_terms(j, rad).items():
                    add(key, 2 * math.pi * w * c)
        if "vortex" in phase:
            r = phase["vortex"]
            ch = r.get("charge") if isinstance(r, dict) else None
            if not (isinstance(r, dict) and set(r) == {"charge"} and isinstance(ch, int) and not isinstance(ch, bool)
                    and ch != 0):
                raise SceneError(f"{who}: 'vortex' is {{charge: 1}}: a phase of charge x the angle about the axis, a "
                                 f"whole number other than 0; got {r!r}")
            vortex = float(ch)
        if "axicon" in phase:
            assert design is not None  # 'axicon' needs design_wavelength_nm (checked above)
            axicon = -2 * math.pi * math.sin(math.radians(axicon_angle(phase["axicon"], design, who))) / (design * 1e-6)
        if "polynomial" in phase:
            p = phase["polynomial"]
            if not (isinstance(p, list) and p and all(
                    isinstance(t, list) and len(t) == 3 and all(isinstance(v, int) and not isinstance(v, bool) and
                                                                0 <= v for v in t[:2]) and _is_number(t[2])
                    for t in p)) or max(t[0] + t[1] for t in p) > 12:
                raise SceneError(f"{who}: 'polynomial' is a list of [i, j, c]: the phase c x^i y^j in radians (x, y in "
                                 f"mm in the element's local frame), whole i, j >= 0 with i + j <= 12; got {p!r}")
            for i, j, c in p:
                add((i, j), float(c))
        orders, effs = _orders(spec, who, 1, False)
        design = design if mode == "refractive" else None
    poly = tuple((i, j, c) for (i, j), c in sorted(terms.items()) if c != 0.0)
    opening, bezel = (el.clear_aperture / 2, radius) if el.clear_aperture else (radius, 0.0)
    return Surface(name, name, "phase_mirror" if reflects else "phase", pos, frame, opening, aperture=ap,
                   stop_radius=bezel, phase_terms=poly, phase_vortex=vortex, phase_axicon=axicon, orders=orders, efficiencies=effs,
                   design_wavelength_nm=design, blaze_tan=blaze[0], blaze_peaks=blaze[1], blaze_material=blaze[2])

def acoustic_period_mm(velocity_m_s: float, rf_mhz: float) -> float:
    """The period of an acousto-optic cell's sound wave, Lambda = v / f, in mm (v in m/s, f in MHz)."""
    return velocity_m_s / (rf_mhz * 1e3)


def _aom_surface(spec: dict, name: str, pos: Vec, frame, radius: float, ap, el: Element, who: str) -> Surface:
    """The plane of an acousto-optic cell (an AOM or AOD): a thin transmission grating of the sound's period
    (acoustic_velocity_m_s / rf_mhz) whose diffracted order ('order', 1 or -1) carries 'efficiency' at the Bragg angle,
    falling off as sinc^2 of the Bragg mismatch over 'interaction_length' in a crystal of 'crystal_index'
    (kernels._bragg); order 0 carries the rest. The light keeps its frequency (a shifted beam is another source)."""
    f = _positive(spec, "rf_mhz", who)
    v = _positive(spec, "acoustic_velocity_m_s", who)
    length = _positive(spec, "interaction_length", who)
    nc = spec["crystal_index"]
    if not (_is_number(nc) and 1 <= nc < 10):
        raise SceneError(f"{who}: 'crystal_index' is the refractive index of the cell's crystal (TeO2 about 2.26, "
                         f"fused silica 1.45), a number from 1; got {nc!r}")
    eta = spec.get("efficiency", 1.0)
    if not (_is_number(eta) and 0 <= eta <= 1):
        raise SceneError(f"{who}: 'efficiency' is the share of the light in the diffracted order at the Bragg angle, "
                         f"from 0 (RF off) to 1; got {eta!r}")
    m = spec.get("order", 1)
    if m not in (1, -1) or isinstance(m, bool):
        raise SceneError(f"{who}: 'order' is the diffracted order a Bragg cell traces beside order 0: 1 (the light "
                         f"turns toward the sound's travel, local +x) or -1; got {m!r}")
    if "rf_band_mhz" in spec:
        band = spec["rf_band_mhz"]
        if not (isinstance(band, (list, tuple)) and len(band) == 2 and all(_is_number(b) and b > 0 for b in band)
                and band[0] < band[1]):
            raise SceneError(f"{who}: 'rf_band_mhz' is [low, high], the RF band the transducer drives, in MHz; got "
                             f"{band!r}")
        if not band[0] <= f <= band[1]:
            raise SceneError(f"{who}: 'rf_mhz' {f:g} is outside the cell's RF band {band[0]:g}-{band[1]:g} MHz; set "
                             "it inside the band")
    # The sound travels along local x, turned about the axis by sound_deg (grooves along local y).
    el.turn_deg = _number(spec, "sound_deg", who, 0.0)  # scene.derive turns a moved cell's frame by it
    frame = _turned(frame, el.turn_deg)
    period = acoustic_period_mm(v, f)
    opening, bezel = (el.clear_aperture / 2, radius) if el.clear_aperture else (radius, 0.0)
    return Surface(name, name, "phase", pos, frame, opening, aperture=ap, stop_radius=bezel,
                   phase_terms=((1, 0, 2 * math.pi / period),), orders=(float(m), 0.0), efficiencies=(None, None),
                   bragg=(length, float(eta), float(nc)))
