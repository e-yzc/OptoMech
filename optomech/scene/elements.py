"""An element entry (from the scene or its catalog part) as an Element and its surfaces: the keys each type
takes (_PARAMS), apertures, lens prescriptions and AR coatings, mirrors, splitters and filters, and a splitter's phase
within the energy bound (splitter_phase_range). Phase and polarization elements are built in phase.py and
polarization.py."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from ..parts import catalog, materials
from .apodizer import _transmission_profile
from .articulation import ADJUSTMENT_FIELDS
from .coatings import plate_table
from .model import POLARIZATION_TYPES, Aperture, Element, Surface, surface_sag, surface_sag_xy
from .phase import _aom_surface, _phase_surface
from .polarization import _polarization_surface, _polarizing, _ratio, _sp_phase, _sp_sides, pbs_shares
from .prism import _prism, place_face
from .spectra import _SPECTRUM_FORMS, AOI_DEFAULT, Spectrum, _check_sum, _mode_field, _spectrum
from .values import (
    SceneError,
    _axis,
    _check_keys,
    _coefficients,
    _curvature,
    _is_number,
    _number,
    _offset,
    _positive,
    _turned,
    _vec,
    frame_from_axis,
    sag,
    toroid_reaches,
    toroid_sag,
)

_PLACEMENT = {"name", "type", "part", "position", "axis", "yaw_deg", "pitch_deg",
              "mount", "base_deg", "mount_locks", *ADJUSTMENT_FIELDS}
_ASPHERE = {"conic1", "conic2", "asphere1", "asphere2"}
_PLATE_KEYS = {"substrate", "rear_ar_reflectance", "wedge_deg", "wedge_azimuth_deg"}
_IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
_PBS_KEYS = {"polarizing", "extinction_ratio", "reflected_extinction_ratio"}
_PARAMS = {
    "lens": ({"r1", "r2", "thickness", "diameter", "size", "cylinder_deg", "clear_aperture", "material", "flip",
              "ar_reflectance", "ar_band_nm", "radii", "thicknesses", "materials"} | _ASPHERE,
             set()),
    "ideal_lens": ({"focal_length", "diameter", "housing_diameter"}, {"focal_length", "diameter"}),
    "mirror": ({"diameter", "clear_aperture", "aperture", "footprint", "reflectance", "radius", "conic", "asphere",
                "thickness", "sp_phase_deg"}, set()),
    "beamsplitter": ({"diameter", "clear_aperture", "aperture", "reflectance", "transmittance", "cube_side",
                      "phase_deg", "thickness", "tmm", "face_ar_reflectance", "trace_substrate"} | _PLATE_KEYS | _PBS_KEYS | {"sp_phase_deg"},
                     set()),
    "filter": ({"diameter", "clear_aperture", "aperture", "transmittance", "reflects", "thickness",
                "transmission_profile"} | _PLATE_KEYS, {"transmittance"}),
    "detector": ({"diameter", "size", "aperture", "clear_aperture", "pixel_um", "mode_field_diameter", "fiber"}, set()),
    "monitor": ({"diameter", "size", "aperture", "direction"}, set()),
    "block": ({"diameter", "clear_aperture", "aperture", "opening"}, set()),
    "grating": ({"diameter", "size", "clear_aperture", "aperture", "lines_per_mm", "period_um", "order", "reflects",
                 "efficiency", "second_order", "orders", "groove_deg", "blaze", "thickness"}, {"reflects"}),
    "phase_plate": ({"diameter", "size", "clear_aperture", "aperture", "phase", "design_wavelength_nm", "dispersion",
                     "order", "reflects", "efficiency", "second_order", "orders", "thickness"}, {"phase", "reflects"}),
    "polarizer": ({"diameter", "size", "clear_aperture", "aperture", "transmission_axis_deg", "extinction_ratio",
                   "transmittance", "thickness"}, set()),
    "waveplate": ({"diameter", "size", "clear_aperture", "aperture", "retardance", "fast_axis_deg",
                   "design_wavelength_nm", "order", "thickness"}, {"retardance"}),
    "faraday_rotator": ({"diameter", "clear_aperture", "rotation_deg", "transmittance", "thickness"}, {"rotation_deg"}),
    "prism": ({"profile", "height", "material", "ground_faces", "roll_deg", "ar_reflectance", "ar_band_nm"},
              {"profile", "height", "material"}),
    "aom": ({"diameter", "size", "clear_aperture", "aperture", "rf_mhz", "rf_band_mhz", "acoustic_velocity_m_s",
             "interaction_length", "crystal_index", "efficiency", "order", "sound_deg"},
            {"rf_mhz", "acoustic_velocity_m_s", "interaction_length", "crystal_index"}),
}

# What a scene sets on a catalog polarizer or waveplate beside its placement: the way it is turned in its rotation
# mount.
_POLARIZATION_CHOICES = {"polarizer": {"transmission_axis_deg"}, "waveplate": {"fast_axis_deg"}}
# What a scene sets on a catalog grating beside its placement: the orders it is used in and the way its grooves are
# turned about the axis.
_GRATING_CHOICES = {"order", "groove_deg", "second_order", "orders"}
# What a scene sets on a catalog prism beside its placement: its turn about its axis (a dove prism turning an image).
_PRISM_CHOICES = {"roll_deg"}
# What a scene sets on a catalog acousto-optic cell: the RF it is driven at (within the part's band), the order it is
# used in, the way its sound is turned about the axis, and an efficiency below the part's (a lower RF power).
_AOM_CHOICES = {"rf_mhz", "order", "sound_deg", "efficiency"}
_APERTURE_FORMS = ("{rectangle: [width, height]}, {ellipse: [width, height]}, {annulus: [hole_diameter, outer_diameter]} "
                   "or {polygon: [[x, y], [x, y], [x, y], ...]}")


def _aperture(spec: dict, who: str) -> Aperture:
    """The opening given by exactly one of 'diameter', 'size' (a rectangle) or 'aperture'."""
    given = [k for k in ("diameter", "size", "aperture") if k in spec]
    if len(given) != 1:
        raise SceneError(f"{who}: give exactly one of 'diameter' (round), 'size: [width, height]' (rectangular) or "
                         f"'aperture' ({_APERTURE_FORMS}), in mm; got {given or 'none'}")
    if given == ["diameter"]:
        return Aperture("circle", (_positive(spec, "diameter", who) / 2,))
    v = spec[given[0]]
    value: Any
    shape, value = ("rectangle", v) if given == ["size"] else \
        (next(iter(v.items())) if isinstance(v, dict) and len(v) == 1 else (None, None))
    pair = isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(c) and c > 0 for c in value)
    if shape in ("rectangle", "ellipse") and pair:
        return Aperture(shape, (value[0] / 2, value[1] / 2))
    if shape == "annulus" and pair and value[0] < value[1]:
        return Aperture(shape, (value[0] / 2, value[1] / 2))
    if shape == "polygon" and isinstance(value, (list, tuple)) and len(value) >= 3 and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_number(c) for c in p) for p in value):
        pts = tuple((float(p[0]), float(p[1])) for p in value)
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])) / 2
        if abs(area) > 1e-9:
            return Aperture(shape, points=pts)
    what = "'size' must be [width, height] in mm" if given == ["size"] else f"'aperture' must be one of {_APERTURE_FORMS}"
    hint = " (the hole smaller than the outside)" if shape == "annulus" else \
        " (at least three corners enclosing an area, in the element's local x, y)" if shape == "polygon" else ""
    raise SceneError(f"{who}: {what}{hint}, in mm; got {v!r}")


def _ar_coating(spec: dict, who: str) -> tuple[float | None, tuple[float, float] | None]:
    """A lens's anti-reflection coating: its residual reflectance per face and the band it holds over (None: every
    wavelength); (None, None) for bare glass, which reflects as the Fresnel equations say."""
    if "ar_reflectance" not in spec:
        if "ar_band_nm" in spec:
            raise SceneError(f"{who}: 'ar_band_nm' is the band of an anti-reflection coating; give its "
                             "'ar_reflectance' too (power fraction reflected per face, e.g. 0.005), or drop it")
        return None, None
    r = spec["ar_reflectance"]
    if not _is_number(r) or not 0 <= r < 1:
        raise SceneError(f"{who}: 'ar_reflectance' is the power fraction a coated face reflects (0 to 1, e.g. 0.005 "
                         f"for 0.5%); got {r!r}")
    band = spec.get("ar_band_nm")
    if band is not None:
        if not (isinstance(band, (list, tuple)) and len(band) == 2 and all(_is_number(v) for v in band)
                and 0 < band[0] < band[1]):
            raise SceneError(f"{who}: 'ar_band_nm' must be [min_nm, max_nm] with 0 < min < max; got {band!r}")
        band = (float(band[0]), float(band[1]))
    return float(r), band


_SINGLET = ("r1", "r2", "thickness", "material")
_GROUP = ("radii", "thicknesses", "materials")


def _lens_prescription(spec: dict, who: str):
    """A lens as its faces in order: curvatures, conics, asphere terms (one each per face), and the centre thickness
    and material of each glass between them. One glass is written r1, r2, thickness, material; glasses cemented
    face to face (an achromatic doublet) are written radii, thicknesses, materials."""
    group = [k for k in _GROUP if k in spec]
    single = [k for k in _SINGLET if k in spec]
    form = ("a lens is one glass (r1, r2, thickness, material) or glasses cemented face to face (radii: [r1, r2, r3], "
            "thicknesses: [t1, t2], materials: [glass1, glass2])")
    if group and single:
        raise SceneError(f"{who}: has both {single} and {group}; {form}: give one of the two forms")
    if isinstance(spec.get("radii"), (list, tuple)):
        for i, r in enumerate(spec["radii"]):
            if isinstance(r, (list, tuple)):
                raise SceneError(f"{who}: 'radii[{i}]' is {r!r}: the faces of a cemented lens are spheres or planes "
                                 "here. A toroidal face ([radius_x, radius_y]) is on a lens of one glass: give it "
                                 "as 'r1' or 'r2'")
    coeffs: list[tuple[float, ...]]
    if group:
        missing = [k for k in _GROUP if k not in spec]
        if missing:
            raise SceneError(f"{who}: is missing {missing}; {form}")
        radii, ts, mats = (spec[k] for k in _GROUP)
        if not (isinstance(radii, (list, tuple)) and isinstance(ts, (list, tuple)) and isinstance(mats, (list, tuple))
                and len(radii) >= 2 and len(ts) == len(radii) - 1 == len(mats)):
            raise SceneError(f"{who}: 'radii' lists every face, 'thicknesses' and 'materials' every glass between two "
                             f"of them (one fewer); got {len(radii) if isinstance(radii, (list, tuple)) else radii!r} "
                             f"radii, {len(ts) if isinstance(ts, (list, tuple)) else ts!r} thicknesses and "
                             f"{len(mats) if isinstance(mats, (list, tuple)) else mats!r} materials")
        shaped = sorted(k for k in _ASPHERE if k in spec)
        if shaped:
            raise SceneError(f"{who}: {shaped} belong to a lens of one glass (r1, r2); the faces of a cemented lens "
                             "are spheres or planes here. Drop them")
        for i, t in enumerate(ts):
            if not _is_number(t) or t <= 0:
                raise SceneError(f"{who}: 'thicknesses' must be positive numbers in mm, got {t!r} for glass {i + 1}")
        cs, ks, coeffs = [_curvature(r) for r in radii], [0.0] * len(radii), [()] * len(radii)
        cys: list[float | None] = [None] * len(radii)
        ts, mats = [float(t) for t in ts], list(mats)
    else:
        missing = [k for k in _SINGLET if k not in spec]
        if missing:
            raise SceneError(f"{who}: is missing {missing}; {form}")
        ts, mats = [_positive(spec, "thickness", who)], [spec["material"]]
        cs, cys = [], []
        for key in ("r1", "r2"):
            c, cy = _face_curvatures(spec[key], key, who)
            cs.append(c)
            cys.append(cy)
        ks = [_number(spec, key, who, 0.0) for key in ("conic1", "conic2")]
        coeffs = [_coefficients(spec, key, who) for key in ("asphere1", "asphere2")]
    for mat in mats:
        if not materials.is_known(mat) or not (isinstance(mat, str) or _is_number(mat)):
            if isinstance(mat, (int, float)) and not isinstance(mat, bool):
                raise SceneError(f"{who}: a constant index must be a positive finite number, not {mat}")
            raise SceneError(f"{who}: {materials.unknown_message(str(mat))}")
    return cs, ks, coeffs, ts, mats, cys


def _face_curvatures(r, key: str, who: str) -> tuple[float, float | None]:
    """A singlet face's curvature, and its second one where it is a toroid ([radius_x, radius_y]; else None)."""
    if not isinstance(r, (list, tuple)):
        return _curvature(r), None
    if len(r) != 2:
        raise SceneError(f"{who}: '{key}' is {r!r}: a toroidal face is [radius_x, radius_y], its radius along the "
                         "lens's local x (turned by 'cylinder_deg', 0: in the table plane) and along local y, each "
                         "a number in mm or '.inf' for flat")
    try:
        return _curvature(r[0]), _curvature(r[1])
    except SceneError as e:
        raise SceneError(f"{who}: '{key}' {r!r}: {e}") from None

def _outline(radius: float, ap, n: int = 64) -> list[tuple[float, float]]:
    """Points around a lens's outline in its local x, y: the circle of its radius, or its rectangle's sides."""
    if ap is None:
        return [(radius * math.cos(2 * math.pi * j / n), radius * math.sin(2 * math.pi * j / n)) for j in range(n)]
    corners, m = ap.outline(), n // 4
    return [(p[0] + (q[0] - p[0]) * i / m, p[1] + (q[1] - p[1]) * i / m)
            for p, q in zip(corners, corners[1:] + corners[:1]) for i in range(m)]


def _toroid_lens(cs, ks, coeffs, ts, cys, cylinder: bool, radius: float, ap, who: str) -> None:
    """Checks a lens of one glass with a toroidal face: every face defined over the whole outline (each toroid's
    profile and the circle it is swept on), and glass thicker than zero across it (on a grid over the outline, the
    rim included: a saddle's thinnest point need not be on an axis)."""
    def face_sag(i, x, y):
        if cys[i] is not None:
            return toroid_sag(cs[i], cys[i], x, y, ks[i], coeffs[i])
        return sag(cs[i], abs(x) if cylinder else math.hypot(x, y), ks[i], coeffs[i])

    rim = _outline(radius, ap)
    half_x, half_y = (ap.size[0], ap.size[1]) if ap is not None else (radius, radius)
    grid = [(half_x * (2 * i / 32 - 1), half_y * (2 * j / 32 - 1)) for i in range(33) for j in range(33)]
    inside = [(x, y) for x, y in grid if ap is not None or x * x + y * y <= radius * radius] + rim
    outline_key = "'diameter'" if ap is None else "'size'"
    for i, key in enumerate(("r1", "r2")):
        if cys[i] is None:  # a sphere's or cylinder's reach is checked with every lens's
            continue
        bad = next(((x, y) for x, y in rim if not toroid_reaches(cs[i], cys[i], x, y, ks[i], coeffs[i])), None)
        if bad is not None:
            rx, ry = (math.inf if c == 0 else 1 / c for c in (cs[i], cys[i]))
            raise SceneError(f"{who}: the toroidal face '{key}' [{rx:g}, {ry:g}] mm does not reach the outline at "
                             f"local ({bad[0]:.3f}, {bad[1]:.3f}) mm (a radius smaller than the lens there); "
                             f"reduce {outline_key} or use larger radii")
    thin, at = min((ts[0] - face_sag(0, x, y) + face_sag(1, x, y), (x, y)) for x, y in inside)
    if thin <= 0:
        raise SceneError(f"{who}: the glass is {thin:.3f} mm thick at local ({at[0]:.3f}, {at[1]:.3f}) mm (the "
                         "faces cross there); increase 'thickness' or reduce " + outline_key)


def _iris(params: dict, spec: dict, part: str, who: str) -> dict:
    """A catalog iris (a block whose record gives `hole_range`): its `opening` from the scene, within the range, as
    the annulus of the hole within the part's diameter. `opening` is taken out of the spec."""
    lo, hi = params.pop("opening_range")
    v = spec.pop("opening", None)
    if v is None:
        raise SceneError(f"{who}: part '{part}' is an iris; give its 'opening', the hole's diameter in mm "
                         f"({lo:g} to {hi:g})")
    if not _is_number(v) or not lo <= v <= hi:
        raise SceneError(f"{who}: part '{part}' opens from {lo:g} to {hi:g} mm; set 'opening' within that, not {v!r}")
    outer = params.pop("diameter")
    return {**params, "aperture": {"annulus": [float(v), outer]}}


def _build_element(spec: dict) -> Element:
    if not isinstance(spec, dict) or "name" not in spec:
        raise SceneError(f"every element needs a 'name': {spec!r}")
    who = f"element '{spec['name']}'"
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise SceneError(f"{who}: 'name' must be text, got {spec['name']!r}")
    spec = dict(spec)
    if spec.get("type") == "monitor" and ("part" in spec or "mount" in spec):
        raise SceneError(f"{who}: a monitor is a plane that records the beam and lets it pass; it has no body, "
                         "so it takes no 'part' or 'mount'")
    part = spec.get("part")
    if part is not None:
        try:
            params = catalog.element_params(part)
        except catalog.CatalogError as e:
            raise SceneError(f"{who}: {e}") from None
        # A cylindrical lens's part sets its shape; the way its curve is turned about the axis is placement.
        clash = set(spec) - _PLACEMENT - {"flip"} - ({"cylinder_deg"} if "cylinder_deg" in params else set())
        if params["type"] == "detector" and catalog.load_part(part)["kind"] == "fiber_mount":
            if "fiber" not in spec:
                raise SceneError(f"{who}: a fibre mount needs a catalog fiber")
            clash.discard("fiber")
        if "trace_substrate" in spec and params.get("type") == "beamsplitter":
            enabled = spec.pop("trace_substrate")
            if not isinstance(enabled, bool):
                raise SceneError(f"{who}: 'trace_substrate' must be true or false")
            clash.discard("trace_substrate")
            if enabled:
                model = catalog.splitter_substrate(part)
                if model is None:
                    raise SceneError(f"{who}: part '{part}' has no recorded substrate model. Drop 'trace_substrate' "
                                     "or use an inline splitter with a known substrate")
                params.update(model)
                if "wedge_deg" in params:
                    if "wedge_azimuth_deg" not in spec:
                        raise SceneError(f"{who}: part '{part}' has a {params['wedge_deg']:g} degree wedge. "
                                         "Set wedge_azimuth_deg to the thick edge's angle from local x toward local y")
                    clash.discard("wedge_azimuth_deg")
        if params.get("type") == "grating":
            clash -= _GRATING_CHOICES
        clash -= _POLARIZATION_CHOICES.get(str(params.get("type")), set())
        if params.get("type") == "prism":
            clash -= _PRISM_CHOICES
        if params.get("type") == "aom":
            clash -= _AOM_CHOICES
            top, eta = params.get("efficiency", 1.0), spec.get("efficiency")
            if eta is not None and _is_number(eta) and eta > top:
                raise SceneError(f"{who}: part '{part}' diffracts at most {top:g} of the light at the Bragg angle; "
                                 f"set 'efficiency' at or below it (a lower RF power), not {eta!r}")
        if params.get("type") == "block":  # an opening on a part without a range is refused below, with the reason
            clash.discard("opening")
        if "opening_range" in params:  # an iris: the scene sets how far it is open
            params = _iris(params, spec, part, who)
        if clash:
            raise SceneError(f"{who}: {sorted(clash)} come from part '{part}' and cannot be overridden")
        if "type" in spec and spec["type"] != params.get("type"):
            raise SceneError(f"{who}: part '{part}' is a {params.get('type')}, not a {spec['type']!r}; drop the "
                             "'type' (a part sets it) or choose a part of the kind you want")
        spec = {**params, **spec}
    kind = spec.get("type")
    if "trace_substrate" in spec:
        raise SceneError(f"{who}: 'trace_substrate' selects catalog glass. For an inline plate or cube give 'substrate'")
    if "opening" in spec:
        raise SceneError(f"{who}: 'opening' is how far a catalog iris is open (a part with a range of openings); "
                         f"{'part ' + repr(part) + ' has a fixed hole' if part else 'a block without a part'} takes "
                         "none. For a hole of your own give 'aperture: {annulus: [hole_diameter, outer_diameter]}'")
    if not isinstance(kind, str) or kind not in _PARAMS:
        raise SceneError(f"{who}: 'type' must be one of {sorted(_PARAMS)} (or give a 'part'), got {kind!r}")
    allowed, required = _PARAMS[kind]
    if "flip" in spec and "flip" not in allowed:
        raise SceneError(f"{who}: 'flip' turns a lens around; a {kind} has none. Drop 'flip'; to face it the other "
                         "way, turn its axis round (yaw_deg + 180)")
    _check_keys(spec, _PLACEMENT | allowed, {"position"} | required, who)

    name, pos, axis = spec["name"], _vec(spec, "position", who), _axis(spec, who)
    frame = frame_from_axis(axis)
    footprint = None
    if "footprint" in spec:
        dimensions = _aperture({"size": spec["footprint"]}, f"{who} footprint").size
        footprint = (2 * dimensions[0], 2 * dimensions[1])
        if not {"aperture", "diameter"} & spec.keys():
            spec["aperture"] = {"rectangle": footprint}
    if kind == "lens":
        if ("diameter" in spec) == ("size" in spec):
            raise SceneError(f"{who}: give exactly one of 'diameter' (a round lens) or 'size: [width, height]' (a "
                             "rectangular one; width along the curved direction of a cylindrical lens), in mm")
        if "size" in spec:
            ap = _aperture({"size": spec["size"]}, who)
            radius = ap.radius
        else:
            radius, ap = _positive(spec, "diameter", who) / 2, None
    elif kind == "ideal_lens":
        radius, ap = _positive(spec, "diameter", who) / 2, None
    elif kind == "prism":  # its faces are sized by its profile and height (scene/prism.py)
        radius, ap = 0.0, None
    else:
        ap = _aperture(spec, who)
        radius = ap.radius
        ap = None if ap.shape == "circle" else ap
    el = Element(name=name, type=kind, position=pos, axis=axis, part=part, footprint=footprint)
    if footprint is not None and (ap is None or ap.shape != "rectangle"
                                  or any(2 * clear > outer for clear, outer in zip(ap.size, footprint))):
        raise SceneError(f"{who}: 'footprint' needs a rectangular aperture within its full width and height")
    if "base_deg" in spec:
        v = spec["base_deg"]
        if not _is_number(v):
            raise SceneError(f"{who}: 'base_deg' is the direction from the post to the table hole the mounting base "
                             f"is bolted into, in degrees from +x about z (0 to 360); got {v!r}")
        el.base_deg = float(v) % 360.0
    if "clear_aperture" in spec:
        ca = _positive(spec, "clear_aperture", who)
        if ap is not None or "cube_side" in spec:
            raise SceneError(f"{who}: 'clear_aperture' is for a round optic given by 'diameter'")
        if ca > 2 * radius + 1e-9:
            raise SceneError(f"{who}: 'clear_aperture' ({ca:g} mm) is larger than its diameter ({2 * radius:g} mm)")
        if ca < 2 * radius - 1e-9:
            el.clear_aperture = ca
    if "wedge_azimuth_deg" in spec and "wedge_deg" not in spec:
        raise SceneError(f"{who}: 'wedge_azimuth_deg' needs 'wedge_deg'")
    if "wedge_deg" in spec and ("substrate" not in spec or "cube_side" in spec):
        raise SceneError(f"{who}: 'wedge_deg' needs a plate with 'substrate' and 'thickness', without 'cube_side'")
    if "rear_ar_reflectance" in spec and "substrate" not in spec:
        raise SceneError(f"{who}: 'rear_ar_reflectance' needs a 'substrate' and 'thickness'")
    if "face_ar_reflectance" in spec and not {"cube_side", "substrate"} <= spec.keys():
        raise SceneError(f"{who}: 'face_ar_reflectance' needs a 'cube_side' and 'substrate'")
    if "rear_ar_reflectance" in spec and "cube_side" in spec:
        raise SceneError(f"{who}: for 'cube_side' use 'face_ar_reflectance' instead of 'rear_ar_reflectance'")
    if "thickness" in spec and kind != "lens":  # a flat optic's body along its axis (a lens's is its prescription)
        if "cube_side" in spec:
            raise SceneError(f"{who}: 'thickness' is the body of a plate along its axis; a beamsplitter cube is its "
                             "'cube_side' on every side. Drop 'thickness'")
        el.body_thickness = _positive(spec, "thickness", who)
    if "pixel_um" in spec:
        el.pixel_um = _positive(spec, "pixel_um", who)
    if "mode_field_diameter" in spec or "fiber" in spec:
        el.mode_field = _mode_field(spec, who)

    if kind == "lens":
        cs, ks, coeffs, ts, mats, cys = _lens_prescription(spec, who)
        if not isinstance(spec.get("flip", False), bool):
            raise SceneError(f"{who}: 'flip' is true (the lens turned around) or false, got {spec['flip']!r}")
        if spec.get("flip", False):  # the lens turned around: each surface's sag changes sign
            el.lens_flipped = True
            cs, ks = [-c for c in reversed(cs)], list(reversed(ks))
            cys = [None if cy is None else -cy for cy in reversed(cys)]
            coeffs = [tuple(-a for a in co) for co in reversed(coeffs)]
            ts, mats = list(reversed(ts)), list(reversed(mats))
        # A cylindrical lens: its faces are curved along one direction only, the lens's local x turned by
        # cylinder_deg about the axis (0: in the table plane, 90: up); its outline turns with it.
        # A toroidal face ([radius_x, radius_y]) is curved along that local x and y: turned the same way.
        cylinder = "cylinder_deg" in spec
        toroid = any(cy is not None for cy in cys)
        if cylinder or toroid:
            el.turn_deg = _number(spec, "cylinder_deg", who, 0.0)
            frame = _turned(frame, el.turn_deg)
        # How far the faces' profile reaches from the axis (the rim's furthest point), and the distances along the
        # profile that the rim runs over (where the edge meets the faces).
        reach = ap.size[0] if cylinder and ap is not None else radius
        if cylinder:
            rim = [reach * j / 32 for j in range(33)]
        elif ap is not None:
            inner = min(ap.size)
            rim = [inner + (radius - inner) * j / 32 for j in range(33)]
        else:
            rim = [radius]
        outline_key = "'diameter'" if ap is None else "'size'"
        outline = f"diameter {2 * radius}" if ap is None else f"size {2 * ap.size[0]:g} x {2 * ap.size[1]:g}"
        for c, k, cy in zip(cs, ks, cys):
            # A hemispherical blank may end at the equator behind a smaller optical stop.
            equator = (k == 0 and abs(c)*reach == 1 and not cylinder and ap is None
                       and el.clear_aperture and el.clear_aperture < 2*reach)
            if c and cy is None and (1 + k) * c * c * reach * reach >= 1 and not equator:
                raise SceneError(f"{who}: {outline} mm is larger than the surface allows "
                                 f"(R = {1 / c:.3f} mm, conic {k:g}); reduce {outline_key}")
        if toroid:
            _toroid_lens(cs, ks, coeffs, ts, cys, cylinder, radius, ap, who)
        cemented = len(ts) > 1
        for i, t in enumerate(ts if not toroid else ()):  # a toroidal lens is checked by _toroid_lens
            glass = f" of glass {i + 1} ({mats[i]})" if cemented else ""
            key = "'thicknesses'" if cemented else "'thickness'"
            edge = t - sag(cs[i], reach, ks[i], coeffs[i]) + sag(cs[i + 1], reach, ks[i + 1], coeffs[i + 1])
            if edge <= 0:
                raise SceneError(f"{who}: edge thickness{glass} is {edge:.3f} mm; increase {key} or reduce {outline_key}")
            # Aspheric terms can bring the faces together between the centre and the rim: the glass must be
            # thicker than zero at every radius, not only at those two.
            if any(coeffs[i:i + 2]) or any(ks[i:i + 2]):
                rs = [reach * j / 64 for j in range(65)]
                thin, at = min((t - sag(cs[i], r, ks[i], coeffs[i]) + sag(cs[i + 1], r, ks[i + 1], coeffs[i + 1]), r)
                               for r in rs)
                if thin <= 0:
                    raise SceneError(f"{who}: the two faces{glass} cross {at:.3f} mm from the axis (thickness "
                                     f"{thin:.3f} mm there); increase {key} or reduce the aspheric terms")
        coat, band = _ar_coating(spec, who)
        # Light passes within the clear aperture; the glass out to the diameter is held behind an opaque bezel.
        opening, bezel = (el.clear_aperture / 2, radius) if el.clear_aperture else (radius, 0.0)
        from .._native import native

        total, face_z = native.lens_vertices(ts)
        media = ["air", *mats, "air"]
        for i, (c, z) in enumerate(zip(cs, face_z, strict=True)):
            outer = i in (0, len(cs) - 1)  # a coating is on the faces that meet air; a cemented face has none
            el.surfaces.append(Surface(
                f"{name}.s{i + 1}", name, "refract", _offset(pos, axis, z), frame, opening, c, ks[i], media[i],
                media[i + 1], asphere=coeffs[i], stop_radius=bezel, coating_reflectance=coat if outer else None,
                coating_band_nm=band if outer else None, aperture=ap, cylinder=cylinder and cys[i] is None,
                curvature_y=cys[i]))
        el.face_z = tuple(face_z)
        # The edge spans from the front face's rim to the back face's. Where the rim is not at one height (a
        # cylindrical or a rectangular lens) it spans the most of both: a ray meeting the edge just outside a face
        # there is stopped, where it would have met the face from the side.
        if toroid:  # the rim's sag on each outer face, around the outline
            first, last = el.surfaces[0], el.surfaces[-1]
            span = (-total / 2 + min(surface_sag_xy(first, x, y) for x, y in _outline(radius, ap)),
                    total / 2 + max(surface_sag_xy(last, x, y) for x, y in _outline(radius, ap)))
        else:
            span = (-total / 2 + min(sag(cs[0], r, ks[0], coeffs[0]) for r in rim),
                    total / 2 + max(sag(cs[-1], r, ks[-1], coeffs[-1]) for r in rim))
        el.edge = Surface(f"{name}.edge", name, "edge", pos, frame, radius, aperture=ap, edge_span=span)
        return el

    if kind == "prism":
        coat, band = _ar_coating(spec, who)
        _prism(spec, el, frame, coat, band, who)
        return el

    if kind == "ideal_lens":
        f = spec["focal_length"]
        if not _is_number(f) or f == 0:
            raise SceneError(f"{who}: 'focal_length' must be a non-zero number in mm (negative for a diverging lens), got {f!r}")
        housing = _positive(spec, "housing_diameter", who) if "housing_diameter" in spec else 0.0
        if housing and housing <= 2 * radius:
            raise SceneError(f"{who}: 'housing_diameter' ({housing} mm) must be larger than 'diameter' ({2 * radius:g} mm)")
        el.surfaces = [Surface(name, name, "ideal", pos, frame, radius, focal_length=float(f), stop_radius=housing / 2)]
        return el

    if kind in ("grating", "phase_plate"):
        el.surfaces = [_phase_surface(spec, kind, name, pos, frame, radius, ap, el, who)]
        return el

    if kind == "aom":
        el.surfaces = [_aom_surface(spec, name, pos, frame, radius, ap, el, who)]
        return el

    if kind in POLARIZATION_TYPES:
        el.surfaces = [_polarization_surface(spec, kind, name, pos, frame, radius, ap, el, who)]
        return el

    if "tmm" in spec:
        conflict = ({"reflectance", "transmittance", "phase_deg", "sp_phase_deg", "cube_side"} | _PBS_KEYS) & spec.keys()
        if conflict or "substrate" not in spec:
            raise SceneError(f"{who}: tmm requires a splitter plate with substrate and thickness, "
                             f"and replaces the power and phase settings. Remove {sorted(conflict)}")
    polarizing = kind == "beamsplitter" and _polarizing(spec, who)
    if polarizing:
        given = sorted({"reflectance", "transmittance"} & set(spec))
        if given:
            raise SceneError(f"{who}: a polarizing beamsplitter splits by polarization and loses nothing; give its "
                             f"'extinction_ratio' (Tp / Ts, default 1000) and 'reflected_extinction_ratio' (Rs / Rp, "
                             f"default .inf) instead of {given}, or drop 'polarizing: true' for a plain splitter")
        et = _ratio(spec, "extinction_ratio", who, 1000.0, "Tp / Ts: the p light it passes over the s light it passes")
        er = _ratio(spec, "reflected_extinction_ratio", who, math.inf,
                    "Rs / Rp: the s light it reflects over the p light it reflects")
        shares = pbs_shares(et, er)  # Ts, Tp, Rs, Rp
        spec["reflectance"], spec["transmittance"] = (shares[2] + shares[3]) / 2, (shares[0] + shares[1]) / 2  # the shares of unpolarized light
    # A coating that treats s and p light apart: the fractions of each, from an entry of its own (_sp_sides).
    (refl, trans), *p_side = [_fractions(side, kind, who, names) for side, names in _sp_sides(spec, who, polarizing)]
    refl_p, trans_p = p_side[0] if p_side else (None, None)
    sp_phase = _sp_phase(spec, who)
    if (refl_p, trans_p) == (refl, trans) and sp_phase == 0:
        refl_p = trans_p = None  # s and p alike after all: traced as one coating
    phase = _split_phase(spec, refl, trans, who, polarizing) if kind == "beamsplitter" else 90.0
    if kind == "beamsplitter" and refl_p is not None:  # the p light's phase within the same energy bound
        _split_phase({"phase_deg": phase + sp_phase}, refl_p, trans_p, f"{who} (p light: 'phase_deg' + 'sp_phase_deg')",
                     False)
    c = _curvature(spec.get("radius"))
    conic, coeffs = _mirror_shape(spec, c, radius, who) if kind == "mirror" else (0.0, ())
    if footprint is not None and (c or coeffs):
        raise SceneError(f"{who}: a mirror with a rectangular footprint must be planar")
    if not conic and abs(c) * radius >= 1:
        raise SceneError(f"{who}: diameter is larger than the mirror's sphere of curvature")
    if kind == "beamsplitter" and "cube_side" in spec:
        # A cube's splitting plane is its diagonal: side x sqrt(2) wide in the table plane, side tall. It spans
        # the whole cube, so light entering any part of a face meets it.
        side = el.cube_side = _positive(spec, "cube_side", who)
        ap = Aperture("rectangle", (side / math.sqrt(2), side / 2))  # aperture_radius stays the cube's diameter, for the mount
    surface_kind = {"mirror": "mirror", "beamsplitter": "pbs" if polarizing else "split", "detector": "detector",
                    "monitor": "monitor", "block": "absorber",
                    "filter": "split" if spec.get("reflects") else "filter"}[kind]
    opening, bezel = (el.clear_aperture / 2, radius) if el.clear_aperture else (radius, 0.0)
    el.surfaces = [Surface(name, name, surface_kind, pos, frame, opening, c, conic, reflectance=refl,
                           transmittance=trans, aperture=ap, asphere=coeffs, stop_radius=bezel, split_phase_deg=phase,
                           reflectance_p=refl_p, transmittance_p=trans_p, sp_phase_deg=sp_phase,
                           stop_size=(footprint[0] / 2, footprint[1] / 2) if footprint else None)]
    if kind == "monitor":
        direction = spec.get("direction", "both")
        if direction not in ("forward", "backward", "both"):
            raise SceneError(f"{who}: monitor direction must be forward, backward or both")
        el.surfaces[0].monitor_direction = direction
    if polarizing:
        el.surfaces[0].extinction_ratio, el.surfaces[0].reflected_extinction_ratio = et, er
    if kind == "mirror" and c:
        _mirror_depth(el, spec.get("part"), radius, who)
    if kind == "filter":
        el.surfaces[0].profile = _transmission_profile(spec, who)
    if "substrate" in spec and el.cube_side is not None:
        _cube(el, spec, who)
    elif "substrate" in spec:
        _plate(el, spec, who)
        if "tmm" in spec:
            el.surfaces[0].film = plate_table(spec["tmm"], spec["substrate"], who)
    return el


def _substrate(spec: dict, who: str) -> str | float:
    glass = spec["substrate"]
    if isinstance(glass, str):
        if not materials.is_known(glass):
            raise SceneError(f"{who}: 'substrate': {materials.unknown_message(glass)}")
    elif not _is_number(glass) or glass <= 0:
        raise SceneError(f"{who}: 'substrate' needs a glass name or a positive finite index, got {glass!r}")
    return glass


def _cube(el: Element, spec: dict, who: str) -> None:
    """Enclose the diagonal in a square prism. No index step at the split inside the glass.
    The four port faces refract. The two ground ends stop light, as for other prisms."""
    side = el.cube_side
    assert side is not None
    glass = _substrate(spec, who)
    coat = _number(spec, "face_ar_reflectance", who, 0.)
    if not 0 <= coat < 1:
        raise SceneError(f"{who}: 'face_ar_reflectance' must be at least 0 and below 1, got {coat:g}")
    d = side / math.sqrt(2)
    diagonal = el.surfaces[0]
    diagonal.material_before = diagonal.material_after = glass
    _prism({"profile": [(d, 0.), (0., d), (-d, 0.), (0., -d)], "height": side, "material": glass},
           el, diagonal.frame, coat, None, who)
    # _prism appends six surfaces. Keep the original splitter first for reports and pose copies.
    assert el.face_local is not None
    el.face_local = (((0., 0., 0.), _IDENTITY), *el.face_local)


def _plate(el: Element, spec: dict, who: str) -> None:
    """Keep the coating at the placement datum. The mechanical body extends along the axis for
    a filter and against it for a plate splitter. Only the back face tilts for a wedge."""
    front = el.surfaces[0]
    if front.aperture is not None or front.kind == "pbs" or front.profile is not None:
        raise SceneError(f"{who}: 'substrate' needs a round plate with 'diameter', without 'polarizing' "
                         "or 'transmission_profile'")
    if el.body_thickness is None:
        raise SceneError(f"{who}: give a positive 'thickness' in mm for the 'substrate'")
    glass = _substrate(spec, who)
    coat = _number(spec, "rear_ar_reflectance", who, 0.0)
    if not 0 <= coat < 1:
        raise SceneError(f"{who}: 'rear_ar_reflectance' must be at least 0 and below 1, got {coat:g}")
    if el.type == "filter":
        front.material_after = glass
        z = el.body_thickness
    else:
        front.material_before = glass
        z = -el.body_thickness
    el.face_z = (0.0, z)
    el.surfaces.append(Surface(
        f"{el.name}.rear", el.name, "refract", _offset(el.position, el.axis, z), front.frame, front.aperture_radius,
        material_before=front.material_after, material_after=front.material_before,
        stop_radius=front.stop_radius, coating_reflectance=coat))
    el.edge = Surface(f"{el.name}.edge", el.name, "edge", el.position, front.frame, el.outer_radius,
                      edge_span=(min(0.0, z), max(0.0, z)))
    angle = _number(spec, "wedge_deg", who, 0.)
    azimuth = _number(spec, "wedge_azimuth_deg", who, 0.)
    if not math.isfinite(angle) or not math.isfinite(azimuth):
        raise SceneError(f"{who}: give finite angles for wedge_deg and wedge_azimuth_deg")
    if angle == 0:
        return
    # Positive wedge thickens along the specified azimuth in the front frame, for either datum.
    limit = math.degrees(math.atan2(abs(z), el.outer_radius))
    if abs(angle) >= limit:
        raise SceneError(f"{who}: wedge_deg {angle:g} would close the glass at the rim. "
                         f"Use a magnitude below {limit:.10g} degrees or increase thickness")
    from .._native import native

    rear_frame, el.edge.edge_slope = native.wedge(z, angle, azimuth)
    rear = el.surfaces[1]
    rear.aperture_cos = rear_frame[2][2]
    el.face_z = None
    el.face_local = (((0., 0., 0.), _IDENTITY), ((0., 0., z), rear_frame))
    rear.origin, rear.frame = place_face(el.position, front.frame, *el.face_local[1])


MIRROR_DEPTH_DEFAULT = 6.0  # a mirror's substrate behind its vertex where neither it nor its part says (cad)


def _mirror_depth(el: Element, part: str | None, reach: float, who: str) -> None:
    """A curved mirror's substrate is its thickness behind the vertex (mechanics.optic_thickness): a convex face
    whose sag at some radius reaches that deep would leave a body that crosses itself. Refused, naming the depth."""
    depth = el.body_thickness
    if depth is None and part is not None:
        depth = catalog.load_part(part).get("mechanical", {}).get("thickness")
    depth = MIRROR_DEPTH_DEFAULT if depth is None else float(depth)
    s = el.surfaces[0]
    deepest = min(surface_sag(s, reach * i / 32) for i in range(33))
    if deepest <= -depth:
        raise SceneError(f"{who}: its face falls {-deepest:.3g} mm behind its vertex within its opening, as deep as "
                         f"or deeper than its substrate ({depth:g} mm behind the vertex), so its body would cross "
                         f"itself; give it a 'thickness' above {-deepest:.3g} mm, or a longer 'radius' or a smaller "
                         "'diameter'")


def _mirror_shape(spec: dict, c: float, reach: float, who: str) -> tuple[float, tuple[float, ...]]:
    """A curved mirror's conic constant and even asphere terms (0 and none for a sphere or a flat). The conic sag is
    defined only where (1 + conic) c^2 r^2 < 1: the opening's furthest point (`reach`) must lie inside that, which
    for a sphere is r < |R| and for a paraboloid or a hyperboloid (conic <= -1) holds at every radius."""
    if "conic" not in spec and "asphere" not in spec:
        return 0.0, ()
    k = spec.get("conic", 0.0)
    if not _is_number(k):
        raise SceneError(f"{who}: 'conic' is the conic constant of the mirror's surface (0 sphere, -1 paraboloid, "
                         f"below -1 hyperboloid, -1 to 0 prolate ellipsoid, above 0 oblate); got {k!r}")
    k = float(k)
    if k and not c:
        raise SceneError(f"{who}: 'conic' {k:g} shapes a curved mirror; give its vertex 'radius' too (a paraboloid "
                         "of focal length f has radius 2 f), or drop 'conic'")
    coeffs = _coefficients(spec, "asphere", who)
    if c and (1 + k) * c * c * reach * reach >= 1:
        raise SceneError(f"{who}: its opening reaches {reach:g} mm from the axis, beyond the edge of its surface "
                         f"(R = {1 / c:g} mm, conic {k:g}: the sag is defined within "
                         f"{1 / (abs(c) * math.sqrt(1 + k)):.3f} mm of the axis); reduce 'diameter' (or 'aperture'), "
                         "lengthen 'radius' or lower 'conic'")
    return k, coeffs


def _fractions(spec: dict, kind: str, who: str, names: dict[str, str]):
    """A mirror's, splitter's or filter's reflectance and transmittance (None: 1 - reflectance), checked; `names`:
    what to call them in a message where they are one polarization's (_sp_sides)."""
    rn, tn = names.get("reflectance", "reflectance"), names.get("transmittance", "transmittance")
    aoi = AOI_DEFAULT.get(kind)
    refl = _spectrum(spec.get("reflectance", 0.5 if kind == "beamsplitter" else 1.0), rn, who, aoi)
    trans = None if spec.get("transmittance") is None else _spectrum(spec["transmittance"], tn, who, aoi)
    if isinstance(refl, Spectrum) and isinstance(trans, Spectrum) and \
            (refl.n_eff, refl.aoi_deg) != (trans.n_eff, trans.aoi_deg):
        raise SceneError(f"{who}: '{rn}' and '{tn}' are of one coating, so they move with the angle of "
                         f"incidence alike: give them the same 'n_eff' and 'aoi_deg' (now {refl.n_eff}, "
                         f"{refl.aoi_deg:g} deg and {trans.n_eff}, {trans.aoi_deg:g} deg)")
    if kind == "filter":
        # An ideal plane: what it does not pass is absorbed, or with `reflects: true` reflected (a split surface).
        reflects = spec.get("reflects", False)
        if not isinstance(reflects, bool):
            raise SceneError(f"{who}: 'reflects' is true (the filter reflects what it does not pass) or false (it "
                             f"absorbs it, the default); got {reflects!r}")
        if trans is None:
            raise SceneError(f"{who}: '{tn}' is what the filter passes, {_SPECTRUM_FORMS}. Got null")
        if reflects:
            refl = (1.0 - trans) if _is_number(trans) else replace(trans, complement=not trans.complement)
        else:
            refl = 0.0
    _check_sum(refl, trans, who, (rn, tn))
    return refl, trans


def splitter_phase_range(reflectance: float, transmittance: float) -> tuple[float, float]:
    """The phases (deg) of a splitter's reflected amplitude relative to its transmitted one that conserve energy: phase
    phi with |cos phi| <= (1 - R - T) / (2 sqrt(R T)), returned as (lo, hi): phi in [lo, hi] or in [-hi, -lo] (mod
    360), lo <= 90 <= hi. With the same r = sqrt(R) e^(i phi) and t = sqrt(T) from both sides, the splitter's
    scattering matrix S = [[r, t], [t, r]] is passive (it gives out no more power than it takes, for any pair of
    input amplitudes) where I - S^H S is positive semidefinite. S^H S = [[R + T, 2 sqrt(R T) cos phi], [the same,
    R + T]] has eigenvalues R + T +- 2 sqrt(R T) |cos phi|, so the condition is R + T + 2 sqrt(R T) |cos phi| <= 1.
    A lossless splitter (R + T = 1) allows only +-90; R or T zero, any phase (lo 0, hi 180)."""
    R, T = float(reflectance), float(transmittance)
    if R <= 0 or T <= 0:
        return 0.0, 180.0
    bound = (1 - R - T) / (2 * math.sqrt(R * T))
    if bound >= 1:
        return 0.0, 180.0
    lo = math.degrees(math.acos(max(bound, 0.0)))
    return lo, 180.0 - lo


def _split_phase(spec: dict, refl, trans, who: str, polarizing: bool) -> float:
    """A plain beamsplitter's `phase_deg`: the phase of r relative to t (default 90, the lossless value), refused
    where it breaks energy conservation for its reflectance and transmittance (splitter_phase_range)."""
    if "phase_deg" not in spec:
        return 90.0
    v = spec["phase_deg"]
    if polarizing:
        raise SceneError(f"{who}: 'phase_deg' is for a plain splitter; a polarizing beamsplitter is lossless and keeps "
                         "the phase 90 deg. Drop 'phase_deg' or 'polarizing: true'")
    if not _is_number(v) or not math.isfinite(v):
        raise SceneError(f"{who}: 'phase_deg' is the phase of the reflected amplitude relative to the transmitted one, "
                         f"in deg (90 for a lossless splitter); got {v!r}")
    v = float(v)
    if v == 90.0:
        return v
    if not (_is_number(refl) and (trans is None or _is_number(trans))):
        raise SceneError(f"{who}: 'phase_deg' other than 90 needs 'reflectance' and 'transmittance' as numbers (the "
                         "energy bound on the phase is checked for them); give numbers, or drop 'phase_deg'")
    R = float(refl)
    T = 1.0 - R if trans is None else float(trans)
    lo, hi = splitter_phase_range(R, T)
    w = (v + 180.0) % 360.0 - 180.0
    if not (lo - 1e-9 <= abs(w) <= hi + 1e-9):
        span = ("only +-90 deg (it is lossless: give a 'transmittance' below 1 - reflectance for a lossy one)"
                if hi - lo < 1e-9 else f"{lo:.6g} to {hi:.6g} deg or {-hi:.6g} to {-lo:.6g} deg")
        raise SceneError(f"{who}: 'phase_deg' {v:g} breaks energy conservation for reflectance {R:g} and transmittance "
                         f"{T:g}: |cos(phase)| must be at most (1 - R - T) / (2 sqrt(R T)) = "
                         f"{(1 - R - T) / (2 * math.sqrt(R * T)):.4g}, so the phase may be {span}")
    return v
