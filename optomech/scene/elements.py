"""An element entry (from the scene or its catalog part) as an Element and its surfaces: the keys each type
takes (_PARAMS), apertures, lens prescriptions and AR coatings, mirrors, splitters and filters, and a splitter's phase
within the energy bound (splitter_phase_range). Phase and polarization elements are built in phase.py and
polarization.py."""

from __future__ import annotations

import math
from typing import Any

from ..parts import catalog
from .apodizer import _transmission_profile
from .articulation import ADJUSTMENT_FIELDS
from .coatings import plate_table
from .lens_specs import _ASPHERE, _lens_prescription, _outline, _toroid_lens
from .lens_specs import _GROUP as _GROUP
from .lens_specs import _SINGLET as _SINGLET
from .model import POLARIZATION_TYPES, Aperture, Element, Surface, surface_sag_xy
from .phase import _aom_surface, _phase_surface
from .polarization import _polarization_surface, _polarizing, _ratio, _sp_phase, _sp_sides, pbs_shares
from .prism import _prism
from .reflectors import MIRROR_DEPTH_DEFAULT as MIRROR_DEPTH_DEFAULT
from .reflectors import _cube, _fractions, _mirror_depth, _mirror_shape, _plate, _split_phase
from .reflectors import splitter_phase_range as splitter_phase_range
from .spectra import _mode_field
from .values import (
    SceneError,
    _axis,
    _check_keys,
    _curvature,
    _is_number,
    _number,
    _offset,
    _positive,
    _turned,
    _vec,
    frame_from_axis,
    sag,
)

_PLACEMENT = {"name", "type", "part", "position", "axis", "yaw_deg", "pitch_deg",
              "mount", "base_deg", "mount_locks", *ADJUSTMENT_FIELDS}
_PLATE_KEYS = {"substrate", "rear_ar_reflectance", "wedge_deg", "wedge_azimuth_deg"}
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
