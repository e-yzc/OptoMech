"""Mirror and splitter substrates, curvature, power and phase."""

from __future__ import annotations

import math
from dataclasses import replace

from ..parts import catalog, materials
from .model import Element, Surface, surface_sag
from .prism import _prism, place_face
from .spectra import _SPECTRUM_FORMS, AOI_DEFAULT, Spectrum, _check_sum, _spectrum
from .values import (
    SceneError,
    _coefficients,
    _is_number,
    _number,
    _offset,
)

_IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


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
