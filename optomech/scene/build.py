"""A scene file into a Scene: sources, obstacles, the scene-wide checks (every glass, table and fibre band holds
every source wavelength), the `fresnel` and `children` settings, then mechanics.validate. scene_from_dict and
load_scene are the entry points."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from ..geometry import Frame
from ..parts import catalog, materials
from .aiming import PupilAim, aim_path
from .articulation import ADJUSTMENT_FIELDS, articulated
from .elements import _build_element
from .model import C_MM_MHZ, Element, Scene, Source
from .polarization import _source_polarization
from .spectra import Spectrum
from .targets import _build_optimize
from .values import SceneError, _axis, _check_keys, _is_number, _norm, _number, _positive, _vec, frame_from_axis
from .yaml_input import load_yaml

_SOURCE_KEYS = {"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm", "rays", "power", "body",
                "polarization", "linewidth_mhz", "linewidth_nm", "line_shape", "medium"}

# Line shapes of a source's linewidth (_linewidth): each its degree of coherence against path difference.
LINE_SHAPES = ("gaussian", "lorentzian")
# The widest line a source may have, as a share of its optical frequency: the engine traces one wavelength, so a line
# wider than this would want the dispersion of its colours, which it does not trace.
MAX_RELATIVE_LINEWIDTH = 0.05

# Per type: the keys that size the beam (required first), and the default ray count.
_SOURCE_TYPES = {"collimated": (("diameter",), ("diffraction",), 200), "point": (("half_angle_deg",), (), 200),
                 "gaussian": (("waist_diameter",), ("waist_position", "polarization_basis"), 1000), "rays": (("launch",), ("aim",), 0)}
# A scene's own material (_scene_materials): its index is sampled at this many wavelengths evenly over its range_nm,
# both ends included, and must be finite and at least MATERIAL_INDEX_MIN at each. The tracer takes every medium for a
# transparent dielectric (no absorption, no plasma): at least the vacuum's 1. The built-in materials all hold this
# (the lowest, LiF, 1.02 near 11 um).
MATERIAL_SAMPLES = 2001
MATERIAL_INDEX_MIN = 1.0
# The most rays a `rays` source may list.
GIVEN_RAYS_MAX = 1_000_000
# A wave source needs enough rays for its beamlets to overlap into a smooth field.
WAVE_MIN_RAYS = 200


def _linewidth(spec: dict, who: str, wavelength_nm: float, wave: bool) -> tuple[float | None, str]:
    """A source's linewidth: (FWHM in MHz, line shape) from `linewidth_mhz` or `linewidth_nm` (not both) and
    `line_shape`. None where neither is given or it is 0 (fully coherent: the source traces as without it)."""
    given = [k for k in ("linewidth_mhz", "linewidth_nm") if k in spec]
    if not given:
        if "line_shape" in spec:
            raise SceneError(f"{who}: 'line_shape' needs a linewidth: add 'linewidth_mhz' or 'linewidth_nm'")
        return None, "gaussian"
    if len(given) > 1:
        raise SceneError(f"{who}: give the linewidth once, as 'linewidth_mhz' (FWHM in frequency) or 'linewidth_nm' "
                         "(FWHM in wavelength), not both")
    key = given[0]
    v = spec[key]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0):
        raise SceneError(f"{who}: '{key}' must be a number of at least 0 (the line's FWHM; 0: fully coherent), "
                         f"got {v!r}")
    shape = spec.get("line_shape", "gaussian")
    if shape not in LINE_SHAPES:
        raise SceneError(f"{who}: 'line_shape' must be one of {list(LINE_SHAPES)}, got {shape!r}")
    if not wave:
        raise SceneError(f"{who}: '{key}' weighs how the source's paths interfere, which only a source whose field "
                         "is traced has: make it 'type: gaussian' (or collimated with 'diffraction: true'), or remove "
                         f"'{key}'")
    if v == 0:
        return None, "gaussian"
    mhz = float(v) if key == "linewidth_mhz" else C_MM_MHZ * 1e6 * float(v) / wavelength_nm**2
    nu = C_MM_MHZ * 1e6 / wavelength_nm  # the optical frequency, MHz
    if mhz > MAX_RELATIVE_LINEWIDTH * nu:
        raise SceneError(f"{who}: a linewidth of {mhz:.4g} MHz is {100 * mhz / nu:.2g}% of the optical frequency; the "
                         f"engine traces one wavelength, so it takes at most {100 * MAX_RELATIVE_LINEWIDTH:g}% "
                         f"({MAX_RELATIVE_LINEWIDTH * nu:.4g} MHz, {MAX_RELATIVE_LINEWIDTH * wavelength_nm:.3g} nm "
                         f"at {wavelength_nm:g} nm)")
    return mhz, shape


def check_gaussian_divergence(wavelength: float, diameter: float, who: str) -> None:
    # The far-field 1/e^2 half-angle; the beamlets and rays are paraxial about the axis.
    divergence = wavelength * 1e-6 / (math.pi * diameter / 2)
    if divergence > 0.25:
        raise SceneError(f"{who}: a waist of {diameter:g} mm at {wavelength:g} nm diverges at "
                         f"{divergence:.2f} rad, beyond what a paraxial Gaussian beam describes; use a waist of at "
                         f"least {4 * wavelength * 1e-6 / math.pi * 2:.4g} mm")


def _build_source(spec: dict, defaults: dict | None = None) -> Source:
    if isinstance(spec, dict) and "fiber_end" in spec:
        from .fiber_ports import fiber_source

        return fiber_source(spec, defaults or {})
    if not isinstance(spec, dict) or "name" not in spec:
        raise SceneError(f"every source needs a 'name': {spec!r}")
    who = f"source '{spec['name']}'"
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise SceneError(f"{who}: 'name' must be text, got {spec['name']!r}")
    kind = spec.get("type")
    if not isinstance(kind, str) or kind not in _SOURCE_TYPES:
        raise SceneError(f"{who}: 'type' must be one of {sorted(_SOURCE_TYPES)}, got {kind!r}")
    required, optional, default_rays = _SOURCE_TYPES[kind]
    _check_keys(spec, _SOURCE_KEYS | set(required) | set(optional), {"position", "wavelength_nm", *required}, who)
    given, aim = None, None
    if kind == "rays":
        if "rays" in spec:
            raise SceneError(f"{who}: a 'rays' source launches the rays it lists in 'launch', so it takes no 'rays' "
                             "count; drop 'rays'")
        xy: list[tuple[float, float]] | None = [] if "aim" in spec else None
        given = _given_rays(spec.get("launch"), who, xy)
        if xy is not None:
            block = spec["aim"]
            if not isinstance(block, dict):
                raise SceneError(f"{who}: 'aim' needs a mapping with 'target' and optional 'via'")
            _check_keys(block, {"target", "via"}, {"target"}, f"{who}: 'aim'")
            aim = PupilAim(block["target"], xy, block.get("via", ()))
        rays = len(given)
    else:
        rays = spec.get("rays", default_rays)
    if not isinstance(rays, int) or isinstance(rays, bool) or rays < 1:
        raise SceneError(f"{who}: 'rays' must be a positive integer, got {rays!r}")
    sizes = {key: _positive(spec, key, who) for key in required if key != "launch"}
    if kind == "point" and sizes["half_angle_deg"] >= 90:
        raise SceneError(f"{who}: 'half_angle_deg' must be below 90")
    diffraction = spec.get("diffraction", False)
    if not isinstance(diffraction, bool):
        raise SceneError(f"{who}: 'diffraction' must be true or false, got {diffraction!r}")
    basis = spec.get("polarization_basis", "projected_x")
    if basis not in ("projected_x", "lp01"):
        raise SceneError(f"{who}: 'polarization_basis' must be projected_x or lp01")
    waist_position = _number(spec, "waist_position", who, 0.0)
    wavelength = _positive(spec, "wavelength_nm", who)
    if kind == "gaussian":
        check_gaussian_divergence(wavelength, sizes["waist_diameter"], who)
    if (kind == "gaussian" or diffraction) and rays < WAVE_MIN_RAYS:
        raise SceneError(f"{who}: a source whose field is traced needs at least {WAVE_MIN_RAYS} rays so its beamlets "
                         f"overlap into a smooth field; got {rays}")
    linewidth, line_shape = _linewidth(spec, who, wavelength, kind == "gaussian" or diffraction)
    body = spec.get("body")
    if body is not None:
        dims = body.get("size") if isinstance(body, dict) and set(body) == {"size"} else None
        if not (isinstance(dims, (list, tuple)) and len(dims) == 3 and all(_is_number(v) and v > 0 for v in dims)):
            raise SceneError(f"{who}: 'body' must be {{size: [length, width, height]}} in mm (a generic laser box "
                             f"behind the beam exit), got {body!r}")
        body = tuple(float(v) for v in dims)
    return Source(
        name=spec["name"],
        type=kind,
        position=_vec(spec, "position", who),
        frame=frame_from_axis(_axis(spec, who)),
        wavelength_nm=wavelength,
        rays=rays,
        power=_positive({"power": spec.get("power", 1.0)}, "power", who),
        body=body,
        waist_position=waist_position,
        diffraction=diffraction,
        polarization=_source_polarization(spec, who),
        polarization_given="polarization" in spec,
        reciprocal_basis=basis == "lp01",
        linewidth_mhz=linewidth,
        line_shape=line_shape,
        medium=_medium(spec, who, kind == "gaussian" or diffraction),
        given=given,
        aim=aim,
        diameter=sizes.get("diameter", 0.0),
        half_angle_deg=sizes.get("half_angle_deg", 0.0),
        waist_diameter=sizes.get("waist_diameter", 0.0),
    )


def _given_rays(launch, who: str, xy: list[tuple[float, float]] | None = None) -> tuple[tuple[float, ...], ...]:
    """A `rays` source's `launch`: a list of {offset: [x, y, z] (mm, default the source's position), direction:
    [x, y, z], power: share (default 1)}, in the source's frame (z its axis). Each as (offset, unit direction, power
    share), the shares summing to 1."""
    form = ("'launch' lists the rays, each {offset: [x, y, z] in mm from 'position' (default [0, 0, 0]), direction: "
            "[x, y, z], power: a weight (default 1)}, in the source's frame: z along its axis, x and y across it")
    if not isinstance(launch, list) or not launch:
        raise SceneError(f"{who}: {form}; got {launch!r}")
    if len(launch) > GIVEN_RAYS_MAX:
        raise SceneError(f"{who}: 'launch' lists {len(launch)} rays; at most {GIVEN_RAYS_MAX}")
    rows = []
    for i, r in enumerate(launch):
        where = f"{who}: ray {i + 1} of 'launch'"
        if not isinstance(r, dict):
            raise SceneError(f"{where}: {form}; got {r!r}")
        key = "direction" if xy is None else "target_xy"
        _check_keys(r, {"offset", key, "power"}, {key}, where)
        off = _vec(r, "offset", where) if "offset" in r else (0.0, 0.0, 0.0)
        if xy is None:
            d = _vec(r, "direction", where)
        else:
            point = r["target_xy"]
            if not (isinstance(point, (list, tuple)) and len(point) == 2 and all(_is_number(v) for v in point)):
                raise SceneError(f"{where}: 'target_xy' must be two finite local coordinates in mm")
            xy.append((float(point[0]), float(point[1])))
            d = (0.0, 0.0, 1.0)  # replaced at launch using the current scene
        try:
            direction = _norm(d)
        except SceneError:
            raise SceneError(f"{where}: 'direction' must not be zero") from None
        w = r.get("power", 1.0)
        if not _is_number(w) or not w > 0:
            raise SceneError(f"{where}: 'power' is the ray's weight, a positive number; got {w!r}")
        rows.append((*off, *direction, float(w)))
    total = sum(r[6] for r in rows)
    return tuple((*r[:6], r[6] / total) for r in rows)


def _medium(spec: dict, who: str, wave: bool) -> str | float | None:
    """A source's `medium`: a material name (or one of the scene's own) or a constant index; None for air."""
    if "medium" not in spec:
        return None
    m = spec["medium"]
    if not materials.is_known(m) or not (isinstance(m, str) or _is_number(m)):
        if _is_number(m):
            raise SceneError(f"{who}: 'medium' as a constant index must be positive, not {m}")
        raise SceneError(f"{who}: 'medium': {materials.unknown_message(str(m))}")
    if wave:
        raise SceneError(f"{who}: a source whose field is traced starts in air (its beamlets are of the wavelength in "
                         "air); drop 'medium', or make it a 'point', 'collimated' or 'rays' source")
    if isinstance(m, str):
        return materials.resolve(m)
    return float(m)

def set_rays(scene: Scene, rays: int) -> None:
    """Give every source this many rays, held to the same limits as 'rays' in the scene file."""
    if not isinstance(rays, int) or isinstance(rays, bool) or rays < 1:
        raise SceneError(f"'rays' must be a positive integer, got {rays!r}")
    wave = [src.name for src in scene.sources if src.wave]
    if wave and rays < WAVE_MIN_RAYS:
        raise SceneError(f"'rays' of {rays} is too few for {', '.join(repr(n) for n in wave)}: a source whose field is "
                         f"traced needs at least {WAVE_MIN_RAYS} rays so its beamlets overlap into a smooth field")
    for src in scene.sources:
        if src.given is None:  # a 'rays' source launches what it lists
            src.rays = rays


# The memory a trace takes per launched ray, in bytes, in a scene of up to RAY_SURFACES optical surfaces: its
# segments (every ray's, as a drawing keeps them), the live arrays of the bounce loop, its ghost rays and the report.
# Measured (process peak RSS of one trace, 2026-12-17) on the examples at 20 000 to 240 000 rays with the default
# ghost order: 2.2 to 2.7 kB for a geometric source without ghosts (spectrometer, beam_expander, compact_296,
# cage_stack) and 6.7 to 9.1 kB with them at 80 000 rays (the ghost rays add 0.36 to 0.51 GB, bounded by the ghost
# budget), 14 to 51 kB for one whose field is traced (confocal_spectrometer, fiber_to_fiber, example_confocal,
# michelson: the four more traces of its beamlets, an interferometer traced twice as unpolarized light). Rounded up.
RAY_BYTES = 10e3
WAVE_RAY_BYTES = 55e3
# A ray keeps a segment for each surface it meets (up to the 64 bounces of a trace): about 0.22 kB each (14 kB a ray
# where every ray meets 64 surfaces), so past RAY_SURFACES optical surfaces the bytes a ray grow with their number, up
# to RAY_SURFACES_MAX. The surfaces a ray passes just outside of cost nothing a ray and surface: the rays x surfaces
# clipping matrix is taken trace.CLIP_CHUNK_BYTES at a time and reduced at once to tallies and each ray's first such
# surface (kernels.clip_reduce). Measured (process peak RSS, 2026-12-17): 200 000 rays each passing just outside
# 1 280 of 2 000 apertures, 1.7 GB without segments (10.7 GB while each such event was kept).
RAY_SURFACES = 32
RAY_SURFACES_MAX = 64
# The most memory a trace may be expected to take without an explicit go-ahead (allow_large): 400 000 geometric rays,
# about 73 000 whose field is traced (in a scene of up to 32 surfaces; half of that at 64 and more).
TRACE_BYTES_MAX = 4e9


def _ray_scale(scene: Scene) -> float:
    return max(1.0, min(len(scene.surfaces), RAY_SURFACES_MAX) / RAY_SURFACES)


def trace_bytes(scene: Scene) -> float:
    """Estimated bytes of one trace, shared by scene validation and finite-difference batching."""
    return _ray_scale(scene) * sum(src.rays * (WAVE_RAY_BYTES if src.wave else RAY_BYTES) for src in scene.sources)


def check_rays(scene: Scene, allow_large: bool = False) -> None:
    """Refuse a scene whose rays would take more than TRACE_BYTES_MAX of memory to trace (estimated from RAY_BYTES and
    WAVE_RAY_BYTES, grown with the optical surfaces past RAY_SURFACES), unless allow_large: the message names the
    largest source, the rays asked for and the estimate, and how to go ahead (--allow-large on the command line,
    allow_large: true in a tool call)."""
    surfaces = len(scene.surfaces)
    scale = _ray_scale(scene)
    need = trace_bytes(scene)
    if allow_large or need <= TRACE_BYTES_MAX:
        return
    big = max(scene.sources, key=lambda s: s.rays)
    total = sum(src.rays for src in scene.sources)
    per = (f"about {scale * RAY_BYTES / 1e3:g} kB a ray, {scale * WAVE_RAY_BYTES / 1e3:g} kB where the field is "
           "traced" + (f", in a scene of {surfaces} optical surfaces" if scale > 1 else ""))
    raise SceneError(
        f"source '{big.name}' asks for {big.rays} rays ({total} in all over {len(scene.sources)} source(s)); a trace "
        f"of them would take about {need / 1e9:.3g} GB of memory ({per}), more than the "
        f"{TRACE_BYTES_MAX / 1e9:g} GB traced without asking. Nothing was traced. Lower 'rays' (or the rays override), "
        "or, to trace it anyway, run it again with --allow-large on the command line or allow_large: true in the "
        "tool call")

def _build_obstacle(spec, i: int) -> dict:
    who = f"obstacle {i + 1}"
    if not isinstance(spec, dict):
        raise SceneError(f"{who}: must be a box or convex solid mapping, got {spec!r}")
    who = f"obstacle '{spec.get('name', i + 1)}'"
    if "vertices" in spec or "faces" in spec:
        from ..mechanics import convex_blocker

        keys = {"name", "vertices", "faces"}
        _check_keys(spec, keys, keys, who)
        vertices = spec["vertices"]
        if not isinstance(vertices, (list, tuple)):
            raise SceneError(f"{who}: 'vertices' must be a list of world XYZ points")
        points = [_vec({"vertex": v}, "vertex", who) for v in vertices]
        try:
            shape = convex_blocker(spec["name"], points, spec["faces"])
        except ValueError as exc:
            raise SceneError(str(exc)) from exc
        return {"name": shape.owner, "convex": shape}
    _check_keys(spec, {"name", "center", "size", "yaw_deg", "axes"}, {"name", "center", "size"}, who)
    size = spec["size"]
    if not (isinstance(size, (list, tuple)) and len(size) == 3 and all(_is_number(v) and v > 0 for v in size)):
        raise SceneError(f"{who}: 'size' must be three positive numbers [x, y, z] in mm, got {size!r}")
    center = _vec(spec, "center", who)
    out = {"name": str(spec["name"]), "center": center, "size": tuple(float(v) for v in size),
           "yaw_deg": _number(spec, "yaw_deg", who, 0.0)}
    if "axes" in spec:
        if "yaw_deg" in spec:
            raise SceneError(f"{who}: give either 'yaw_deg' or 'axes', not both")
        axes = spec["axes"]
        if not isinstance(axes, (tuple, list)) or len(axes) != 3:
            raise SceneError(f"{who}: 'axes' must give the three local axes as rows")
        x, y, z = (_vec({"axis": row}, "axis", who) for row in axes)
        try:
            out["axes"] = Frame(center, (x, y, z)).axes
        except (ValueError, TypeError) as exc:
            raise SceneError(f"{who}: {exc}") from exc
    return out


def _check_dispersion_ranges(sources: list[Source], elements: list[Element]) -> None:
    """Every glass must have dispersion data at every source wavelength: its formula is not extrapolated. A source's
    medium, at its own wavelength."""
    for src in sources:
        band = None if src.medium is None else materials.valid_range_um(src.medium)
        if band is not None and not band[0] <= src.wavelength_nm / 1000 <= band[1]:
            raise SceneError(f"source '{src.name}': its medium {src.medium!r} has dispersion data for "
                             f"{band[0] * 1000:g}-{band[1] * 1000:g} nm only, and the source is at "
                             f"{src.wavelength_nm:g} nm")
    for el in elements:
        mats = dict.fromkeys([m for s in el.surfaces if s.kind == "refract"
                              for m in (s.material_before, s.material_after) if isinstance(m, str)]
                             + [s.blaze_material for s in el.surfaces if isinstance(s.blaze_material, str)])
        for mat in mats:
            band = materials.valid_range_um(mat)
            if band is None:
                continue
            for src in sources:
                if not band[0] <= src.wavelength_nm / 1000 <= band[1]:
                    raise SceneError(
                        f"element '{el.name}': material {mat!r} has dispersion data for {band[0] * 1000:g}-"
                        f"{band[1] * 1000:g} nm only, and source '{src.name}' is at {src.wavelength_nm:g} nm. "
                        "Use a material made for that wavelength, or give the index as a number")


def _check_indices(sources: list[Source], elements: list[Element]) -> None:
    """Every index the tracer computes (a source's medium, every refracting material and blaze material of the
    elements: catalog glass, a scene's own material or a number) must be finite and at least MATERIAL_INDEX_MIN at
    every source wavelength that meets it. _scene_materials samples a scene's own material over its range, which can
    step over a pole of its formula; a source sitting on that pole is caught here. After _check_dispersion_ranges, so
    every wavelength is within its material's band."""
    def check(mat, src: Source, who: str) -> None:
        with np.errstate(all="ignore"):
            n = float(np.asarray(materials.refractive_index(mat, src.wavelength_nm / 1000), dtype=float))
        if math.isfinite(n) and n >= MATERIAL_INDEX_MIN:
            return
        if not isinstance(mat, str):
            raise SceneError(f"{who}: the constant index {n:g} is below {MATERIAL_INDEX_MIN:g} (source '{src.name}', "
                             f"{src.wavelength_nm:g} nm); the tracer takes every medium for a transparent dielectric, "
                             f"with an index of at least {MATERIAL_INDEX_MIN:g}")
        name = mat.split(" [scene ")[0]  # a scene's own material by the name the scene gives it
        hint = ("its formula has a pole there" if not math.isfinite(n) else
                f"the index must be at least {MATERIAL_INDEX_MIN:g} (a transparent medium, which the tracer takes it for)")
        raise SceneError(f"{who}: material '{name}' has an index of {n:.6g} at {src.wavelength_nm:g} nm, the "
                         f"wavelength of source '{src.name}': {hint}. Check its coefficients (for wavelengths in um) "
                         "and formula, move the source's wavelength, or use another material")

    for src in sources:
        if src.medium is not None:
            check(src.medium, src, f"source '{src.name}': 'medium'")
    for el in elements:
        mats = dict.fromkeys([m for s in el.surfaces if s.kind == "refract"
                              for m in (s.material_before, s.material_after)]
                             + [s.blaze_material for s in el.surfaces if s.blaze_material is not None])
        for mat in mats:
            for src in sources:
                check(mat, src, f"element '{el.name}'")


def _check_mode_fields(sources: list[Source], elements: list[Element]) -> None:
    """A fibre's mode field diameter is known only in its band (a catalog fibre: where it is single-mode; a table:
    its span), and every source must lie in it: below a fibre's cutoff it is not single-mode, and nothing is
    extrapolated."""
    for el in elements:
        mode_field = el.mode_field
        band = mode_field.band_nm if mode_field is not None else None
        if mode_field is None or band is None:
            continue
        for src in sources:
            if band[0] <= src.wavelength_nm <= band[1]:
                continue
            part = mode_field.fiber
            if part is None:
                raise SceneError(
                    f"element '{el.name}': its 'mode_field_diameter' table covers {band[0]:g}-{band[1]:g} nm only, "
                    f"and source '{src.name}' is at {src.wavelength_nm:g} nm. Extend the table to that wavelength "
                    "(it is never extrapolated)")
            vendor = catalog.load_part(part)["vendor"]
            fits = [r["part_number"] for r in catalog.list_parts(catalog.FIBER_KIND, vendor)
                    if r["optical"]["wavelength_range_nm"][0] <= src.wavelength_nm
                    <= r["optical"]["wavelength_range_nm"][1]]
            raise SceneError(
                f"element '{el.name}': fibre '{part}' is single-mode and specified from {band[0]:g} to {band[1]:g} nm "
                f"only (below its band, past the cutoff, it guides more than one mode), and source '{src.name}' is at "
                f"{src.wavelength_nm:g} nm. Choose a fibre whose band holds every source"
                + (f" ({vendor} fibres that hold this one: {', '.join(sorted(fits))})" if fits else "")
                + ", or change the source's wavelength")


def _check_spectra(sources: list[Source], elements: list[Element]) -> None:
    """A reflectance, transmittance or efficiency given as a table must cover every source wavelength: it is not
    extrapolated."""
    for el in elements:
        for s in el.surfaces:
            if s.film is not None:
                for src in sources:
                    if src.wavelength_nm not in s.film.wavelengths:
                        raise SceneError(f"element '{el.name}': add {src.wavelength_nm:g} nm for '{src.name}' "
                                         "to the tmm table. Wavelengths must match exactly")
            sfx = ".s" if s.sp_coated else ""
            fractions = [("reflectance" + sfx, s.reflectance), ("transmittance" + sfx, s.transmittance)]
            fractions += [("reflectance.p", s.reflectance_p), ("transmittance.p", s.transmittance_p)]
            fractions += [(f"orders[{j}].efficiency" if len(s.efficiencies) > 2 else
                           ("efficiency", "second_order.efficiency")[j], e) for j, e in enumerate(s.efficiencies)]
            for key, x in fractions:
                band = x.band_nm if isinstance(x, Spectrum) else None
                if band is None:
                    continue
                for src in sources:
                    if not band[0] <= src.wavelength_nm <= band[1]:
                        if el.type == "filter" and key.startswith("reflectance"):
                            # a reflecting filter's reflectance is what its table does not pass
                            key = key.replace("reflectance", "transmittance")
                        raise SceneError(
                            f"element '{el.name}': its '{key}' table covers {band[0]:g}-{band[1]:g} nm only, and "
                            f"source '{src.name}' is at {src.wavelength_nm:g} nm. Extend the table to that wavelength "
                            "(it is never extrapolated), or use an edge or band form, which hold at every wavelength")


GHOST_ORDER_MAX = 8  # the GPU engines' ray flags hold up to 15


def _ghost_order(spec) -> int | None:
    """The scene's `fresnel: {ghost_order: N}`, checked; None where it has none."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise SceneError("scene: 'fresnel' must be a mapping, e.g. {ghost_order: 2}")
    _check_keys(spec, {"ghost_order"}, set(), "fresnel")
    n = spec.get("ghost_order")
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= GHOST_ORDER_MAX:
        raise SceneError(f"fresnel: 'ghost_order' must be a whole number from 0 (Fresnel reflections lost) to "
                         f"{GHOST_ORDER_MAX}, not {n!r}; 2 traces the ghosts of up to two reflections, the first that "
                         "travel on with the beam")
    return n


def _min_child_power(spec) -> float | None:
    """The scene's `children: {min_power: X}`, checked; None where it has none."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise SceneError("scene: 'children' must be a mapping, e.g. {min_power: 0.001}")
    _check_keys(spec, {"min_power"}, set(), "children")
    x = spec.get("min_power")
    if x is None:
        return None
    if not (_is_number(x) and 0 <= x < 1):
        raise SceneError(f"children: 'min_power' is the share of its parent ray's power a new ray (the reflected light "
                         f"of a split, a ghost reflection, a second diffraction order) must exceed to be traced, from "
                         f"0 (only rays of no power are dropped) to below 1, e.g. 0.001; got {x!r}")
    return float(x)


COUPLING_MODELS = ("paraxial", "field")


def _coupling_model(spec) -> str:
    """The scene's `coupling: {model}`, checked; 'paraxial' where it has none."""
    if spec is None:
        return "paraxial"
    if not isinstance(spec, dict):
        raise SceneError("scene: 'coupling' must be a mapping, e.g. {model: field}")
    _check_keys(spec, {"model"}, set(), "coupling")
    model = spec.get("model", "paraxial")
    if model not in COUPLING_MODELS:
        raise SceneError(f"coupling: 'model' must be 'paraxial' (the default: the Gaussian beam along each source's "
                         f"chief ray and the rays' wavefront error, a few rays) or 'field' (the traced field, exact for "
                         f"any aberration, five traces of every ray), not {model!r}")
    return str(model)


def _physical_field(scene: Scene, spec: dict) -> dict:
    if not isinstance(spec, dict) or spec.get("model") != "physical":
        raise SceneError("field needs model: physical, source and detector")
    required = {"model", "source", "detector"}
    options = {"solver", "propagation", "samples", "padding", "width_mm", "output_width_mm", "plane_widths_mm"}
    _check_keys(spec, required | options, required, "field")
    if "propagation" in spec and "solver" in spec:
        raise SceneError("Choose either solver or propagation in field")
    solver = spec.get("solver", spec.get("propagation", "auto"))
    if solver not in ("auto", "angular_spectrum", "scaled", "surface", "mesh"):
        raise SceneError("field propagation must be angular_spectrum, auto, scaled, surface or mesh")
    src = next((s for s in scene.sources if s.name == spec["source"]), None)
    if src is None:
        raise SceneError(f"field: unknown source {spec['source']!r}")
    scene.detector_direction(spec["detector"], "forward")
    from ..wave.angular import AngularGrid

    grid = AngularGrid(spec.get("width_mm", 1.), spec.get("samples", 512), src.wavelength_nm, spec.get("padding", 2))
    if "output_width_mm" in spec:
        AngularGrid(spec["output_width_mm"], grid.samples, src.wavelength_nm, grid.padding)
    extra = {}
    if "plane_widths_mm" in spec:
        from ..wave.scaled import check_planes

        check_planes(spec["plane_widths_mm"], solver, spec.get("output_width_mm"), grid.samples,
                     src.wavelength_nm, grid.padding)
        extra["plane_widths_mm"] = dict(spec["plane_widths_mm"])
    return dict(source=src.name, detector=spec["detector"], width_mm=spec.get("width_mm"),
                solver=solver, output_width_mm=spec.get("output_width_mm"),
                samples=grid.samples, padding=grid.padding, **extra)


def scene_from_dict(data: dict, *, _installation: Scene | None = None) -> Scene:
    from ..mechanics.stacks import MOUNT_KEYS

    if not isinstance(data, dict):
        raise SceneError("scene file must be a mapping with 'sources' and 'elements'")
    _check_keys(data, {"name", "sources", "elements", "table", "mount_defaults", "optimize", "obstacles", "fresnel", "cages",
                       "children", "coupling", "materials", "field", "tolerancing"},
                {"sources", "elements"}, "scene")
    if "tolerancing" in data and not isinstance(data["tolerancing"], dict):
        raise SceneError("expected tolerancing mapping")
    for key in ("sources", "elements"):
        if not isinstance(data[key] or [], list):
            raise SceneError(f"scene: '{key}' must be a list of mappings, one per {key[:-1]}, got {data[key]!r}")
    if data.get("materials"):
        own = _scene_materials(data["materials"])
        data = {**data, "sources": _renamed(data["sources"], own), "elements": _renamed(data["elements"], own)}
    if not isinstance(data.get("obstacles") or [], list):
        raise SceneError("scene: 'obstacles' must be a list of box or convex solid mappings")
    obstacles = [_build_obstacle(o, i) for i, o in enumerate(data.get("obstacles") or [])]
    defaults = _part_numbers(data.get("mount_defaults") or {}, "mount_defaults")
    sources: list[Source] = []
    for spec in data["sources"] or []:
        if isinstance(spec, dict) and "bundle" in spec:
            from ..rays.bundle import expand_sources

            sources.extend(expand_sources(spec))
        elif isinstance(spec, dict) and isinstance(spec.get("wavelength_nm"), list):
            lines = spec["wavelength_nm"]
            if not lines or not all(_is_number(w) and w > 0 for w in lines) or len(set(lines)) != len(lines):
                raise SceneError("wavelength_nm requires distinct, positive finite wavelengths in nm.")
            # Trace each line independently with the same pupil sampling. Only the first owns hardware.
            for i, nm in enumerate(lines):
                channel = _build_source({**spec, "wavelength_nm": nm}, defaults)
                channel.power /= len(lines)
                channel.spectral_parent = channel.name
                if i:
                    channel.name += f" [{nm} nm]"
                    channel.body = None
                sources.append(channel)
        else:
            sources.append(_build_source(spec, defaults))
    if not sources:
        raise SceneError("scene has no sources")
    from .fiber_ports import fiber_receiver

    elements = [fiber_receiver(e, sources) if isinstance(e, dict) and "fiber_end" in e else _build_element(e)
                for e in data["elements"] or []]
    for spec, el in zip(data["elements"] or [], elements):
        if "mount_locks" in spec:
            locks = spec["mount_locks"]
            if "mount" not in spec:
                raise SceneError(f"element '{el.name}': 'mount_locks' requires a resolved 'mount'.")
            if (not isinstance(locks, list) or any(not isinstance(role, str) or role not in MOUNT_KEYS for role in locks)
                    or len(locks) != len(set(locks))):
                raise SceneError(f"element '{el.name}': 'mount_locks' must list distinct hardware roles.")
            el.mount_locks = tuple(locks)
        if "mount" in spec:
            parts = _part_numbers(spec["mount"], f"element '{el.name}': 'mount'")
            el.mount = {**defaults, **parts} if el.mount_locks is None else parts
    names = [s.name for s in sources] + [e.name for e in elements] + [o["name"] for o in obstacles]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SceneError(f"names must be unique; duplicated: {dupes}")
    # A waveplate without a part or a design wavelength is designed for the scene's one wavelength; with several, which
    # one is a choice the scene must make (taking the first source's would let the order of the sources set it).
    colours = sorted({s.wavelength_nm for s in sources})
    for el in elements:
        for s in el.surfaces:
            if s.kind == "waveplate" and s.design_wavelength_nm is None:
                if len(colours) != 1:
                    raise SceneError(f"element '{el.name}': give 'design_wavelength_nm', the wavelength its retardance "
                                     f"holds at; the sources have {len(colours)} wavelengths "
                                     f"({', '.join(f'{c:g}' for c in colours)} nm), so it has no default")
                s.design_wavelength_nm = colours[0]
    _check_dispersion_ranges(sources, elements)
    _check_indices(sources, elements)
    _check_mode_fields(sources, elements)
    _check_spectra(sources, elements)
    scene = Scene(name=str(data.get("name", "untitled")), sources=sources, elements=elements,
                  table=_table(data.get("table")),
                  obstacles=obstacles, ghost_order=_ghost_order(data.get("fresnel")),
                  min_child_power=_min_child_power(data.get("children")),
                  coupling_model=_coupling_model(data.get("coupling")))
    from .. import mechanics

    # Resolve the installed hardware before applying any offsets. Tracing,
    # aiming and the optimizer all see the resulting optical pose.
    mechanics.validate(scene)
    z0 = 0.0  # scene coordinates put the breadboard top at z = 0
    for i, spec in enumerate(data["elements"] or []):
        if not ADJUSTMENT_FIELDS.isdisjoint(spec):
            seat = _installation.elements[i] if _installation and i < len(_installation.elements) else None
            elements[i] = articulated(elements[i], spec, z0, seat=seat)
    if "field" in data:
        scene.physical_field = _physical_field(scene, data["field"])
    for source in sources:
        if source.aim is not None:
            aim_path(scene, source)
    if data.get("optimize") is not None:
        scene.optimize = _build_optimize(data["optimize"], data, sources, elements, z0)
    if "cages" in data:
        from ..mechanics.cages import validate_cages

        scene.cages = validate_cages(scene, data["cages"], set(names))
    return scene


def _part_numbers(spec, who: str) -> dict:
    """A mount entry (or `mount_defaults`): a mapping of roles to part numbers, each a text."""
    if not isinstance(spec, dict):
        raise SceneError(f"{who} must be a mapping of part numbers, e.g. {{post: TR50/M, post_holder: PH50/M}}, "
                         f"got {spec!r}")
    bad = {k: v for k, v in spec.items() if not isinstance(v, str)}
    if bad:
        raise SceneError(f"{who}: each entry is a catalog part number (text); got {bad!r}")
    return spec


def _table(spec) -> dict | None:
    """The scene's `table`: {part: BREADBOARD, corner: [x, y] (mm, default [0, 0])}; None where it has none."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise SceneError(f"table: must be a mapping {{part: BREADBOARD, corner: [x, y]}}, got {spec!r}")
    _check_keys(spec, {"part", "corner"}, {"part"}, "table")
    if not isinstance(spec["part"], str):
        raise SceneError(f"table: 'part' is a breadboard's part number (text), got {spec['part']!r}")
    corner = spec.get("corner", [0, 0])
    if not (isinstance(corner, (list, tuple)) and len(corner) == 2 and all(_is_number(v) for v in corner)):
        raise SceneError(f"table: 'corner' must be [x, y], two finite numbers in mm, got {corner!r}")
    return spec


def _scene_materials(block) -> dict[str, str]:
    """A scene's own materials (`materials: {NAME: {formula, coefficients, range_nm, n_is_absolute?}}`, the
    refractiveindex.info dispersion formulas 1-9 with their coefficients for wavelengths in um), registered with
    parts.materials: each name (as materials match names: no case, spaces, hyphens or underscores) to the name the
    engine reads it by."""
    form = ("'materials' maps each name to {formula: 1-9 (refractiveindex.info's dispersion formulas: 1 and 2 "
            "Sellmeier, 3 polynomial, 5 Cauchy, ...), coefficients: [...] (for wavelengths in um, as the database "
            "gives them), range_nm: [lo, hi] (where the data holds), n_is_absolute: true|false (optional)}")
    if not isinstance(block, dict):
        raise SceneError(f"scene: {form}; got {block!r}")
    names: dict[str, str] = {}
    for name, rec in block.items():
        if not isinstance(name, str) or not isinstance(rec, dict):
            raise SceneError(f"scene: {form}; got {name!r}: {rec!r}")
        key = materials._key(name)
        if key in names:
            raise SceneError(f"duplicate material names {names[key]!r} and {name!r}: matching ignores case, spaces, "
                             "hyphens and underscores. Give each glass a distinct name")
        names[key] = name
    out: dict[str, str] = {}
    for key, name in names.items():
        rec = block[name]
        who = f"material '{name}'"
        _check_keys(rec, {"formula", "coefficients", "range_nm", "n_is_absolute"}, {"formula", "coefficients", "range_nm"},
                    who)
        f, c, band = rec["formula"], rec["coefficients"], rec["range_nm"]
        if not (isinstance(f, int) and not isinstance(f, bool) and 1 <= f <= 9):
            raise SceneError(f"{who}: 'formula' must be one of refractiveindex.info's dispersion formulas 1 to 9, "
                             f"got {f!r}")
        if not (isinstance(c, list) and c and all(_is_number(v) for v in c)):
            raise SceneError(f"{who}: 'coefficients' must be a list of numbers, got {c!r}")
        if not (isinstance(band, list) and len(band) == 2 and all(_is_number(v) and v > 0 for v in band)
                and band[0] < band[1]):
            raise SceneError(f"{who}: 'range_nm' must be [lo, hi] in nm with 0 < lo < hi, got {band!r}")
        absolute = rec.get("n_is_absolute")
        if absolute is not None and not isinstance(absolute, bool):
            raise SceneError(f"{who}: 'n_is_absolute' must be true or false, got {absolute!r}")
        try:
            internal = materials.register(name, f, c, (band[0] / 1000, band[1] / 1000), absolute)
        except ValueError as e:
            raise SceneError(f"{who}: {e}") from None
        wl = np.linspace(band[0], band[1], MATERIAL_SAMPLES)
        with np.errstate(all="ignore"):
            index = np.asarray(materials.refractive_index(internal, wl / 1000), dtype=float)
        bad = ~np.isfinite(index)
        i = int(np.argmax(bad)) if bad.any() else int(np.argmin(index))
        if bad.any() or index[i] < MATERIAL_INDEX_MIN:
            raise SceneError(f"{who}: its formula gives an index of {float(index[i]):.6g} at {wl[i]:.6g} nm, within "
                             f"its range_nm [{band[0]:g}, {band[1]:g}]; the index must be finite and at least "
                             f"{MATERIAL_INDEX_MIN:g} at every wavelength of its range (a transparent medium, which "
                             "the tracer takes it for): check the coefficients (for wavelengths in um) and the "
                             "formula, or narrow range_nm to where they hold")
        out[key] = internal
    return out


def _renamed(specs, names: dict[str, str]):
    """Copies of source and element specs with each material named in the scene's own block (a 'material' or
    'medium', 'substrate', or an entry of 'materials', at any depth) replaced by its registered name."""
    def name(v):
        return names.get(materials._key(v), v) if isinstance(v, str) else v

    def walk(x):
        if isinstance(x, dict):
            return {k: (name(v) if k in ("material", "medium", "substrate") else [name(m) for m in v]
                        if k == "materials" and isinstance(v, list) else walk(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(specs) if specs is not None else specs


def load_scene(path: str | Path) -> Scene:
    try:
        data = load_yaml(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SceneError(f"scene file not found: {path}") from None
    except IsADirectoryError:
        raise SceneError(f"{path} is a folder; give the path of a scene file (.yaml)") from None
    except (OSError, UnicodeDecodeError) as e:
        raise SceneError(f"cannot read the scene file {path}: {e}") from None
    except yaml.YAMLError as e:
        raise SceneError(f"{path} is not valid YAML: {e}") from None
    return scene_from_dict(data)
