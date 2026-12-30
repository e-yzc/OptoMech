"""The scene's `optimize` block: its variables (what may move, and how far) and targets (what a detector should
measure: MEASURES, WAVE_MEASURES, BEAM_MEASURES, POLARIZATION_MEASURES), checked against the sources and elements."""

from __future__ import annotations

from .model import Element, Optimize, Source, Target, Variable, traces_polarization
from .values import SceneError, _check_keys, _is_number, _positive

_COORDS = ("x", "y", "z")
_ANGLES = ("yaw_deg", "pitch_deg")
# Measure: how many numbers it is, and the default tolerance.
MEASURES = {"centroid_mm": (2, 1e-3), "tilt_mrad": (2, 1e-2), "rms_radius_mm": (1, 1e-3),
            "divergence_rms_mrad": (1, 1e-2), "wavefront_rms_waves": (1, 1e-2), "power": (1, 1e-2),
            "coupling": (1, 1e-2), "port_power": (1, 1e-3), "visibility": (1, 1e-2),
            "stokes_s1": (1, 1e-3), "stokes_s2": (1, 1e-3), "stokes_s3": (1, 1e-3), "dop": (1, 1e-3),
            "pol_angle_deg": (1, 0.1), "beam_diameter_mm": (1, 1e-3), "beam_diameter_min_mm": (1, 1e-3),
            "waist_diameter_mm": (1, 1e-3)}
# The size of one Gaussian beam from its traced field (wave.beam, ISO 11146 along its principal axes): the larger and
# the smaller 4-sigma diameter at the detector or monitor, and the larger diameter of its waist.
BEAM_MEASURES = ("beam_diameter_mm", "beam_diameter_min_mm", "waist_diameter_mm")
# Measures taken from the traced field rather than the rays: they need a gaussian (or diffraction) source.
WAVE_MEASURES = ("coupling", "port_power", "visibility", *BEAM_MEASURES)


def needs_field(scene, measures) -> bool:
    """Whether measuring these on the scene needs its traced field (five traces of every ray of a wave source): any of
    WAVE_MEASURES, except a coupling where the scene's coupling is paraxial (Scene.paraxial_coupling, the default),
    which needs only each Gaussian source's chief ray and its neighbours (wave.paraxial)."""
    paraxial = scene.paraxial_coupling
    return any(m in WAVE_MEASURES and not (m == "coupling" and paraxial) for m in measures)
# Measures of the light's polarization (analysis.polarization_block): they need a polarized scene.
POLARIZATION_MEASURES = ("stokes_s1", "stokes_s2", "stokes_s3", "dop", "pol_angle_deg")
# Angles of a polarization element the optimizer may turn, and the element type that has each.
POLARIZATION_VARIES = {"transmission_axis_deg": "polarizer", "fast_axis_deg": "waveplate",
                       "rotation_deg": "faraday_rotator"}

def _build_variable(spec, placed: dict[str, dict], i: int) -> Variable:
    from .articulation import ADJUSTMENT_FIELDS

    who = f"optimize variable {i + 1}"
    if not isinstance(spec, dict):
        raise SceneError(f"{who}: must be a mapping such as {{of: L1, vary: x, range: 2}}, got {spec!r}")
    _check_keys(spec, {"of", "vary", "range", "min", "max"}, {"of", "vary"}, who)
    names = tuple(spec["of"]) if isinstance(spec["of"], list) else (spec["of"],)
    unknown = [n for n in names if not isinstance(n, str) or n not in placed]
    if unknown or not names:
        raise SceneError(f"{who}: 'of' names {unknown or names!r}, which is not a source or element. Known: {sorted(placed)}")
    who, vary = f"{who} ({', '.join(names)})", spec["vary"]
    if any("bundle" in placed[n] for n in names):
        raise SceneError(f"{who}: bundle origins and directions are in world coordinates; prepare a new bundle to move them")
    if not isinstance(vary, str) or vary not in (*_COORDS, "along_axis", *_ANGLES, *POLARIZATION_VARIES, *ADJUSTMENT_FIELDS):
        raise SceneError(f"{who}: 'vary' must be one of x, y, z, along_axis, yaw_deg, pitch_deg (or, of a polarizer, "
                         f"waveplate or Faraday rotator, {', '.join(POLARIZATION_VARIES)}), got {vary!r}")
    if len(names) > 1 and vary not in _COORDS:
        raise SceneError(f"{who}: several names can only move together in x, y or z, not '{vary}'")
    if vary in ADJUSTMENT_FIELDS and vary not in placed[names[0]]:
        raise SceneError(f"{who}: write the installed setting '{vary}' on the element before optimizing it")
    if vary in POLARIZATION_VARIES and vary not in placed[names[0]]:
        raise SceneError(f"{who}: '{names[0]}' has no '{vary}' written in the scene to vary (an angle of a "
                         f"{POLARIZATION_VARIES[vary].replace('_', ' ')}"
                         + ("; a Faraday rotator part's rotation is its record's: vary a bare 'faraday_rotator'"
                            if vary == "rotation_deg" else "") + ")")
    if vary in _ANGLES:
        raw = placed[names[0]]
        if "axis" in raw:
            raise SceneError(f"{who}: to vary the direction of '{names[0]}', give it as 'yaw_deg' (and 'pitch_deg') instead of 'axis'")
        if vary not in raw:
            raise SceneError(f"{who}: '{names[0]}' has no '{vary}' to vary; add '{vary}: 0'")
    has_range, has_limits = "range" in spec, "min" in spec or "max" in spec
    if has_range == has_limits:
        raise SceneError(f"{who}: give either 'range' (how far it may move either way from where it is) or 'min' and 'max'")
    if has_range:
        if not _is_number(spec["range"]) or spec["range"] <= 0:
            raise SceneError(f"{who}: 'range' must be a positive number (mm, or degrees for an angle), got {spec['range']!r}")
        return Variable(names, vary, -float(spec["range"]), float(spec["range"]))
    if len(names) > 1 or vary == "along_axis":
        raise SceneError(f"{who}: 'min' and 'max' are for one coordinate or angle of one name; give 'range' here")
    if not (_is_number(spec.get("min")) and _is_number(spec.get("max")) and spec["min"] < spec["max"]):
        raise SceneError(f"{who}: 'min' and 'max' must both be numbers with min < max")
    raw = placed[names[0]]
    start = raw["position"][_COORDS.index(vary)] if vary in _COORDS else raw[vary]
    if not spec["min"] - 1e-6 <= start <= spec["max"] + 1e-6:  # a solved scene may sit on a limit, rounded
        raise SceneError(f"{who}: its value in the scene, {start:g}, is outside min {spec['min']:g} and max {spec['max']:g}")
    return Variable(names, vary, float(spec["min"] - start), float(spec["max"] - start))


def _build_target(spec, sources: list[Source], elements: list[Element], i: int) -> Target:
    who = f"optimize target {i + 1}"
    if not isinstance(spec, dict):
        raise SceneError(f"{who}: must be a mapping such as {{at: camera, measure: rms_radius_mm}}, got {spec!r}")
    _check_keys(spec, {"at", "measure", "target", "tolerance", "source", "reference"}, {"at", "measure"}, who)
    detectors = [e.name for e in elements if e.type in ("detector", "monitor")]
    if spec["at"] not in detectors:
        raise SceneError(f"{who}: 'at' must name a detector or monitor, got {spec['at']!r}. Detectors and monitors: {detectors}")
    name = spec["measure"]
    who = f"{who} ({name} at '{spec['at']}')"
    if not isinstance(name, str) or name not in MEASURES:
        raise SceneError(f"{who}: 'measure' must be one of {sorted(MEASURES)}")
    size, tolerance = MEASURES[name]
    if name == "power" and "target" not in spec:
        raise SceneError(f"{who}: needs a 'target', the power wanted on the detector")
    if name == "coupling":
        el = next(e for e in elements if e.name == spec["at"])
        if el.mode_field is None:
            raise SceneError(f"{who}: 'coupling' is into a single-mode fibre; give '{el.name}' a 'fiber' (a catalog "
                             "fibre) or a 'mode_field_diameter' (mm)")
        if not any(s.wave for s in sources):
            raise SceneError(f"{who}: 'coupling' needs the field of the light, so a 'gaussian' source "
                             "(or a collimated one with 'diffraction: true')")
    if name in ("port_power", "visibility") and not any(s.wave for s in sources):
        raise SceneError(f"{who}: '{name}' is measured from the field of the light, so a 'gaussian' source "
                         "(or a collimated one with 'diffraction: true')")
    if name == "port_power" and "target" not in spec:
        raise SceneError(f"{who}: needs a 'target', the power wanted at the port (0 for a dark port)")
    if name in BEAM_MEASURES and "target" not in spec:
        raise SceneError(f"{who}: needs a 'target', the " + ("waist's" if name == "waist_diameter_mm" else "beam's")
                         + " 4-sigma (1/e^2) diameter wanted, in mm")
    if name in POLARIZATION_MEASURES:
        if not traces_polarization(sources, [sf for e in elements for sf in e.surfaces]):
            raise SceneError(f"{who}: '{name}' measures the light's polarization, which this scene does not trace; "
                             "give a source a 'polarization' (or add a polarizer, waveplate, Faraday rotator, "
                             "polarizing beamsplitter or a coating that treats s and p apart)")
        if "target" not in spec:
            raise SceneError(f"{who}: needs a 'target', the value wanted ("
                             + ("degrees from the detector's local x" if name == "pol_angle_deg"
                                else "a fraction between 0 and 1" if name == "dop"
                                else "a Stokes parameter over S0, between -1 and 1") + ")")
    value = spec.get("target", [0.0] * size if size > 1 else 1.0 if name in ("coupling", "visibility") else 0.0)
    value = tuple(value) if isinstance(value, list) else (value,)
    if len(value) != size or not all(_is_number(v) for v in value):
        raise SceneError(f"{who}: 'target' must be {'[x, y]' if size == 2 else 'one number'}, got {spec.get('target')!r}")
    if name in ("rms_radius_mm", "divergence_rms_mrad", "wavefront_rms_waves", "power", "port_power",
                *BEAM_MEASURES) and value[0] < 0:
        raise SceneError(f"{who}: 'target' cannot be negative")
    if name in ("coupling", "visibility", "dop") and not 0 <= value[0] <= 1:
        raise SceneError(f"{who}: 'target' is a fraction between 0 and 1")
    if name.startswith("stokes_") and not -1 <= value[0] <= 1:
        raise SceneError(f"{who}: 'target' is a Stokes parameter over S0, between -1 and 1")
    if "tolerance" in spec:
        tolerance = _positive(spec, "tolerance", who)
    source = spec.get("source")
    if source is not None and source not in [s.name for s in sources]:
        raise SceneError(f"{who}: 'source' must name a source, got {source!r}. Sources: {[s.name for s in sources]}")
    if name in BEAM_MEASURES and not any(s.type == "gaussian" and source in (None, s.name) for s in sources):
        selected = f"Source '{source}' cannot supply it." if source else "This scene has none."
        raise SceneError(f"{who}: beam sizes require a 'gaussian' source. {selected}")
    reference = spec.get("reference")
    if (name == "wavefront_rms_waves") != (reference is not None) or reference not in (None, "focus", "plane"):
        raise SceneError(f"{who}: a wavefront target needs 'reference: focus' (a wave converging on the detector) or "
                         "'reference: plane' (a collimated beam); no other measure takes one")
    return Target(spec["at"], name, tuple(float(v) for v in value), tolerance, source, reference)


def _build_optimize(spec, data: dict, sources: list[Source], elements: list[Element], z0: float = 0.) -> Optimize:
    from .articulation import ADJUSTMENT_FIELDS, adjustment_limits
    if not isinstance(spec, dict):
        raise SceneError("optimize: must be a mapping with 'variables' and 'targets'")
    scalar = "objective" in spec
    keys = {"objective", "constraints"} if scalar else {"targets"}
    _check_keys(spec, {"variables", "avoid_collisions"} | keys,
                {"variables", "objective" if scalar else "targets"}, "optimize")
    avoid = spec.get("avoid_collisions", False)
    if not isinstance(avoid, bool):
        raise SceneError(f"optimize: 'avoid_collisions' must be true or false, got {avoid!r}")
    for key in (("variables",) if scalar else ("variables", "targets")):
        if not (isinstance(spec[key], list) and spec[key]):
            raise SceneError(f"optimize: '{key}' must be a list with at least one entry")
    placed = {s["name"]: s for s in [*data["sources"], *data["elements"]]}
    variables = [_build_variable(v, placed, i) for i, v in enumerate(spec["variables"])]
    seen: set[tuple[str, str]] = set()
    for v in variables:
        if v.vary in ADJUSTMENT_FIELDS:
            el = next((e for e in elements if e.name == v.of[0]), None)
            limits = adjustment_limits(el, z0).get(v.vary) if el and el.mount else None
            if not limits:
                raise SceneError(f"optimize: {v.of[0]} has no mount adjustment '{v.vary}'")
            start = placed[v.of[0]][v.vary]
            if start + v.lo < limits[0] - 1e-8 or start + v.hi > limits[1] + 1e-8:
                raise SceneError(f"optimize: {v.of[0]} {v.vary} exceeds mount travel {limits[0]:g} to {limits[1]:g}")
        for name in v.of:
            if (name, v.vary) in seen:
                raise SceneError(f"optimize: '{v.vary}' of '{name}' is varied by more than one variable")
            seen.add((name, v.vary))
    if scalar:
        from ..optimize.design import validate_measure

        limits = spec.get("constraints", [])
        if not isinstance(limits, list):
            raise SceneError("optimize: 'constraints' must be a list of one-sided limits")
        detectors = [e.name for e in elements if e.type in ("monitor", "detector")]
        names = [s.name for s in sources]
        objective = validate_measure(spec["objective"], elements=detectors, sources=names)
        constraints = tuple(validate_measure(c, constraint=True, elements=detectors, sources=names) for c in limits)
        return Optimize(variables, [], avoid, objective, constraints)
    targets = [_build_target(t, sources, elements, i) for i, t in enumerate(spec["targets"])]
    return Optimize(variables, targets, avoid_collisions=avoid)
