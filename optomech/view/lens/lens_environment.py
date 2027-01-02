"""Uniform-temperature linear expansion of the editor's reference prescription."""

import math

from .lens_model import indices, parameter_value, resized

_COEFFICIENTS = ("glassCTE", "spacerCTE", "detectorCTE", "dnDT")


def _finite(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Enter a finite number for {label}.")
    return value


def _temperature(value, name):
    if _finite(value, name) <= -273.15:
        raise ValueError(f"{name} must be above absolute zero.")


def _scales(env, case):
    delta = (case["temperature"] - env["reference"]) * 1e-6
    scales = [1 + env[key] * delta for key in _COEFFICIENTS[:3]]
    if not all(math.isfinite(s) and s > 0 for s in scales):
        raise ValueError(f"{case['name']}: thermal expansion must leave positive dimensions.")
    return (*scales, _finite(env["dnDT"] * delta, "index shift"))


def validate_environment(env):
    if not isinstance(env, dict) or env.keys() != {"reference", "cases", "aggregation", *_COEFFICIENTS}:
        raise ValueError("Check the temperature and expansion settings in Environment.")
    _temperature(env["reference"], "Reference temperature")
    for key in _COEFFICIENTS:
        _finite(env[key], key)
    if env["aggregation"] not in ("mean", "worst"):
        raise ValueError("Choose weighted mean or worst case.")
    cases = env["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 128:
        raise ValueError("Define 1–128 temperature conditions.")
    names = set()
    for case in cases:
        if not isinstance(case, dict) or case.keys() != {"name", "temperature", "weight", "optimize", "verify"}:
            raise ValueError("Incomplete temperature condition.")
        name = case["name"]
        if not isinstance(name, str) or not name.strip() or name.strip().casefold() in names:
            raise ValueError("Give each temperature condition a distinct name.")
        names.add(name.strip().casefold())
        _temperature(case["temperature"], name)
        if any(type(case[key]) is not bool for key in ("optimize", "verify")):
            raise ValueError(f"{name}: check Optimize and Verify selections.")
        weight = _finite(case["weight"], f"{name} weight")
        if weight < 0 or (case["optimize"] and not weight):
            raise ValueError(f"{name}: weights must be nonnegative and positive for optimized conditions.")
        _scales(env, case)
    if not all(any(case[key] for case in cases) for key in ("optimize", "verify")):
        raise ValueError("Select at least one condition to optimize and one to verify.")


def _glass_face(p, i):
    return p[f"M{i}"] != "Air" or (i > 1 and p[f"M{i - 1}"] != "Air")


def at_temperature(p, env, case):
    """Scale one reference assembly. The entrance beam remains fixed in the lab."""
    glass, spacer, detector, offset = _scales(env, case)
    q = p.copy()
    if case["temperature"] == env["reference"]:
        return q
    if offset:
        q["_thermal_dn"] = offset
    for i in indices(p):
        # Cemented interfaces and exit faces expand with glass. A free stop
        # expands with its spacer. The detector is referenced to the last face.
        scale = glass if _glass_face(p, i) else spacer
        if p[f"R{i}"] is not None:
            q[f"R{i}"] *= scale
        q[f"D{i}"] *= scale
        q[f"T{i}"] *= glass if p[f"M{i}"] != "Air" else detector if i == p["N"] else spacer
        if p.get(f"A{i}"):
            # A_m' (scale * r)^m = scale * A_m r^m.
            q[f"A{i}"] = [a * scale ** (-1 - 2 * j) for j, a in enumerate(p[f"A{i}"])]
    return q


def resized_environment(p, env):
    """Fit the union of required apertures in reference coordinates, once per candidate."""
    if not p.get("adaptive"):
        return p
    result = resized(p)
    for case in env["cases"]:
        if case["temperature"] == env["reference"] or not (case["optimize"] or case["verify"]):
            continue
        glass, spacer, *_ = _scales(env, case)
        try:
            sized = resized(at_temperature(p, env, case))
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{case['name']}: {exc}") from exc
        for i in p["adaptive"]["surfaces"]:
            scale = glass if _glass_face(p, i) else spacer
            key = f"D{i}"
            result[key] = max(result[key], sized[key] / scale)
    return result


def aperture_fitter(p, env, bounds):
    """Cache only diameters within one solve with fixed sampling and conditions."""
    if not p.get("adaptive"):
        return lambda candidate: candidate
    # The image plane is unrestricted and downstream of every clear aperture.
    # Keep every other variable in the key, including aspheres and stop spacing.
    dependencies = [k for k in bounds if k != f"T{p['N']}"]
    diameters = [f"D{i}" for i in p["adaptive"]["surfaces"]]
    cache = {}

    def fit(candidate):
        key = tuple(parameter_value(candidate, k) for k in dependencies)
        if key not in cache:
            sized = resized_environment(candidate, env) if env else resized(candidate)
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            cache[key] = {k: sized[k] for k in diameters}
        return {**candidate, **cache[key]}

    return fit


def tolerance_environment(p, env):
    """Use native paired draws and one shared physical focus adjustment per assembly."""
    validate_environment(env)
    cases = [
        dict(name=c["name"], temperature_k=c["temperature"] + 273.15)
        for c in env["cases"] if c["verify"]
    ]
    ref = env["reference"] + 273.15
    temperatures = [ref, *(c["temperature_k"] for c in cases)]
    if len(cases) == 1 and temperatures[1] == ref:
        return None

    # The native API requires a strictly ordered interval. These bounds describe
    # the requested evaluation domain of the explicit linear assumption only.
    domain = [min(temperatures), math.nextafter(max(temperatures), math.inf)]
    materials, optics, gaps = {}, {}, {}

    def material(name):
        model = dict(source="Lens Design linear assumption", range_k=list(domain), cte_ppm_per_k=env[name])
        if name == "glassCTE":
            model["dn_dt_per_k"] = env["dnDT"] * 1e-6
        materials[name] = model
        return name

    for i in indices(p):
        face = f"S{i}"
        optics[face] = material("glassCTE" if _glass_face(p, i) else "spacerCTE")
        if p[f"M{i}"] == "Air":
            gaps[face] = dict(material=material("detectorCTE" if i == p["N"] else "spacerCTE"))
    return dict(reference_k=ref, cases=cases, optics=optics, gaps=gaps, materials=materials, compensation="shared")
