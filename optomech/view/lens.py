"""Lens workspace calculations on the sequential prescription engine."""

import json
import math

import numpy as np

from optomech.scene.yaml_input import load_yaml
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face

from .lens_model import count, fields, fit_once, indices, waves
from .lens_model import draft as draft
from .lens_model import parameters as parameters
from .lens_model import system as system
from .lens_model import trace as trace
from .lens_pupil import pupil_report
from .lens_pupil import trace_request as trace_request
from .lens_search import candidate, verify_solution
from .lens_search import solve as solve

ADAPTIVE_HEADER = "# OptoMech adaptive apertures "
PENDING_HEADER = "# OptoMech unassigned surfaces "
OPTIMIZER_HEADER = "# OptoMech optimizer v1 "


def validate_tolerance_settings(settings, p):
    """Only the study inputs travel with the design, never sampled results."""
    keys = {
        "mode", "samples", "seed", "maximum", "minimum", "refocus", "travel",
        "resolution", "budget", "stage", "errors",
    }
    if not isinstance(settings, dict) or settings.keys() != keys:
        raise ValueError("Incomplete tolerance study settings.")
    if (settings["mode"] not in ("Sensitivity", "Monte Carlo")
            or type(settings["refocus"]) is not bool
            or type(settings["stage"]) is not int or settings["stage"] not in (0, 2)):
        raise ValueError("Invalid tolerance study method, refocus or sampling stage.")
    for key, lower in (("samples", 1), ("seed", 0), ("budget", 1)):
        value = settings[key]
        if type(value) is not int or not lower <= value <= 2**53 - 1:
            raise ValueError(f"Check tolerance study {key}.")

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    for key in ("maximum", "travel", "resolution"):
        value = settings[key]
        if not number(value) or value <= 0:
            raise ValueError(f"Tolerance study {key} must be positive.")
    if not number(settings["minimum"]) or not 0 <= settings["minimum"] <= 100:
        raise ValueError("Minimum transmission must be between 0 and 100%.")
    if not isinstance(settings["errors"], dict):
        raise ValueError("Expected tolerance error intervals.")
    # A change of stop or shape may make an existing error temporarily unavailable.
    # Keep it attached to its face so the editor can show the conflict.
    valid = {f"{kind}{i}" for i in indices(p) for kind in "RTKDIXYAB"}
    for key, width in settings["errors"].items():
        if key not in valid or not number(width) or width <= 0:
            raise ValueError("Check tolerance surface references and positive half-widths.")


def validate_optimizer(plan, p):
    """Validate editor state as data. A draft need not be ready to solve."""
    def number(value):
        return type(value) in (float, int) and math.isfinite(value)

    keys = {"bounds", "custom", "formula", "goals", "strategy", "pupilPlan", "counts"}
    if not isinstance(plan, dict) or plan.keys() - {"manualBounds", "tol", "environment", "solveMode"} != keys:
        raise ValueError("Incomplete optimizer settings.")
    if "environment" in plan:
        from .lens_environment import validate_environment

        validate_environment(plan["environment"])
    if "tol" in plan:
        validate_tolerance_settings(plan["tol"], p)
    if plan.get("solveMode", "full") not in ("quick", "progressive", "full"):
        raise ValueError("Unknown optimization mode.")
    if plan["strategy"] not in ("active-set", "projected", "poll"):
        raise ValueError("Unknown solver.")
    if type(plan["custom"]) is not bool or not isinstance(plan["formula"], str):
        raise ValueError("Invalid merit function.")
    counts = plan["counts"]
    if not isinstance(counts, list) or len(counts) != 3 or any(
        count({"rays": n}) < minimum for n, minimum in zip(counts, (1, 2, 2), strict=True)
    ):
        raise ValueError("Invalid preview, optimization or verification sampling.")
    policy = plan["pupilPlan"]
    if (not isinstance(policy, dict) or policy.keys() != {"allowClip", "minHits", "minPower", "penalty"}
            or type(policy["allowClip"]) is not bool
            or not all(number(policy[k]) for k in ("minHits", "minPower", "penalty"))):
        raise ValueError("Invalid pupil limits.")
    if not isinstance(plan["bounds"], dict):
        raise ValueError("Expected variable bounds.")
    manual = plan.get("manualBounds", {})
    if not isinstance(manual, dict) or any(
        key not in plan["bounds"] or not isinstance(pair, list) or len(pair) != 2
        or any(type(flag) is not bool for flag in pair) for key, pair in manual.items()
    ):
        raise ValueError("Invalid manual bound settings.")
    valid = set(parameters(p))
    for key, pair in plan["bounds"].items():
        if (key not in valid or not isinstance(pair, list) or len(pair) != 2
                or not all(map(number, pair)) or pair[0] >= pair[1]):
            raise ValueError(f"Check the variable and limits for {key}.")
    measures = {"rms_radius_mm", "polychromatic_rms_mm", "opd_rms_mm", "centroid_x_mm", "centroid_y_mm",
                "effective_focal_length_mm", "focal_position_mm"}
    if not isinstance(plan["goals"], list) or not 1 <= len(plan["goals"]) <= 12:
        raise ValueError("Expected one to twelve merit operands.")
    spec = p.get("spec") or {}
    for goal in plan["goals"]:
        if (not isinstance(goal, dict) or goal.keys() - {"measure", "target", "weight", "field_index", "wavelength_nm"}
                or not isinstance(goal.get("measure"), str) or goal["measure"] not in measures
                or not number(goal.get("target")) or not number(goal.get("weight"))):
            raise ValueError("Invalid merit operand.")
        # -1 denotes a deleted reference waiting for reassignment in the editor.
        i = goal.get("field_index", -1)
        wave = goal.get("wavelength_nm", -1)
        if (type(i) is not int or not -1 <= i < len(spec.get("fields", fields))
                or not number(wave) or (wave != -1 and wave not in spec.get("waves", waves))):
            raise ValueError("Invalid merit operand field or wavelength.")


def pending_surfaces(p, values):
    if (
        not isinstance(values, list)
        or any(type(i) is not int or i not in indices(p) for i in values)
        or len(set(values)) != len(values)
        or set(values).intersection((p.get("adaptive") or {}).get("surfaces", []))
    ):
        raise ValueError("Pending surfaces must be distinct, existing non-adaptive surface numbers.")
    return values


def export(p, optimizer=None):
    import yaml

    # Keep the surface YAML readable by the command line, which has a distinct
    # optimization schema and cannot interpret editor expressions.
    header = ""
    if optimizer is not None:
        validate_optimizer(optimizer, p)
        header = OPTIMIZER_HEADER + json.dumps(optimizer, allow_nan=False) + "\n"
    if p["N"] == 0:
        data = dict(kind="lens-draft", name=p["name"], entrance_pupil_mm=p["pupil"], spec=p.get("spec") or {})
        return dict(text=header + yaml.safe_dump(data, sort_keys=False))
    if p.get("adaptive"):
        header += ADAPTIVE_HEADER + json.dumps(p["adaptive"]) + "\n"
    if p.get("unassigned"):
        header += PENDING_HEADER + json.dumps(pending_surfaces(p, p["unassigned"])) + "\n"
    return dict(text=header + yaml.safe_dump(system(p).data(), sort_keys=False))


def load(text, preview, *, restore_sampling=False):
    p = _read_prescription(text)
    optimizer = None
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            break
        if line.startswith(OPTIMIZER_HEADER):
            optimizer = json.loads(line[len(OPTIMIZER_HEADER):])
            validate_optimizer(optimizer, p)
            if restore_sampling:
                preview = optimizer["counts"][0]
    result = draft({**p, "rays": preview}, freeze=True)
    if optimizer is not None:
        result["optimizer"] = optimizer
    return result


def _read_prescription(text):
    from optomech.sequential.exchange import system_from_dict

    raw = load_yaml(text)
    if isinstance(raw, dict) and raw.get("kind") == "lens-draft":
        if raw.keys() - {"kind", "name", "entrance_pupil_mm", "spec"}:
            raise ValueError("A blank lens draft cannot contain surfaces.")
        p = dict(N=0, name=raw["name"], pupil=raw["entrance_pupil_mm"], stop=1)
        if raw.get("spec"):
            p["spec"] = raw["spec"]
            # Validate the field and wavelength table before an optical face exists.
            system(dict(p, N=1, R1=None, T1=0, M1="Air", D1=p["pupil"], K1=0))
            for name in ("fields", "waves", "fw", "ww", "primary"):
                if name not in p["spec"]:
                    raise ValueError("Incomplete blank lens settings.")
        if not isinstance(p["name"], str) or not math.isfinite(p["pupil"]) or p["pupil"] <= 0:
            raise ValueError("Invalid blank lens name or entrance pupil.")
        return p
    if not isinstance(raw, dict) or raw.keys() - {
        "name",
        "kind",
        "entrance_pupil_mm",
        "primary",
        "surfaces",
        "fields_deg",
        "field_weights",
        "wavelengths_nm",
        "wavelength_weights",
        "aiming",
    }:
        raise ValueError("Open a surface YAML exported by this editor.")
    sys = system_from_dict(raw)
    if sys.aiming != "paraxial" or sys.entrance_pupil_mm is None:
        raise ValueError("Use paraxial aiming and set the entrance pupil.")
    if sys.surfaces[0] != Face(thickness=math.inf) or sys.surfaces[-1] != Face():
        raise ValueError("The editor requires a collimated object and a planar image.")
    stops = [i for i, f in enumerate(sys.surfaces[1:-1], 1) if f.stop]
    if len(stops) != 1:
        raise ValueError("Choose exactly one explicit aperture stop in the YAML.")
    p = dict(
        spec=dict(
            waves=sys.wavelengths_nm,
            fields=sys.fields_deg,
            primary=sys.primary,
            ww=sys.wavelength_weights,
            fw=sys.field_weights,
        ),
        name=sys.name,
        N=len(sys.surfaces) - 2,
        pupil=sys.entrance_pupil_mm,
        stop=stops[0],
    )
    for i, f in enumerate(sys.surfaces[1:-1], 1):
        if f.semi_diameter is None or f != Face(
            radius=f.radius,
            thickness=f.thickness,
            semi_diameter=f.semi_diameter,
            conic=f.conic,
            a2=f.a2,
            asphere=f.asphere,
            material=f.material,
            stop=f.stop,
        ):
            raise ValueError(f"Unsupported settings on surface {i}.")
        if f.a2 or f.asphere:
            p[f"A{i}"] = [f.a2, *f.asphere]
        for a, v in zip(
            "RTMDK",
            [
                None if math.isinf(f.radius) else f.radius,
                f.thickness,
                f.material or "Air",
                2 * f.semi_diameter,
                f.conic,
            ],
        ):
            p[a + str(i)] = v
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            break
        if line.startswith(ADAPTIVE_HEADER):
            from optomech.sequential.surface_apertures import validate_apertures

            settings = json.loads(line[len(ADAPTIVE_HEADER) :])
            validate_apertures(sys, settings)
            p["adaptive"] = dict(settings)
        if line.startswith(PENDING_HEADER):
            p["unassigned"] = json.loads(line[len(PENDING_HEADER) :])
    if "unassigned" in p:
        pending_surfaces(p, p["unassigned"])
    return p


def refocus(p, d):
    """Solve only the reference image gap, preserving the shared physical apertures."""
    from optomech._native import native
    from optomech.scene.values import NUMBER_MAX
    from optomech.sequential.surface_validation import _check_glass

    from .lens_environment import resized_environment, validate_environment
    from .lens_model import resized

    if not p["N"]:
        raise ValueError("Add a surface before refocusing.")
    if count(p) < 2:
        raise ValueError("Refocus requires at least two preview rays per field and wavelength.")
    if "environment" in d:
        validate_environment(d["environment"])
        p = resized_environment(p, d["environment"])
    else:
        p = resized(p)
    key = f"T{p['N']}"
    gap = p[key]
    # The analytic solver needs a strictly positive starting plane. Its
    # minimum is independent of the probe distance for a fixed pupil.
    spec = system({**p, key: gap or 1.0})
    _check_glass(spec)
    prepared = PreparedPrescription(spec, rays=count(p))
    _, result = prepared.focus([math.ulp(0.0), NUMBER_MAX])
    best = result["gap_mm"]
    if not math.isfinite(best) or result["at_bound"]:
        raise ValueError("No real best focus beyond the final surface. Check the optical power and spacings.")

    # An image plane can clear the axial vertex but still intersect the edge
    # of a concave exit face. Count any intervening free stops in the gap.
    distance = best
    for i in reversed(indices(p)):
        face = spec.surfaces[i]
        if i < p["N"]:
            distance += face.thickness
        if face.material is None and spec.surfaces[i - 1].material is None:
            continue
        clearance = native.profile_clearance(
            distance, face.semi_diameter, 1 / face.radius, face.conic, face.asphere, 0, 0, [], -face.a2
        )
        if not math.isfinite(clearance) or clearance <= 0:
            raise ValueError(f"The best-focus image plane intersects S{i}. Check the final surface and aperture.")
        break
    # Detector translation leaves all upstream ray footprints unchanged.
    design = trace({**p, key: best})
    return dict(design=design, shift=best - gap, rms=1000 * result["rms_mm"])


def focus_scan(p, d):
    sys = system(p)
    rays = count(p)
    gap = p["T" + str(p["N"])]
    width = float(d["width"])
    steps = d["steps"]
    if not math.isfinite(width) or width <= 0 or width > gap or steps not in [5, 9, 13, 17, 21, 25]:
        raise ValueError("Choose a positive half-range no larger than the final gap.")
    xs = np.linspace(-width, width, steps).tolist()
    prepared = PreparedPrescription(sys, rays=rays)
    curves = [[] for _ in sys.fields_deg]
    if d["metric"] == "RMS":
        if rays < 2:
            raise ValueError("RMS through focus requires at least two rays per field and wavelength.")
        for x in xs:
            shifted = system({**p, "T" + str(p["N"]): gap + x})
            a = PreparedPrescription(shifted, rays=rays).trace()
            for row, curve in zip(a.get("fields", [a]), curves, strict=True):
                active = [r for r in row["by_source"].values() if r["incident_power"]]
                if any(r["hits"] != rays for r in active):
                    raise ValueError("RMS sweep needs a clear pupil for all active wavelengths.")
                power = sum(r["power"] for r in active)
                if not power:
                    raise ValueError("No transmitted power.")
                center = [sum(r["power"] * r["centroid_mm"][j] for r in active) / power for j in range(2)]
                var = (
                    sum(
                        r["power"] * (r["rms_radius_mm"] ** 2 + math.dist(r["centroid_mm"], center) ** 2)
                        for r in active
                    )
                    / power
                )
                curve.append(1000 * math.sqrt(var))
        _, best = prepared.focus([gap - width, gap + width])
        return dict(
            xs=xs, curves=curves, shift=best["gap_mm"] - gap, score=1000 * best["rms_mm"], limit=best["at_bound"]
        )
    if d["samples"] not in [128, 256, 512]:
        raise ValueError("Invalid pupil grid")
    for field, curve in zip(sys.fields_deg, curves, strict=True):
        a = prepared.imaging(samples=d["samples"], field_deg=field, defocus_mm=xs)
        for z in a["through_focus"]:
            if d["metric"] == "Strehl":
                val = z["strehl"]
            else:
                freq = z["frequency_lp_mm"]
                if not 0 < d["frequency"] <= freq[-1]:
                    raise ValueError(f"Choose a frequency between zero and {freq[-1]:.2f} lp/mm.")
                val = float(np.interp(d["frequency"], freq, z["mtf" if d["metric"] == "MTF T" else "sagittal_mtf"]))
            curve.append(val)
    scores = np.average(curves, axis=0, weights=sys.field_weights)
    j = int(scores.argmax())
    return dict(xs=xs, curves=curves, shift=xs[j], score=float(scores[j]), limit=j in (0, steps - 1))


def tolerance(p, d):
    import yaml

    from optomech.tolerancing import ToleranceStudy

    if count(p) < 2:
        raise ValueError("Tolerancing requires at least two rays per field and wavelength.")
    raw = system(p).data()
    errors = []
    variables = dict(
        R="radius",
        T="thickness",
        K="conic",
        D="semi_diameter",
        I="index",
        X="decenter_x",
        Y="decenter_y",
        A="tilt_x_deg",
        B="tilt_y_deg",
    )
    for key, width in d["errors"].items():
        vary = variables[key[0]]
        unit = dict(K="conic", I="index", A="deg", B="deg").get(key[0], "mm")
        errors.append({"of": "S" + str(int(key[1:])), "vary": vary, "half_width_" + unit: width})
    if not 0 <= d["minimum"] <= 100:
        raise ValueError("Transmission must be between 0 and 100%.")
    plan = dict(
        rays_per_wavelength=count(p),
        errors=errors,
        requirements=[
            dict(at="image", measure="rms_radius_mm", max=d["maximum"] / 1000),
            dict(at="image", measure="throughput", min=d["minimum"] / 100),
        ],
    )
    if d["refocus"]:
        travel = d["travel"]
        plan.update(
            compensators=[
                dict(of="S" + str(p["N"]), vary="adjust_gap_mm", min=-travel, max=travel, resolution=d["resolution"])
            ],
            max_evaluations=d["budget"],
        )
    raw["tolerancing"] = plan
    if d.get("environment") is not None:
        from .lens_environment import tolerance_environment

        thermal = tolerance_environment(p, d["environment"])
        if thermal:
            raw["thermal"] = thermal
    study = ToleranceStudy(yaml.safe_dump(raw, sort_keys=False))
    if d["mode"] == "Sensitivity":
        return study.sensitivity(compensate=d["refocus"])
    return study.monte_carlo(d["samples"], seed=d["seed"], compensate=d["refocus"])


def image(p, d):
    samples = d["samples"]
    if samples not in [128, 256, 512]:
        raise ValueError("Invalid samples")
    idx = d["channel"]
    sys = system(p)
    fields, waves = sys.fields_deg, sys.wavelengths_nm
    weights = None if idx == -1 else [int(i == idx) for i in range(len(waves))]
    a = PreparedPrescription(sys, rays=count(p)).imaging(samples=samples, weights=weights, field_deg=fields[d["field"]])
    psf = np.array(a["psf_per_mm2"])
    import base64

    def encoded(arr):
        return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode()

    mtf = np.fft.fftshift(np.abs(np.fft.fft2(psf))) / psf.sum()
    y, x = np.indices(psf.shape) - samples // 2
    enc = np.bincount(np.ceil(np.hypot(x, y)).astype(int).ravel(), psf.ravel()).cumsum() / psf.sum()
    # Interpolate the displayed intensity only. Keep native samples for all metrics.
    factor = 4 if samples <= 256 else 2
    spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    padded = np.pad(spectrum, samples * (factor - 1) // 2)
    fine = np.maximum(0, np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(padded))).real)
    opd = [
        {k: r.get(k) for k in ("wavelength_nm", "opd_rms_waves", "opd_pv_waves", "max_waves_per_sample", "strehl")}
        for r in a["by_source"].values()
    ]
    return dict(
        opd=opd,
        psfN=len(fine),
        PSF=encoded(fine / fine.max()),
        MTF=encoded(mtf),
        dx=a["pixel_mm"] * 1000,
        strehl=a["strehl"],
        f=a["frequency_lp_mm"],
        mtf=a["mtf"],
        sag=a["sagittal_mtf"],
        ee=enc.tolist(),
        psf=np.round(255 * np.log1p(999 * psf / psf.max()) / math.log(1000)).astype(int).ravel().tolist(),
    )


def thermal_analysis(p, d):
    from .lens_environment import at_temperature, validate_environment
    from .lens_model import first_order

    env = d["environment"]
    validate_environment(env)
    if count(p) < 2:
        raise ValueError("Use at least two rays per bundle for thermal analysis.")
    results = []
    for case in env["cases"]:
        if not case["verify"]:
            continue
        row = dict(name=case["name"], temperature=case["temperature"])
        try:
            q = at_temperature(p, env, case)
            sys = system(q)
            rays = trace(q, False)["rows"]
            row.update(first=first_order(sys), rows=rays, gap=q[f"T{p['N']}"])
        except (ValueError, ArithmeticError) as exc:
            row["error"] = str(exc)
        results.append(row)
    return {"conditions": results}


def calculate(action: str, request: dict):
    """Dispatch stateless lens requests without accessing workspace files."""
    if action == "glasses":
        from optomech.parts.materials import known_materials

        return sorted(known_materials())
    if action == "export":
        return export(request["p"], request.get("optimizer"))
    if action == "condition":
        from .lens_environment import at_temperature, validate_environment

        env = request["environment"]
        validate_environment(env)
        index = request["index"]
        if type(index) is not int or not 0 <= index < len(env["cases"]):
            raise ValueError("Select an operating condition.")
        return trace(at_temperature(request["p"], env, env["cases"][index]))
    handlers = {
        "trace": trace_request,
        "apertures": fit_once,
        "solve": solve,
        "candidate": candidate,
        "verify_solution": verify_solution,
        "pupil": pupil_report,
        "image": image,
        "focus": focus_scan,
        "refocus": refocus,
        "tolerance": tolerance,
        "thermal": thermal_analysis,
    }
    if action not in handlers:
        raise ValueError("Unknown lens operation.")
    return handlers[action](request["p"], request)
