"""Lens workspace calculations on the sequential prescription engine."""

import json
import math

import numpy as np

from optomech.scene.yaml_input import load_yaml
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face

from .lens_model import count, fit_once, indices
from .lens_model import draft as draft
from .lens_model import parameters as parameters
from .lens_model import system as system
from .lens_model import trace as trace
from .lens_pupil import pupil_report
from .lens_pupil import trace_request as trace_request
from .lens_search import solve as solve

ADAPTIVE_HEADER = "# OptoMech adaptive apertures "
PENDING_HEADER = "# OptoMech unassigned surfaces "


def pending_surfaces(p, values):
    if (
        not isinstance(values, list)
        or any(type(i) is not int or i not in indices(p) for i in values)
        or len(set(values)) != len(values)
        or set(values).intersection((p.get("adaptive") or {}).get("surfaces", []))
    ):
        raise ValueError("Pending surfaces must be distinct, existing non-adaptive surface numbers.")
    return values


def export(p):
    import yaml

    if p["N"] == 0:
        data = dict(kind="lens-draft", name=p["name"], entrance_pupil_mm=p["pupil"], spec=p.get("spec") or {})
        return dict(text=yaml.safe_dump(data, sort_keys=False))
    header = ADAPTIVE_HEADER + json.dumps(p["adaptive"]) + "\n" if p.get("adaptive") else ""
    if p.get("unassigned"):
        header += PENDING_HEADER + json.dumps(pending_surfaces(p, p["unassigned"])) + "\n"
    return dict(text=header + yaml.safe_dump(system(p).data(), sort_keys=False))


def load(text, preview):
    from optomech.sequential.exchange import system_from_dict

    raw = load_yaml(text)
    if isinstance(raw, dict) and raw.get("kind") == "lens-draft":
        if raw.keys() - {"kind", "name", "entrance_pupil_mm", "spec"}:
            raise ValueError("A blank lens draft cannot contain surfaces.")
        p = dict(N=0, name=raw["name"], pupil=raw["entrance_pupil_mm"], stop=1, rays=preview)
        if raw.get("spec"):
            p["spec"] = raw["spec"]
            # Validate the field and wavelength table before an optical face exists.
            system(dict(p, N=1, R1=None, T1=0, M1="Air", D1=p["pupil"], K1=0))
            for name in ("fields", "waves", "fw", "ww", "primary"):
                if name not in p["spec"]:
                    raise ValueError("Incomplete blank lens settings.")
        if not isinstance(p["name"], str) or not math.isfinite(p["pupil"]) or p["pupil"] <= 0:
            raise ValueError("Invalid blank lens name or entrance pupil.")
        return draft(p)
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
            material=f.material,
            stop=f.stop,
        ):
            raise ValueError(f"Unsupported settings on surface {i}.")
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
    return draft({**p, "rays": preview}, freeze=True)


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


def calculate(action: str, request: dict):
    """Dispatch stateless lens requests without accessing workspace files."""
    if action == "glasses":
        from optomech.parts.materials import known_materials

        return sorted(known_materials())
    if action == "export":
        return export(request["p"])
    handlers = {
        "trace": trace_request,
        "apertures": fit_once,
        "solve": solve,
        "pupil": pupil_report,
        "image": image,
        "focus": focus_scan,
        "tolerance": tolerance,
    }
    if action not in handlers:
        raise ValueError("Unknown lens operation.")
    return handlers[action](request["p"], request)
