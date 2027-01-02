"""Convert lens editor fields into sequential systems and trace them."""

import math
from dataclasses import dataclass

import numpy as np

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System

waves = [486.1, 587.6, 656.3]
fields = [[0, 0], [2, 0]]


@dataclass
class _ThermalFace(Face):
    """Apply a uniform dn/dT after resolving dispersion at each wavelength."""

    dn: float = 0.0

    def index(self, wavelength_nm: float) -> float:
        return super().index(wavelength_nm) + self.dn


def indices(p):
    if type(p["N"]) is not int or p["N"] < 0:
        raise ValueError("Invalid surface count")
    return range(1, p["N"] + 1)


def parameters(p):
    return [
        letter + str(i)
        for i in indices(p)
        for letter in "RTK"
        if p[letter + str(i)] is not None and (letter == "T" or p["R" + str(i)] is not None)
    ] + [f"A{order}_{i}" for i in indices(p) if p.get(f"A{i}") for order in range(2, 17, 2)]


def parameter_value(p, key):
    if not key.startswith("A"):
        return p[key]
    term, surface = key.split("_")
    values = p["A" + surface]
    index = int(term[1:]) // 2 - 1
    return values[index] if index < len(values) else 0.0


def with_parameters(p, changes):
    result = p.copy()
    for key, value in changes.items():
        if not key.startswith("A"):
            result[key] = value
            continue
        term, surface = key.split("_")
        values = list(result["A" + surface])
        index = int(term[1:]) // 2 - 1
        values.extend([0.0] * (index + 1 - len(values)))
        values[index] = value
        result["A" + surface] = values
    return result


def system(p, plan=None):
    if not p["N"] or p["stop"] not in indices(p):
        raise ValueError("Choose one stop surface.")
    faces = [Face(thickness=math.inf)]
    for i in indices(p):
        rad, t, mat, d, k = [p[a + str(i)] for a in "RTMDK"]
        terms = p.get(f"A{i}", [0])
        if not isinstance(terms, list) or not terms or any(
            type(x) not in (float, int) or not math.isfinite(x) for x in terms
        ):
            raise ValueError(f"S{i}: enter finite even-asphere coefficients.")
        if rad == 0 or t < 0 or d <= 0:
            raise ValueError(
                f"S{i}: use a nonzero signed radius or plane, positive diameter and nonnegative thickness."
            )
        if mat == "Air":
            mat = None
        faces.append(
            Face(
                radius=math.inf if rad is None else rad,
                thickness=t,
                material=mat,
                semi_diameter=d / 2,
                conic=k,
                a2=terms[0],
                asphere=terms[1:],
                stop=i == p["stop"],
            )
        )
        if mat is not None and p.get("_thermal_dn"):
            faces[-1] = _ThermalFace(**vars(faces[-1]), dn=p["_thermal_dn"])
    spec = p.get("spec", {})
    return System(
        p["name"],
        p["pupil"],
        spec.get("waves", waves),
        faces + [Face()],
        primary=spec.get("primary", 2),
        fields_deg=spec.get("fields", fields),
        optimize=plan,
        wavelength_weights=spec.get("ww", [1] * 3),
        field_weights=spec.get("fw", [1] * 2),
    )


def trace(p, detail=True):
    from optomech.sequential.surface_optimize import _check_glass

    sys = system(p)
    waves, fields = sys.wavelengths_nm, sys.fields_deg
    _check_glass(sys, physical_image=True)
    prepared = PreparedPrescription(sys, rays=count(p))
    total = count(p)
    # The numeric trace always uses the entire pupil. Regenerate only
    # the plotted launch coordinates when retaining all hits would be costly.
    limit = 2000
    small = detail and total <= limit
    report = prepared.trace(detailed=small)
    if detail and not small:
        rng = np.random.default_rng(37)
        sample_ids = np.floor((np.arange(limit) + rng.random(limit)) * (total / limit)).astype(np.int64)
        sample_ids[0], sample_ids[-1] = 0, total - 1
        radius = np.sqrt(sample_ids / (total - 1))
        angle = sample_ids * (math.pi * (3 - math.sqrt(5)))
        points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        lengths = np.linalg.norm(points, axis=1)
        points /= np.maximum(1, lengths)[:, None]
    rows = []
    for f in report.get("fields", [report]):
        for i, z in enumerate(f["by_source"].values()):
            x, y = z["centroid_mm"] or [None, None]
            drawn = z.get("rays", [])
            if detail and not small and x is not None:
                drawn = prepared.surface_trace.sample(i, f["field_deg"], points)
            pts = [
                [round((a - x) * 1000, 4), round((b - y) * 1000, 4)]
                for a, b, *tail in drawn
                if not tail[-1] and x is not None
            ]
            rows.append(
                dict(
                    x=x,
                    y=y,
                    trans=z["power"] / z["incident_power"] if z["incident_power"] else None,
                    r=None if x is None or z["hits"] < 2 else z["rms_radius_mm"] * 1000,
                    pts=pts,
                    hits=z["hits"],
                    clip=z["clipped"],
                    miss=z["missed"],
                    tir=z["tir"],
                )
            )
    if (
        detail
        and not p.get("_thermal_dn")
        and not p.get("adaptive")
        and not any(s.asphere or s.a2 for s in sys.surfaces)
        and sys.primary == 2
        and waves == [486.1, 587.6, 656.3]
        and fields == [[0, 0], [2, 0]]
        and p["stop"] == 1
        and p["N"] % 2 == 0
        and all(p["M" + str(i)] == "Air" if i % 2 == 0 else p["M" + str(i)] != "Air" for i in indices(p))
    ):
        from optomech.sequential.model import Lens, Prescription

        try:
            lenses = tuple(
                Lens(
                    str(i),
                    a.radius,
                    b.radius,
                    a.thickness,
                    a.semi_diameter * 2,
                    a.material,
                    b.thickness,
                    a.conic,
                    b.conic,
                )
                for i, (a, b) in enumerate(zip(sys.surfaces[1:-1:2], sys.surfaces[2:-1:2]))
            )
            other = PreparedPrescription(
                Prescription(p["name"], lenses, tuple(waves), p["pupil"]), rays=count(p)
            ).trace_fields(fields)
            for row, entry in zip(rows, [v for f in other["fields"] for v in f["by_source"].values()]):
                row["a"] = entry["aberrations"]
        except (ValueError, ArithmeticError):
            pass
    return dict(
        p=p,
        rays=total,
        rows=rows,
        n=[[s.index(w) for s in sys.surfaces[1:-1]] for w in waves],
        first=first_order(sys) if detail else None,
        pupil_z=prepared.surface_trace.pupils,
    )


def resized(p):
    if not p.get("adaptive"):
        return p
    from optomech.sequential.surface_apertures import fit_apertures

    spec = system(p)
    fit_apertures(spec, p["adaptive"], count(p))
    return {**p, **{"D" + str(i): 2 * spec.surfaces[i].semi_diameter for i in p["adaptive"]["surfaces"]}}


def fit_once(p, d):
    from .lens_conditions import operating_environment
    from .lens_environment import at_temperature, resized_environment

    env = operating_environment(d)
    request = {**p, "adaptive": d["settings"], "rays": count({"rays": d["rays"]})}
    result = resized_environment(request, env) if env else resized(request)

    def check(current, name):
        try:
            checked = trace(current, False)
            if any(z["hits"] != count(current) for z in checked["rows"]):
                raise ValueError("The fitted prescription still loses rays. Check geometry or increase radial margin.")
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{name}: {exc}") from exc

    check(result, "Reference")
    if env:
        for case in env["cases"]:
            if case["temperature"] != env["reference"] and (case["optimize"] or case["verify"]):
                check(at_temperature(result, env, case), case["name"])
    result["adaptive"] = None if d["once"] else d["settings"]
    result["rays"] = count(p)
    return trace(result)


def draft(p, freeze=False):
    count(p)
    if not p["N"]:
        return dict(p=p, rows=[], issue="Add a surface or paste prescription rows to start.")
    try:
        return trace(p if freeze else resized(p))
    except (ValueError, ArithmeticError) as e:
        return dict(p=p, rows=[], issue=str(e))


def count(p):
    n = p.get("rays", 200)
    if type(n) is not int or not 1 <= n <= 100_000_000:
        raise ValueError("Enter 1 to 100,000,000 rays per field and wavelength.")
    return n


def first_order(sys):
    from optomech.sequential.surface_paraxial import paraxial

    result = []
    for wave in sys.wavelengths_nm:
        h, u, *_ = paraxial(sys, wave)
        result.append(dict(efl=-1 / u if u else None, bfl=-h / u if u else None))
    return result
