"""Lens workspace calculations on the sequential prescription engine."""

import ast
import json
import math
import operator

import numpy as np

from optomech.scene.yaml_input import load_yaml
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System

waves = [486.1, 587.6, 656.3]
fields = [[0, 0], [2, 0]]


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
    ]


def system(p, plan=None):
    if not p["N"] or p["stop"] not in indices(p):
        raise ValueError("Choose one stop surface.")
    faces = [Face(thickness=math.inf)]
    for i in indices(p):
        rad, t, mat, d, k = [p[a + str(i)] for a in "RTMDK"]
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
                stop=i == p["stop"],
            )
        )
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
    _check_glass(sys)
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
        and not p.get("adaptive")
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
    result = resized({**p, "adaptive": d["settings"], "rays": count({"rays": d["rays"]})})
    checked = trace(result, False)
    if any(z["hits"] != count(result) for z in checked["rows"]):
        raise ValueError("The fitted prescription still loses rays. Check geometry or increase radial margin.")
    result["adaptive"] = None if d["once"] else d["settings"]
    result["rays"] = count(p)
    return trace(result)


def draft(p, freeze=False):
    count(p)
    if not p["N"]:
        return dict(p=p, rows=[], issue="Insert a surface, a singlet or a cemented doublet to start.")
    try:
        return trace(p if freeze else resized(p))
    except (ValueError, ArithmeticError) as e:
        return dict(p=p, rows=[], issue=str(e))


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


def custom_channels(p):
    # Custom spot indices include zero-weight wavelengths. Restore the
    # prescription's actual weights when returning a design to the editor.
    spec = p.get("spec")
    if spec and 0 in spec["ww"]:
        return {**p, "spec": {**spec, "ww": [1] * len(spec["waves"])}}
    return p


def objective(expr, limits):
    if len(expr) > 240:
        raise ValueError("Formula is limited to 240 characters")
    tree = ast.parse(expr, mode="eval").body
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def compute(n, env):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -compute(n.operand, env)
        if isinstance(n, ast.BinOp) and type(n.op) in operations:
            return operations[type(n.op)](compute(n.left, env), compute(n.right, env))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ("min", "max", "abs")
            and not n.keywords
        ):
            args = [compute(a, env) for a in n.args]
            return {"min": min, "max": max, "abs": abs}[n.func.id](*args)
        raise ValueError("Unsupported formula. Use the listed operands and arithmetic functions.")

    def score(p):
        # A custom expression addresses every spot by index, including zero-weight
        # wavelengths. Use unit incident power for the geometric spot measurements.
        rows = trace(custom_channels(p), False)["rows"]
        for r in rows:
            if r["miss"] or r["tir"]:
                raise ValueError("Only aperture clipping is permitted.")
            if r["hits"] < 2 or r["hits"] / count(p) < limits.get("min_ray_fraction", 1):
                raise ValueError("Below min_ray_fraction or fewer than two hits.")
            if not r["trans"] or r["trans"] + 1e-14 < limits.get("min_power_fraction", 0):
                raise ValueError("Below min_power_fraction or no positive power.")
        spots = [a["r"] for a in rows]
        v = compute(
            tree,
            dict(
                **{k: p[k] for k in parameters(p)},
                **dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", spots)),
                **{f"S{j}": v for j, v in enumerate(spots, 1)},
                coverage=min(r["hits"] / count(p) for r in rows),
                worst=max(spots),
                mean=sum(spots) / len(spots),
                track=sum(p["T" + str(i)] for i in indices(p)),
                power=min((r["trans"] for r in rows if r["trans"] is not None), default=0),
            ),
        )
        if not math.isfinite(v):
            raise ValueError("Non-finite merit")
        return v

    return score


def count(p):
    n = p.get("rays", 200)
    if type(n) is not int or not 1 <= n <= 100_000_000:
        raise ValueError("Enter 1 to 100,000,000 rays per field and wavelength.")
    return n


def native_search(p, variables, strategy, score):
    """Minimize a scalar callback using the existing bounded native drivers."""
    from optomech._native import native
    from optomech.optimize.solver import _damped_step

    names = list(variables)
    lo, hi = np.asarray(list(variables.values()), dtype=float).T
    x = (np.array([p[k] for k in names]) - lo) / (hi - lo)

    def params(u):
        values = np.where(u == 1, hi, lo + (hi - lo) * u)
        return {**p, **dict(zip(names, values.tolist()))}

    cache = {}

    def value(u):
        t = tuple(u)
        if t not in cache:
            try:
                cache[t] = score(np.asarray(u), params(np.asarray(u)))
            except (ValueError, ArithmeticError):
                if not cache:
                    raise
                cache[t] = math.inf
        return cache[t]

    start = value(x)
    if not math.isfinite(start):
        raise ValueError("Invalid starting score")
    if strategy == "poll":
        rng = np.random.default_rng(0)

        def rotate():
            return np.linalg.qr(rng.standard_normal((len(x), len(x))))[0].ravel().tolist()

        def probe(u):
            v = value(u)
            return ([0, v] if math.isfinite(v) else [3]), ""

        chosen, status, it = native.design_poll(
            x.tolist(), [0, start], True, 100, 1e-5, probe, rotate, lambda u: [value(u)], lambda points: None, False
        )
        x = np.asarray(chosen)
    else:
        # placement_search expects a nonnegative norm. exp(asinh(z)) is
        # strictly increasing even for signed scores. Keep raw scores for review.
        scale = max(1e-9, abs(start))

        def norm(u):
            z = value(u) / scale
            if not math.isfinite(z):
                return math.inf
            return math.hypot(z, 1) + z if z >= 0 else 1 / (math.hypot(z, 1) - z)

        def slopes(u):
            j = np.empty_like(u)
            for i in range(len(u)):
                a, b = u.copy(), u.copy()
                a[i] = max(0, u[i] - 1e-5)
                b[i] = min(1, u[i] + 1e-5)
                left, right = norm(a), norm(b)
                if not math.isfinite(left):
                    a[i], left = u[i], norm(u)
                if not math.isfinite(right):
                    b[i], right = u[i], norm(u)
                if a[i] == b[i]:
                    raise ValueError("No valid finite difference for " + names[i])
                j[i] = (right - left) / (b[i] - a[i])
            return j

        H = g = free = candidate = None

        def linearize(current):
            nonlocal H, g, free
            j = slopes(x)
            free = ~(((x <= 0) & (j > 0)) | ((x >= 1) & (j < 0)))
            if not free.any() or max(abs(j[free])) < 1e-9:
                return "stationary"
            if strategy == "active-set":
                free[:] = True
            H = np.outer(j[free], j[free])
            g = current * j[free]
            return free

        def step(damping):
            if strategy == "projected":
                return _damped_step(H, g, damping).tolist(), -1.0
            return native.bench_step(H.ravel().tolist(), g.tolist(), (-x).tolist(), (1 - x).tolist(), damping)

        def evaluate(u):
            nonlocal candidate
            candidate = u.copy()
            return norm(u)

        def accept():
            nonlocal x
            x = candidate

        history, status = native.placement_search(
            x,
            np.zeros_like(x),
            np.ones_like(x),
            np.ones_like(x),
            norm(x),
            60,
            linearize,
            step,
            evaluate,
            lambda n: True,
            accept,
            lambda: 0,
        )
        it = len(history) - 1
        if status == "converged":
            j = slopes(x)
            if np.max(abs(np.clip(x - j, 0, 1) - x)) > 1e-4:
                status = "small_step"
    q = params(x)
    checked = score(x, q)
    if not math.isclose(checked, value(x), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Final score did not reproduce")
    return q, dict(
        stop=status,
        iterations=it,
        initial_merit=start,
        merit=checked,
        converged=status in ("converged", "stationary"),
        evaluations=len(cache) + 1,
    )


def pupil_limits(d):
    if not d.get("allowClip"):
        return {}
    ray, power, penalty = d["minHits"], d["minPower"], d["penalty"]
    if not (0 < ray < 100 and 0 < power <= 100 and penalty > 0):
        raise ValueError("Check pupil limits and penalty.")
    return dict(min_ray_fraction=ray / 100, min_power_fraction=power / 100, vignetting_penalty_mm=penalty)


def pupil_report(p, d):
    sys = system(p)
    n = count({"rays": d["optimization"]})
    tracer = PreparedPrescription(sys, rays=n).surface_trace
    rows = []
    for j, field in enumerate(sys.fields_deg):
        for i, w in enumerate(sys.wavelengths_nm):
            if not p.get("adaptive") and not d["custom"] and not (sys.field_weights[j] and tracer.powers[i]):
                continue
            incident = tracer.powers[i] or 1.0
            hits, clip, miss, tir, power, *_, data = tracer.run(
                i, field, 65536, detailed=n <= 250000, incident=incident
            )
            surfaces = []
            zero = None
            if n <= 250000:
                data = np.asarray(data)
                zero = int(np.count_nonzero((data[:, 8] == 0) & (data[:, 5] <= 0)))
                surfaces = [int(tracer.numbers[int(k)]) for k in np.unique(data[data[:, 8] != 0, 7])]
            rows.append(
                dict(
                    field=field,
                    wave=w,
                    hits=hits,
                    clip=clip,
                    miss=miss,
                    tir=tir,
                    zero=zero,
                    surfaces=surfaces,
                    trans=power / incident,
                )
            )
    return dict(rows=rows, n=n)


def solve(p, d):
    try:
        return run_solver(p, d)
    except ValueError as e:
        if not any(
            word in str(e).lower()
            for word in (
                "unvignetted",
                "min_ray_fraction",
                "min_power_fraction",
                "aperture clipping",
                "positive power",
                "clear pupil",
            )
        ):
            raise
        report = pupil_report(p, d)
        rows = report["rows"]
        if not rows:
            raise
        z = min(rows, key=lambda row: (row["hits"], row["trans"]))
        loc = ", ".join("S" + str(k) for k in z["surfaces"])
        where = " at " + loc if loc else ""
        hint = (
            "Check surface diameters and the entrance pupil."
            if z["clip"]
            else "Check surface geometry, media and field angles."
        )
        msg = (
            f"Starting pupil at {report['n']:,} rays per bundle. Field {z['field']} degrees, {z['wave']} nm"
            f"{where}. {z['clip']} clipped, {z['miss']} missed, {z['tir']} total internal reflections. "
            f"{100 * z['trans']:.2f}% transmitted. {hint} {e}"
        )
        return dict(error=msg, pupil=report, reason=str(e))


def requested_pupil_batches(n):
    from optomech._native import native

    for start in range(0, n, 65536):
        x, y = np.empty((2, min(n - start, 65536)))
        native.sunflower(x, y, start, n)
        yield np.column_stack((x, y))


def pupil_stats(tracer, i, field, batches):
    # sample() uses unit incident power per batch. Integrate by ray count,
    # including the short final batch, without retaining large ray histories.
    hits = lost = 0
    power = 0.0
    bad = False
    surface = None
    for xy in batches:
        data = tracer.sample(i, field, xy)
        status = data[:, 8]
        positive = (status == 0) & (data[:, 5] > 0)
        hits += int(positive.sum())
        lost += len(xy) - int(positive.sum())
        power += float(data[:, 5].sum()) * len(xy)
        bad = bad or bool(np.any((status != 1) & ~positive))
        if surface is None and not positive.all():
            first = data[np.argmax(~positive)]
            if first[8] != 0:
                surface = tracer.numbers[int(first[7])]
    return hits, power / (hits + lost), bad, surface


def verification_pupil(p, d, rows):
    from optomech.sequential.surface_pupil import independent_pupil_batches, pupil_boundaries

    n = count(p)
    limits = {} if p.get("adaptive") else pupil_limits(d)
    spec = system(p)
    tracer = PreparedPrescription(spec, rays=n).surface_trace
    all_channels = p.get("adaptive") or d.get("custom")
    rim = pupil_boundaries({})
    report = dict(
        ok=True,
        reason="",
        allow=bool(limits),
        hit=1.0,
        power=1.0,
        independent_hit=1.0,
        independent_power=1.0,
        min_hits=n,
        rim_lost=0,
    )
    for k, row in enumerate(rows):
        j, i = divmod(k, len(spec.wavelengths_nm))
        if not all_channels and not (spec.field_weights[j] and spec.wavelength_weights[i]):
            continue
        field = spec.fields_deg[j]
        label = f"field ({field[0]:g}°, {field[1]:g}°), {spec.wavelengths_nm[i]:g} nm"
        for phase, batches in [
            ("Requested", requested_pupil_batches(n)),
            ("Independent", independent_pupil_batches(n)),
        ]:
            hits, power, bad, surface = pupil_stats(tracer, i, field, batches)
            prefix = "independent_" if phase == "Independent" else ""
            if not prefix:
                # Include the exact incident-power trace displayed in review.
                hits = min(hits, row["hits"])
                if row["trans"] is not None:
                    power = min(power, row["trans"])
                bad = bad or bool(row["miss"] or row["tir"])
            report[prefix + "hit"] = min(report[prefix + "hit"], hits / n)
            report[prefix + "power"] = min(report[prefix + "power"], power)
            report["min_hits"] = min(hits, report["min_hits"])
            reason = ""
            if hits < 2:
                reason = "Fewer than two surviving rays"
            elif bad:
                reason = "Miss, total internal reflection or nonpositive ray power"
            elif hits / n < limits.get("min_ray_fraction", 1):
                reason = "Pupil clipping exceeds the limit"
            elif not (power > 0 and power + 1e-14 >= limits.get("min_power_fraction", 0)):
                reason = "Power below limit"
            if reason and not report["reason"]:
                report["reason"] = f"{reason} ({phase.lower()} pupil), {label}" + (f", S{surface}" if surface else "")
        if not limits:
            hits, _, _, surface = pupil_stats(tracer, i, field, [rim])
            report["rim_lost"] += len(rim) - hits
            if hits < len(rim) and not report["reason"]:
                report["reason"] = f"Pupil boundary failed at {label}" + (f", S{surface}" if surface else "")
    report["ok"] = not report["reason"]
    return report


def review_trace(p, d):
    if count(p) < 2:
        raise ValueError("Verification requires at least two rays per field and wavelength.")
    traced = trace(custom_channels(p) if d.get("custom") else p)
    traced["p"] = p
    return traced


def trace_request(p, d):
    if not d.get("verify"):
        return draft(p, d.get("freeze", False))
    result = review_trace(p, d)
    result["pupil"] = verification_pupil(p, d, result["rows"])
    return result


def run_solver(p, d):
    original = p
    p = {**original, "rays": d["optimization"]}
    verification = d["verification"]
    if count({"rays": verification}) < 2:
        raise ValueError("Verification requires at least two rays per field and wavelength.")
    if count(p) < 2:
        raise ValueError("Optimization requires at least two rays per field and wavelength.")

    adaptive = p.get("adaptive")
    limits = {} if adaptive else pupil_limits(d)
    if adaptive:
        p = resized(p)
    variables = []
    for k, b in d["bounds"].items():
        if (
            k not in parameters(p)
            or not b[0] <= p[k] <= b[1]
            or b[1] <= b[0]
            or (k[0] == "R" and b[0] * b[1] <= 0)
            or (k[0] == "T" and b[0] < 0)
        ):
            raise ValueError(
                "Check limits for " + k + " and include its starting value. Radius bounds cannot include zero."
            )
        variables.append(dict(surface=int(k[1:]), vary={"R": "radius", "T": "thickness", "K": "conic"}[k[0]], bounds=b))
    if not variables:
        raise ValueError("Choose at least one variable")
    strategy = d.get("strategy", "active-set")
    if strategy not in ("active-set", "projected", "poll"):
        raise ValueError("Unknown solver")
    from optomech.sequential.surface_optimize import _check_glass, _Problem, validate

    if d["custom"]:
        formula = objective(d["formula"], limits)

        def score(u, candidate):
            candidate = resized(candidate)
            _check_glass(system(candidate))
            return formula(candidate)

        q, result = native_search(p, d["bounds"], strategy, score)
    else:
        goals = d["goals"]
        if not 1 <= len(goals) <= 12:
            raise ValueError("Choose 1–12 objectives")
        sys = system(p, dict(variables=variables, objectives=goals, max_iterations=40, **limits))
        if adaptive:
            sys.optimize["adaptive_apertures"] = adaptive
        prepared = PreparedPrescription(sys, rays=count(p))
        if strategy == "poll":
            validate(sys)
            problem = _Problem(prepared, 65536, None)
            q, result = native_search(
                p, d["bounds"], strategy, lambda u, candidate: problem.evaluate(u, derivatives=False).merit
            )
        else:
            solved, report = prepared.optimize(strategy=strategy)
            q = p.copy()
            for k, v in zip(d["bounds"], variables):
                q[k] = getattr(solved.surfaces[v["surface"]], v["vary"])
            result = {
                k: report[k]
                for k in (
                    "stop",
                    "iterations",
                    "converged",
                    "initial_merit",
                    "merit",
                    "feasible",
                    "valid",
                    "evaluations",
                )
            }
    q = resized(q)
    result.update(strategy=strategy, rays=count(p), custom=d["custom"])
    # Trace both geometries at identical verification sampling. The solver's
    # merit and convergence still refer to its own optimization sampling.
    baseline = review_trace({**original, "rays": verification}, d)
    verified = trace_request({**q, "rays": verification}, {**d, "verify": True})
    baseline["p"] = original
    verified["p"] = {**q, "rays": count(original)}
    result["verification"] = verification
    result["pupil"] = verified["pupil"]
    if not result["pupil"]["ok"]:
        result["feasible"] = False
    result["lost"] = sum(verification - z["hits"] for z in verified["rows"])
    result["baseline_lost"] = sum(verification - z["hits"] for z in baseline["rows"])
    return dict(design=verified, baseline=baseline, run=result)


def first_order(sys):
    from optomech.sequential.surface_paraxial import paraxial

    result = []
    for wave in sys.wavelengths_nm:
        h, u, *_ = paraxial(sys, wave)
        result.append(dict(efl=-1 / u if u else None, bfl=-h / u if u else None))
    return result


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
