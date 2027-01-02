"""Sampling, clipping policy and pupil verification for the lens editor."""


import numpy as np

from optomech.sequential.design import PreparedPrescription

from .lens_model import count, draft, system, trace


def custom_channels(p):
    # Custom spot indices include zero-weight wavelengths. Restore the
    # prescription's actual weights when returning a design to the editor.
    spec = p.get("spec")
    if spec and 0 in spec["ww"]:
        return {**p, "spec": {**spec, "ww": [1] * len(spec["waves"])}}
    return p


def pupil_limits(d):
    if not d.get("allowClip"):
        return {}
    ray, power, penalty = d["minHits"], d["minPower"], d["penalty"]
    if not (0 < ray < 100 and 0 < power <= 100 and penalty > 0):
        raise ValueError("Check pupil limits and penalty.")
    return dict(min_ray_fraction=ray / 100, min_power_fraction=power / 100, vignetting_penalty_mm=penalty)


def pupil_report(p, d):
    from .lens_conditions import operating_environment
    from .lens_environment import at_temperature

    env = operating_environment(d)
    report = _pupil_report(p, d)
    if not env:
        return report
    for row in report["rows"]:
        row.update(condition="Reference", temperature=env["reference"])
    for case in env["cases"]:
        if not case["optimize"]:
            continue
        try:
            current = _pupil_report(at_temperature(p, env, case), d)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{case['name']}: {exc}") from exc
        for row in current["rows"]:
            row.update(condition=case["name"], temperature=case["temperature"])
            report["rows"].append(row)
    return report


def _pupil_report(p, d):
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


def trace_request(p, d, *, baseline=None):
    if "environment" in d and not d.get("freeze") and not d.get("verify"):
        from .lens_environment import resized_environment, validate_environment

        env = d["environment"]
        validate_environment(env)
        if p["N"] and p.get("adaptive"):
            try:
                return draft(resized_environment(p, env), freeze=True)
            except (ValueError, ArithmeticError) as exc:
                return dict(p=p, rows=[], issue=str(exc))
    if not d.get("verify"):
        return draft(p, d.get("freeze", False))
    from .lens_conditions import operating_environment, verify_conditions

    result = review_trace(p, d)
    result["pupil"] = verification_pupil(p, d, result["rows"])
    if env := operating_environment(d):
        checks = verify_conditions(p, d, env, result, baseline)
        result["referencePupil"] = result["pupil"]
        result["verificationConditions"] = checks
        failed = next((row for row in checks if not row["ok"]), None)
        if failed and result["pupil"]["ok"]:
            reason = f"{failed['name']} ({failed['temperature']:g} °C): {failed['reason']}"
            result["pupil"] = dict(result["pupil"], ok=False, reason=reason)
    return result
