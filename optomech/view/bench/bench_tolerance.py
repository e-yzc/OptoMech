"""Read-only sensitivity and paired Monte Carlo studies for the bench dock."""

import math

import yaml

from ...scene.yaml_input import load_yaml
from ...tolerancing import ToleranceStudy


def _number(request, key, *, floor=-math.inf):
    value = request.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= floor:
        raise ValueError(f"Enter a valid {key}.")
    return value


def bench_study(text, request):
    data = load_yaml(text)
    if request.get("mode") == "detector":
        target = request.get("target")
        if not target or not any(e.get("name") == target for e in data.get("elements", [])):
            raise ValueError("Choose a detector in the saved design.")
        axis = request.get("axis")
        if axis not in ("x", "y", "z"):
            raise ValueError("Choose a translation axis.")
        data["tolerancing"] = dict(
            errors=[dict(of=target, vary=axis, half_width_mm=_number(request, "halfWidth", floor=0))],
            requirements=[dict(at=target, measure="centroid_displacement_mm", max=_number(request, "limit", floor=0))],
        )
        if request.get("support"):
            if "thermal" in data:
                raise ValueError("The saved thermal model already defines the operating conditions.")
            material = request["support"]
            if material not in ("aluminum_6061_t6", "invar_36", "stainless_304"):
                raise ValueError("Choose a support material.")
            length = _number(request, "length", floor=0)
            cases = [dict(name=k.title(), temperature_k=_number(request, k, floor=-273.15) + 273.15)
                     for k in ("cold", "reference", "hot")]
            if not cases[0]["temperature_k"] < cases[1]["temperature_k"] < cases[2]["temperature_k"]:
                raise ValueError("Choose Cold < Reference < Hot in °C.")
            data["thermal"] = dict(
                reference_k=cases[1]["temperature_k"], cases=cases,
                supports=[dict(of=target, material=material,
                               vector_mm=[length if k == axis else 0 for k in "xyz"])],
            )
        text = yaml.safe_dump(data, sort_keys=False)
    elif request.get("mode") != "saved" or "tolerancing" not in data:
        raise ValueError("No saved tolerancing block. Choose Detector shift.")
    try:
        study = ToleranceStudy(text)
    except AttributeError as exc:
        raise ValueError("This build lacks native bench tolerancing. Open the design in the desktop app.") from exc
    if request.get("method") == "sensitivity":
        result = study.sensitivity()
    elif request.get("method") == "monte_carlo":
        result = study.monte_carlo(request.get("samples"), seed=request.get("seed"))
    else:
        raise ValueError("Choose a study method.")
    cases = [{key: row[key] for key in ("name", "temperature_k", "passed")}
             for row in result.get("thermal_cases", [])]
    return dict(samples=result["samples"], passed=result["passed"], cases=cases, nominal=result["nominal"]["passed"],
                reference=result.get("reference_k"), requirements=result["requirements"], errors=result["errors"])


def run_bench_study(doc, request, version):
    if not doc.solving.acquire(blocking=False):
        raise ValueError("Another calculation is already running on this design.")
    try:
        with doc.lock:
            doc._check_disk(doc.path, version)
            text = doc.original
        result = bench_study(text, request)
        with doc.lock:
            doc._check_disk(doc.path, version)
        return result
    finally:
        doc.solving.release()
