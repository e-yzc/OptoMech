"""Custom merit functions, bounded search and verified optimization."""

import ast
import math
import operator

import numpy as np

from optomech.sequential.design import PreparedPrescription

from .lens_model import count, indices, parameter_value, parameters, resized, system, trace, with_parameters
from .lens_pupil import custom_channels, pupil_limits, pupil_report, review_trace, trace_request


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
                **{k: parameter_value(p, k) for k in parameters(p)},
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


def native_search(p, variables, strategy, score):
    """Minimize a scalar callback using the existing bounded native drivers."""
    from optomech._native import native
    from optomech.optimize.solver import _damped_step

    names = list(variables)
    lo, hi = np.asarray(list(variables.values()), dtype=float).T
    x = (np.array([parameter_value(p, k) for k in names]) - lo) / (hi - lo)

    def params(u):
        values = np.where(u == 1, hi, lo + (hi - lo) * u)
        return with_parameters(p, dict(zip(names, values.tolist())))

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
            or not b[0] <= parameter_value(p, k) <= b[1]
            or b[1] <= b[0]
            or (k[0] == "R" and b[0] * b[1] <= 0)
            or (k[0] == "T" and b[0] < 0)
        ):
            raise ValueError(
                "Check limits for " + k + " and include its starting value. Radius bounds cannot include zero."
            )
        if k.startswith("A"):
            term, surface = k.split("_")
            variables.append(dict(surface=int(surface), vary=term.lower(), bounds=b))
        else:
            vary = {"R": "radius", "T": "thickness", "K": "conic"}[k[0]]
            variables.append(dict(surface=int(k[1:]), vary=vary, bounds=b))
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
            from optomech.sequential.surface_validation import _parameter

            q = with_parameters(p, {
                k: _parameter(solved.surfaces[v["surface"]], v["vary"])
                for k, v in zip(d["bounds"], variables, strict=True)
            })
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
