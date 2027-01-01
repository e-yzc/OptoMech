"""Safe scalar expressions and forward derivatives in normalized lens variables."""

import ast
import math
from copy import deepcopy

import numpy as np

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.surface_derivatives import spot_columns
from optomech.sequential.surface_problem import _Problem, _spread
from optomech.sequential.surfaces import SurfaceTrace

from .lens_model import count, indices, parameter_value, parameters, system, trace
from .lens_pupil import custom_channels


def _extreme(args, which):
    selected = which(args, key=lambda item: item[0])
    for value, tangent in args:
        if math.isclose(value, selected[0], rel_tol=1e-10, abs_tol=1e-12) and np.any(tangent != selected[1]):
            raise ValueError("Nondifferentiable extremum")
    return selected


def _compute(node, env):
    """Each operand carries its scalar value and its derivative, zero during scoring."""
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value), 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v, dv = _compute(node.operand, env)
        return -v, -dv
    if isinstance(node, ast.BinOp):
        a, da = _compute(node.left, env)
        b, db = _compute(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b, da + db
        if isinstance(node.op, ast.Sub):
            return a - b, da - db
        if isinstance(node.op, ast.Mult):
            return a * b, a * db + b * da
        if isinstance(node.op, ast.Div):
            v = a / b
            return v, (da - v * db) / b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [_compute(a, env) for a in node.args]
        if node.func.id in ("min", "max") and len(args) >= 2:
            return _extreme(args, min if node.func.id == "min" else max)
        if node.func.id == "abs" and len(args) == 1:
            v, dv = args[0]
            return _extreme([(v, dv), (-v, -dv)], max)
    raise ValueError("Unsupported formula. Use the listed operands and arithmetic functions.")


def _parameters(p, variables):
    env = {k: (parameter_value(p, k), 0) for k in parameters(p)}
    for j, row in enumerate(variables):
        key = row["vary"]
        i = row["surface"]
        if key.startswith("a"):
            name = f"{key.upper()}_{i}"
        else:
            name = {"radius": "R", "thickness": "T", "conic": "K"}[key] + str(i)
        dx = np.zeros(len(variables))
        dx[j] = row["bounds"][1] - row["bounds"][0]
        env[name] = env[name][0], dx
    t, dt = zip(*(env[f"T{i}"] for i in indices(p)))
    env["track"] = sum(t), sum(dt)
    return env


def _bundles(p, variables, workspaces):
    # Use the same normalized seeds, workspace limits and pupil convention as
    # weighted operands. Custom measurements include every field and wavelength.
    spec = system(custom_channels(p))
    key = (count(p), p["stop"], p["N"], p.get("_thermal_dn"),
           tuple((v["surface"], v["vary"], *v["bounds"]) for v in variables))
    # A Formula belongs to exactly one solve. Keep the derivative plan and
    # fixed ray prefix per case, rebuilding only the current geometry tables.
    if key not in workspaces:
        spec.optimize = dict(variables=variables)
        prepared = PreparedPrescription(spec, rays=count(p))
        trace = prepared.surface_trace
        derivatives = _Problem(prepared, 65536, None).derivatives
        workspaces[key] = derivatives, None
    else:
        derivatives, _ = workspaces[key]
        trace = SurfaceTrace(spec, count(p))
    if derivatives.cacheable:
        # The detector gap cannot move the launch or any refracting face.
        # Clear prefixes on any other change, including adaptive apertures.
        signature = p.copy()
        del signature[f"T{p['N']}"]
        if signature != workspaces[key][1]:
            derivatives.cache.clear()
            retained = sum(a.nbytes for d, _ in workspaces.values() for a in d.cache.values())
            needed = count(p) * len(trace.fields) * len(trace.powers) * 64
            derivatives.cacheable = retained + needed <= 96 * 1024**2
            workspaces[key] = derivatives, deepcopy(signature)
    if not derivatives.enabled or derivatives.oversized(trace):
        raise ValueError("Numerical spot derivatives required")
    changes = derivatives.directions(trace)
    if not changes:
        raise ValueError("Unsupported surface derivative")
    for field in trace.fields:
        for i, power in enumerate(trace.powers):
            data = derivatives.bundle(trace, i, field, power, changes)
            if data is None:
                raise ValueError("Unavailable ray tangent")
            rays, slopes = data
            rms, signed = _spread(trace, i, rays, "rms_radius_mm")
            # Nonzero target requests a scalar RMS row rather than per-ray residuals.
            column = spot_columns(rays, slopes, "rms_radius_mm", rms, signed, 1)
            if column is None:
                raise ValueError("Singular RMS derivative")
            w = rays[:, 5] / power
            yield (1000 * rms, 1000 * column[0]), (float(w.sum()), slopes[:, :, 2] @ w)


class Formula:
    def __init__(self, expr, limits):
        if len(expr) > 240:
            raise ValueError("Formula is limited to 240 characters")
        self.tree = ast.parse(expr, mode="eval").body
        self.names = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)}
        self.limits = limits
        self._workspaces = {}

    def _evaluate(self, env, spots, powers):
        env.update(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", spots))
        env.update({f"S{j}": v for j, v in enumerate(spots, 1)})
        if "power" in self.names:
            env["power"] = _extreme(powers, min)
        if "worst" in self.names:
            env["worst"] = _extreme(spots, max)
        if "mean" in self.names:
            env["mean"] = tuple(sum(values) / len(spots) for values in zip(*spots))
        return _compute(self.tree, env)

    def __call__(self, p):
        rows = trace(custom_channels(p), False)["rows"]
        for r in rows:
            if r["miss"] or r["tir"]:
                raise ValueError("Only aperture clipping is permitted.")
            if r["hits"] < 2 or r["hits"] / count(p) < self.limits.get("min_ray_fraction", 1):
                raise ValueError("Below min_ray_fraction or fewer than two hits.")
            if not r["trans"] or r["trans"] + 1e-14 < self.limits.get("min_power_fraction", 0):
                raise ValueError("Below min_power_fraction or no positive power.")
        env = _parameters(p, [])
        env["coverage"] = min(r["hits"] / count(p) for r in rows), 0
        v, _ = self._evaluate(env, [(r["r"], 0) for r in rows], [(r["trans"], 0) for r in rows])
        if not math.isfinite(v):
            raise ValueError("Non-finite merit")
        return v

    def gradient(self, p, variables):
        # Discrete clipping and coverage changes need the bounded probe path.
        if self.limits or "coverage" in self.names:
            return None
        try:
            with np.errstate(all="raise", under="ignore"):
                env = _parameters(p, variables)
                if self.names.difference(env, {"abs", "min", "max"}):
                    spots, powers = zip(*_bundles(p, variables, self._workspaces))
                    _, dv = self._evaluate(env, spots, powers)
                else:
                    _, dv = _compute(self.tree, env)
                return np.broadcast_to(dv, (len(variables),)) if np.isfinite(dv).all() else None
        except (ValueError, ArithmeticError):
            return None
