"""What the optimizer says about its solution, apart from the search: the slopes and windows at the result
(_sensitivity), the variables the targets do not pin down (_undetermined), the targets it is blind to
(_blind_diagnostics), elements carried through a target detector's plane (_facing, _crossings; _Problem keeps the
variables in front with _facing), and the solved scene written as text with only the varied numbers changed
(_replace_numbers). optimize re-exports every name here."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import yaml

from ..analysis import report as analysis
from ..scene import Scene, SceneError, Target, Variable
from .residuals import _LEAST_COUPLING, _field_errors, _quadratic, _whole_visibility
from .residuals import measure as target_measure

if TYPE_CHECKING:
    from .solver import _Problem


_COORDS = ("x", "y", "z")
_DIGITS = 6  # decimals written to the solved scene: nanometres and microdegrees


def _number(v: float) -> str:
    text = f"{v:.{_DIGITS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _target_detectors(scene: Scene, targets: list[Target]) -> list:
    names = dict.fromkeys(t.at for t in targets)
    return [e for e in scene.elements if e.name in names]


def _depth(e, n: np.ndarray) -> float:
    """How far element e reaches from its position along unit direction n, either way: its faces' vertices (and a
    lens's rim) along n, plus its radius as far as its axis is turned from n, plus _LEAST_GAP_MM."""
    pos = np.array(e.position, dtype=np.float64)
    axis = np.array(e.axis, dtype=np.float64)
    points = [np.array(s.origin, dtype=np.float64) for s in e.surfaces]
    if e.edge is not None and e.edge.edge_span is not None:
        o, z = np.array(e.edge.origin, dtype=np.float64), np.array(e.edge.frame[2], dtype=np.float64)
        points += [o + float(t) * z for t in e.edge.edge_span]
    reach = max((abs(float((p - pos) @ n)) for p in points), default=0.0)
    return reach + e.outer_radius * math.sqrt(max(0.0, 1.0 - float(axis @ n) ** 2)) + _LEAST_GAP_MM


_LEAST_GAP_MM = 0.1  # what an element keeps clear of a detector plane beyond its own depth: they never touch


def _facing(e, d) -> tuple[float, float] | None:
    """For an element e within the diameter of detector d (seen along d's axis): its signed distance from d's plane
    along d's axis (negative in front, where the light comes from) and how far e reaches along that axis. None for
    the detector itself, other detectors and monitors, and elements beside it."""
    if e.name == d.name or e.type in ("detector", "monitor") or not e.surfaces:
        return None
    n = np.array(d.axis, dtype=np.float64)
    rel = np.array(e.position, dtype=np.float64) - np.array(d.position, dtype=np.float64)
    gap = float(rel @ n)
    if float(np.linalg.norm(rel - gap * n)) > d.outer_radius + e.outer_radius:
        return None
    return gap, _depth(e, n)


def _crossings(problem: _Problem, end_scene: Scene) -> list[str]:
    """Elements that stood in front of a target detector in the scene as written and are at or past its plane in the
    solved one (several variables together can take them there)."""
    out = []
    start = {e.name: e for e in problem.scene.elements}
    for d in _target_detectors(end_scene, problem.targets):
        for e in end_scene.elements:
            was, now = _facing(start[e.name], start[d.name]), _facing(e, d)
            if was is None or now is None or was[0] >= -was[1]:
                continue
            gap, clearance = now
            if gap > -clearance + 1e-5:
                where = "behind" if gap > 0 else "in front of"
                out.append(f"'{e.name}' ended {abs(gap):.4g} mm {where} the plane of detector '{d.name}' (it started "
                           f"{-was[0]:.4g} mm in front and reaches {clearance:.3g} mm along its axis), so it overlaps "
                           f"the detector or lies past it, and '{d.name}' measures the light before '{e.name}'. Narrow "
                           f"the variables that move '{e.name}' so it stays at least {clearance:.3g} mm in front.")
    return out


def _label(v: Variable) -> str:
    return f"{v.vary} of {' + '.join(repr(n) for n in v.of)}"


def _unit(v: Variable) -> str:
    return "deg" if v.vary.endswith("_deg") else "mm"


def _finite_or_none(m: float, digits: int = 6) -> float | None:
    """A merit for JSON: rounded, or None where it is no finite number (the targets lost their light)."""
    return round(m, digits) if math.isfinite(m) else None


def _replace_numbers(text: str, values: dict[tuple[str, str], float]) -> str:
    """The scene text with these numbers replaced where they stand, and everything else (comments, layout) as it was."""
    root = yaml.compose(text)
    assert root is not None  # the scene's own text, which was loaded
    top = {k.value: v for k, v in root.value}
    edits, found, seen = [], set(), set()
    # How often each node stands in the document: a node written once and used again (an alias) is one object met
    # more than once, also where its other use is an entry that is not varied.
    uses: dict[int, int] = {}
    stack = [root]
    while stack:
        n = stack.pop()
        uses[id(n)] = uses.get(id(n), 0) + 1
        if uses[id(n)] == 1 and not isinstance(n, yaml.ScalarNode):
            stack += [c for pair in n.value for c in (pair if isinstance(pair, tuple) else (pair,))]
    for section in ("sources", "elements"):
        if section not in top:
            raise SceneError(f"write '{section}' directly at the top level, outside a YAML merge key '<<', "
                             "so the solved values can be written")
        for item in top[section].value:
            fields = {k.value: v for k, v in item.value}
            name = getattr(fields.get("name"), "value", None)
            for (who, key), value in values.items():
                if who != name:
                    continue
                node = fields.get("position" if key in _COORDS else key)
                shared = uses[id(item)] > 1 or (node is not None and uses[id(node)] > 1)
                if key in _COORDS and isinstance(node, yaml.SequenceNode) and len(node.value) == 3:
                    node = node.value[_COORDS.index(key)]
                    shared = shared or uses[id(node)] > 1
                # A number written once for several entries (a YAML alias) would change them all.
                if not isinstance(node, yaml.ScalarNode) or id(node) in seen or shared:
                    raise SceneError(f"'{name}': write its '{key if key not in _COORDS else 'position'}' as plain numbers "
                                     "in the entry itself (not through a YAML merge key '<<' or an alias) so it can be "
                                     "updated")
                seen.add(id(node))
                found.add((who, key))
                if float(yaml.safe_load(node.value)) != value:
                    edits.append((node.start_mark.index, node.end_mark.index, _number(value)))
    missing = sorted({who for who, key in values if (who, key) not in found})
    if missing:
        raise SceneError(f"{', '.join(repr(n) for n in missing)}: write the 'name' and the varied numbers in the entry "
                         "itself (not through a YAML merge key '<<' or an alias) so the solved values can be written")
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def _undetermined(problem: _Problem, J: np.ndarray, x, scale) -> list[str]:
    """Combinations of variables that the targets do not pin down: moving along one over the whole allowed
    range changes no target by as much as its tolerance."""
    out: list[str] = []
    inside = [j for j, v in enumerate(problem.variables) if v.lo < float(x[j]) < v.hi]
    if not inside:
        return out
    # The left vectors are never used, and a spot target gives two rows a ray: only a wide matrix needs the full
    # decomposition, for the rows of vt that span its null space.
    A = J[:, inside]
    _, s, vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
    s = np.concatenate([s, np.zeros(len(inside) - s.size, dtype=s.dtype)])
    for k in range(len(inside)):
        if float(s[k]) >= 1:
            continue
        weights = vt[k] * scale[inside]  # back in mm and degrees
        big = [(inside[i], float(weights[i])) for i in range(len(inside)) if abs(float(vt[k, i])) > 0.2]
        if len(big) == 1:
            out.append(f"{_label(problem.variables[big[0][0]])} has almost no effect on the targets: moving it over its "
                       "whole range changes none by its tolerance. Take it out of the variables or add a target it affects.")
        else:
            ref = max(big, key=lambda b: abs(b[1]))[1]
            parts = ", ".join(f"{_label(problem.variables[j])} by {w / ref:+.3g} {_unit(problem.variables[j])}" for j, w in big)
            out.append(f"The targets do not separate these variables: moving {parts} together changes no target by its "
                       "tolerance, so their split is arbitrary. Fix one of them or add a target that tells them apart.")
    return out


def _target_label(t: Target) -> str:
    return f"{t.measure} at '{t.at}'" + (f" ({t.source})" if t.source else "")


def _sensitivity(problem: _Problem, J: np.ndarray, scale, blocks) -> list[dict]:
    """How each target answers each variable at the solution, from the last Jacobian (a linear model of the
    residuals). `slope` is d(measure)/d(variable) for measures that change linearly. For a spread at zero
    target (a focus) the slope is zero by symmetry, so the window says it instead: how far the variable may move
    on its own, the others held, before a target leaves its tolerance."""
    J = J / scale  # per mm or per degree
    sizes = [b.size for b in blocks]
    out = []
    for j, v in enumerate(problem.variables):
        lo, hi, limits, slopes = -math.inf, math.inf, {}, {}
        row = 0
        for t, r0, n in zip(problem.targets, blocks, sizes):
            g = J[row:row + n, j]
            row += n
            label = _target_label(t)
            if _quadratic(t):
                # measure / tolerance = |r0 + g dx|; it stays within tolerance while that is at most 1
                a, b, c = float(g @ g), float(r0 @ g), float(r0 @ r0) - 1
                if c > 0:
                    t_lo = t_hi = math.nan  # not met even here
                elif a < 1e-30:
                    t_lo, t_hi = -math.inf, math.inf
                else:
                    root = math.sqrt(b * b - a * c)
                    t_lo, t_hi = (-b - root) / a, (-b + root) / a
            else:
                # Convert the residual derivative to the physical slope. For a visibility target
                # of 1 the inverse transform is V = exp(log(1 - tolerance) * r^2).
                factor = t.tolerance
                if _whole_visibility(t):
                    log_limit = math.log(max(1.0 - t.tolerance, _LEAST_COUPLING))
                    r = float(r0[0])
                    factor = 2 * r * log_limit * math.exp(log_limit * r * r)
                slopes[label] = ([float(f"{float(x) * factor:.9g}") for x in g] if n > 1
                                 else float(f"{float(g[0]) * factor:.9g}"))
                # The tolerance window stays in residual units: r0 + g dx must stay within [-1, 1].
                t_lo, t_hi = -math.inf, math.inf
                for rk, gk in zip(r0.tolist(), g.tolist()):
                    if abs(rk) > 1:
                        t_lo = t_hi = math.nan
                        break
                    if abs(gk) > 1e-30:
                        a1, a2 = sorted(((-1 - rk) / gk, (1 - rk) / gk))
                        t_lo, t_hi = max(t_lo, a1), min(t_hi, a2)
            if math.isnan(t_lo):
                lo = hi = math.nan
                limits = {"lo": label, "hi": label}
                continue
            if not math.isnan(lo):
                if t_lo > lo:
                    lo, limits["lo"] = t_lo, label
                if t_hi < hi:
                    hi, limits["hi"] = t_hi, label

        def num(x):
            return None if math.isnan(x) or math.isinf(x) else float(f"{x:.9g}")

        out.append({"of": list(v.of), "vary": v.vary, "unit": _unit(v),
                    "slopes_per_unit": slopes,
                    "holds_targets": None if math.isnan(lo) else [num(lo), num(hi)],
                    "limited_by": None if math.isnan(lo) else [limits.get("lo"), limits.get("hi")]})
    return out


def _blind_diagnostics(problem: _Problem, blind: list[int], end) -> list[str]:
    """What to do about the targets the search cannot see; for a coupling, how far the light is from the core."""
    out = []
    for i in blind:
        t = problem.targets[i]
        h = problem.hits(end, t)
        if h is None:
            continue
        with _field_errors(t):
            value = target_measure(h, t.measure, t.reference).tolist()
        shown = f"{value[0]:.3g}" if len(value) == 1 else "[" + ", ".join(f"{v:.3g}" for v in value) + "]"
        text = (f"Target {_target_label(t)} is {shown} and no variable changes it to first order, so the search cannot "
                "tell which way to go: it stopped there, not at a solution.")
        if t.measure == "coupling":
            radius = float(h["mode_radius_mm"][0])  # at the wavelength of the first hit, as `accept` below
            off = float(np.linalg.norm(analysis.measure(h, "centroid_mm")))
            tilt = float(np.linalg.norm(analysis.measure(h, "tilt_mrad")))
            accept = 1e3 * float(h["wavelength_nm"][0]) * 1e-6 / (math.pi * radius)  # the mode's far-field angle
            text += (f" The light is {1000 * off:.3g} um ({off / radius:.3g} mode radii) from the core and arrives "
                     f"{tilt:.3g} mrad off the fibre axis (the mode takes about {accept:.3g} mrad): too far for the "
                     f"coupling to change. Bring the spot onto the core first: add a centroid_mm target at '{t.at}' "
                     "(and a tilt_mrad one if the beam arrives tilted), or place the parts closer by hand, then solve "
                     "for the coupling.")
        else:
            text += " Start from a layout closer to the target, or vary something that moves this beam."
        out.append(text)
    return out
