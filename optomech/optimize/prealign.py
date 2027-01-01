"""Steer chief rays onto detector centres before the full solve."""

from __future__ import annotations

import math

import numpy as np

from .. import wave
from ..analysis import report as analysis
from ..scene import (
    SceneError,
)
from .least_squares import _damped_step, _finite, _probes, _search_bounds
from .problem import _Problem
from .report import (
    _DIGITS,
)
from .residuals import (
    _field_errors,
)

# ---------------------------------------------------------------- pre-alignment

_PREALIGN_ITERATIONS = 30
_PREALIGN_DONE_MM = 1e-6  # the chief ray within this of every detector centre needs no further steering


def _chief_gaps(problem: _Problem, run, aim: dict[str, float] | None = None) -> np.ndarray | None:
    """For each target detector, the vector from its centre to the nearest point of the chief ray (of the target's
    source, or of whichever source passes closest), in mm. The ray goes on past its last segment if it escaped.
    aim: for the detectors it names, also the chief ray's direction off the detector axis there (the part of the
    unit vector across the axis) times the length given (a mode's Rayleigh range: an offset of one mode radius and a
    tilt of one mode divergence then weigh alike)."""
    if run is None:
        return None
    scene, res = run
    centres = {e.name: np.array(e.position, dtype=np.float64) for e in scene.elements}
    axes = {e.name: np.array(e.axis, dtype=np.float64) for e in scene.elements}
    out = []
    for at, source in dict.fromkeys((t.at, t.source) for t in problem.targets):
        c = centres[at]
        best = None
        pointing = None
        for name in ([source] if source else list(res.chief_ray_ids)):
            m = res.seg_ray == res.chief_ray_ids[name]
            if not bool(m.any()):
                continue
            a, b, s = res.seg_start[m], res.seg_end[m], res.seg_surface[m]
            d = b - a
            length = np.linalg.norm(d, axis=-1)
            u = d / np.maximum(length, 1e-300)[:, None]
            t = np.maximum(((c - a) * u).sum(-1), 0)
            t = np.where(s == -1, t, np.minimum(t, length))  # an escaped ray goes on
            gaps = a + t[:, None] * u - c
            k = int(np.linalg.norm(gaps, axis=-1).argmin())
            if best is None or float(np.linalg.norm(gaps[k])) < float(np.linalg.norm(best)):
                best = gaps[k]
                a_ = axes[at] / np.linalg.norm(axes[at])
                pointing = u[k] - float(u[k] @ a_) * a_
        if best is None:
            return None
        out.append(best)
        if aim and at in aim:
            assert pointing is not None
            out.append(aim[at] * pointing)
    return np.concatenate(out)


# A coupling into a mode below this at the start of a search: the overlap of a beam off the mode by a few of its
# radii or divergences, where -ln(coupling) is nearly flat in the last bits and the search's first steps depend on
# them (some 34 iterations on one machine, 70 on another, for a cavity mode match from 1e-8). Pre-alignment then steers the
# chief ray onto the mode's axis first (centre and direction, _chief_gaps' aim), from the rays alone.
COLD_COUPLING = 1e-3


def _cold_couplings(problem: _Problem, run) -> dict[str, float]:
    """The detectors of coupling targets into a mode (a fibre's or a cavity's: the detector's mode_field) whose
    coupling at the start is below COLD_COUPLING, each with its mode's Rayleigh range (mm, at the shortest wavelength
    of the target's sources), the weight of the chief ray's pointing there."""
    if run is None:
        return {}
    scene, res = run
    by_name = {e.name: e for e in scene.elements}
    out: dict[str, float] = {}
    for t in problem.targets:
        el = by_name.get(t.at)
        if t.measure != "coupling" or el is None or el.mode_field is None or t.at in out:
            continue
        h = problem.hits(run, t)
        if h is None:
            continue  # dark: pre-aligned on the centre as such
        with _field_errors(t):
            try:
                c = float(analysis.measure(h, "coupling", None, analysis.fields(res))[0])
            except wave.PathBudgetError:
                raise
            except ValueError:
                continue
        if not c < COLD_COUPLING:
            continue
        lam_nm = min(s.wavelength_nm for s in scene.sources if t.source in (None, s.name))
        w0 = float(np.asarray(el.mode_field.diameter_mm(lam_nm)).ravel()[0]) / 2
        out[t.at] = math.pi * w0 * w0 / (lam_nm * 1e-6)
    return out


def _prealign(problem: _Problem) -> tuple[np.ndarray | None, dict]:
    """Steer the variables until the chief ray reaches every target detector's centre, when some target gets no light
    in the scene as given, or a coupling into a mode is cold (_cold_couplings: then onto the mode's axis, centre and
    direction). Damped least squares on the gap vectors (_chief_gaps), in units of each variable's range.
    Returns the shifts to start the solve from (None when nothing needed doing) and what was done."""
    n = len(problem.variables)
    zero = np.zeros(n, dtype=np.float64)
    run = problem.run(zero.tolist())
    dark = list(dict.fromkeys(t.at for t in problem.targets if problem.hits(run, t) is None))
    aim = _cold_couplings(problem, run)
    if not dark and not aim:
        return None, {"ran": False}
    # Keep a full capture check plus the start, slopes and final verification of the solve.
    if not problem.affords(n + 3, chiefs=1):
        if dark:
            raise SceneError("optimize: increase max_rays to allow chief-ray pre-alignment of the dark targets "
                             "and verification of the result")
        return None, {"ran": False}
    scale, lo, hi = _search_bounds(problem)
    x = zero
    r = _chief_gaps(problem, problem.run_many([x.tolist()], chief_only=True)[0], aim)
    if r is None:
        raise SceneError(f"optimize: no light reaches {', '.join(repr(d) for d in dark or list(aim))} and the scene as written "
                         "cannot be traced to pre-align it; trace it and act on its diagnostics")
    first = merit = float(np.linalg.norm(r))
    damping, iterations = 1e-3, 0
    for iterations in range(1, _PREALIGN_ITERATIONS + 1):  # noqa: B007 (read after the loop)
        if merit < _PREALIGN_DONE_MM:
            break
        if not problem.affords(n + 3, chiefs=n + 1):  # the probes and at least one trial
            break
        steps, probes = _probes(x.tolist(), problem.lo, problem.hi)
        runs = problem.run_many(probes, chief_only=True)
        cols = []
        for j, run1 in enumerate(runs):
            r1 = _chief_gaps(problem, run1, aim)
            cols.append(np.zeros_like(r) if r1 is None or r1.shape != r.shape else (r1 - r) / steps[j])
        J, _ = _finite(np.stack(cols, -1) * scale)
        g, H = J.T @ r, J.T @ J
        accepted = False
        while damping < 1e12 and problem.affords(n + 3, chiefs=1):
            step = _damped_step(H, g, damping)
            trial = np.minimum(np.maximum(x + step * scale, lo), hi)
            rt = _chief_gaps(problem, problem.trial(trial.tolist(), chief_only=True), aim)
            mt = float(np.linalg.norm(rt)) if rt is not None and rt.shape == r.shape else math.inf
            if mt < merit:
                accepted = True
                break
            damping *= 5
        if not accepted:
            break
        moved = float(np.abs((trial - x) / scale).max())
        assert rt is not None  # mt < merit, so it was measured
        x, r, merit, damping = trial, rt, mt, max(damping / 5, 1e-9)
        if moved < 1e-9:
            break
    run = problem.run(x.tolist())
    still = list(dict.fromkeys(t.at for t in problem.targets if problem.hits(run, t) is None))
    info = {"ran": True, "dark_targets": dark, **({"cold_couplings": sorted(aim)} if aim else {}),
            "iterations": iterations,
            "chief_gap_mm": [round(first, 6), round(merit, 6)], "captured": not still,
            "shifts": [round(float(v), _DIGITS) + 0.0 for v in x]}
    if still:
        raise SceneError(f"optimize: pre-alignment brought the chief ray to {merit:.3g} mm of the centre of "
                         f"{', '.join(repr(d) for d in still)} (from {first:.3g} mm), but no light reaches it yet. "
                         "Widen the variables' ranges, or trace the scene and act on its diagnostics."
                         + (f" Last rejected placement: {problem.last_collision}" if problem.rejected else ""))
    return x, info
