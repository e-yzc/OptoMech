"""Compute residuals and Jacobians for bounded least squares."""

from __future__ import annotations

import numpy as np

from .. import wave
from ..analysis import report as analysis
from ..analysis.measures import uses_masked_beam
from ..scene import (
    BEAM_MEASURES,
    WAVE_MEASURES,
    Scene,
    SceneError,
    Target,
)
from . import path_derivatives
from .problem import _Problem
from .residuals import (
    _by_ray,
    _matched,
    _met,
    _residual,
)

_STEP = 1e-5  # finite-difference step, mm or degrees


def _residuals(problem: _Problem, run) -> list[np.ndarray] | None:
    out = []
    for i, t in enumerate(problem.targets):
        h = problem.hits(run, t)
        if h is None:
            return None
        out.append(_residual(t, h, problem.coupling_sources.get(i), analysis.fields(run[1])))
    return out


def _jacobian(problem: _Problem, x: list[float], run0, blocks0) -> np.ndarray:
    """d(residuals) / d(shift), one column per variable, by path replay or a one-sided difference.
    Where a step leaves no light to compare its entries are zero: no slope is learnt from it."""
    from ..scene.build import TRACE_BYTES_MAX, trace_bytes

    problem.unstable_slopes = False
    problem.missing_probe = False
    if problem.path_derivatives:
        columns = path_derivatives.jacobian(problem, run0)
        if columns is not None:
            return columns
    steps, probes = _probes(x, problem.lo, problem.hi)
    # Keep room for the base trace. Reduce each batch to columns before launching the next one.
    # Even a scene explicitly allowed over the estimate still needs one probe at a time.
    batch = max(1, int(TRACE_BYTES_MAX / max(1, trace_bytes(problem.scene))) - 1)
    result = np.empty((sum(block.size for block in blocks0), len(probes)), dtype=np.float64)
    for start in range(0, len(probes), batch):
        before = problem.monitor_conflicts
        runs = problem.run_many(probes[start:start + batch])
        if problem.monitor_conflicts > before:
            # Shorten a conflicting step, keeping enough rays for the remaining columns and verification.
            reserve = len(probes) - start - len(runs) + 1
            for i, run in enumerate(runs):
                if run is None and problem.affords(1, reserve):
                    j = start + i
                    steps[j] *= 0.5
                    probes[j][j] = x[j] + steps[j]
                    runs[i] = problem.run(probes[j])
            problem.missing_probe |= any(run is None for run in runs)
        _fill_columns(problem, run0, blocks0, steps[start:start + batch], runs, result[:, start:start + batch])
        del runs
    return result


def _fill_columns(problem: _Problem, run0, blocks0, steps, runs, result: np.ndarray) -> None:
    for j, (step, run1) in enumerate(zip(steps, runs)):
        column = []
        for i, (t, r0) in enumerate(zip(problem.targets, blocks0)):
            h0, h1 = problem.hits(run0, t), problem.hits(run1, t)
            if h1 is None:  # this step loses the beam: no slope to learn from it
                column.append(np.zeros_like(r0))
            elif t.measure in ("power", *WAVE_MEASURES, *analysis.POLARIZATION_MEASURES):
                # of all the light, not ray by ray
                column.append((_residual(t, h1, problem.coupling_sources.get(i)) - r0) / step)
                if t.measure in BEAM_MEASURES and uses_masked_beam(h0) != uses_masked_beam(h1):
                    problem.beam_switches.add(t.at)
                    problem.unstable_slopes = True
            else:
                both, m0, m1 = _matched(h0, h1)
                if not analysis.lit(m0) or not analysis.lit(m1):  # no ray of the base trace arrives in this one
                    column.append(np.zeros_like(r0))
                    continue
                d = (_residual(t, m1) - _residual(t, m0)) / step
                if _by_ray(t):
                    full = np.zeros((both.size, d.size // max(int(both.sum()), 1)), dtype=np.float64)
                    full[both] = d.reshape(int(both.sum()), -1)
                    d = full.flatten()
                column.append(d)
        result[:, j] = np.concatenate(column)


def _finite(J: np.ndarray) -> tuple[np.ndarray, int]:
    """J with its non-finite entries set to zero, and how many there were."""
    bad = ~np.isfinite(J)
    return np.where(bad, np.zeros_like(J), J), int(bad.sum())


def _search_bounds(problem: _Problem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = np.array([(v.hi - v.lo) / 2 for v in problem.variables], dtype=np.float64)
    return scale, np.array(problem.lo, dtype=np.float64), np.array(problem.hi, dtype=np.float64)


def _probes(x: list[float], lo: list[float], hi: list[float]) -> tuple[list[float], list[list[float]]]:
    """Use a full forward or backward step where possible, otherwise the roomier endpoint."""
    probes = []
    steps = []
    for j, (xi, low, high) in enumerate(zip(x, lo, hi, strict=True)):
        room, back = high - xi, xi - low
        step = min(room, _STEP) if room >= _STEP or room >= back else -min(back, _STEP)
        probe = x.copy()
        probe[j] = min(high, max(low, xi + step))
        if probe[j] == xi:
            raise SceneError("No representable derivative probe inside the bench bounds")
        steps.append(probe[j] - xi)
        probes.append(probe)
    return steps, probes


def _damped_step(hessian: np.ndarray, gradient: np.ndarray, damping: float) -> np.ndarray:
    matrix = hessian + damping * np.diag(np.maximum(np.diagonal(hessian), 1e-12))
    return np.linalg.lstsq(matrix, -gradient[:, None], rcond=None)[0][:, 0]


def _coupling_sources(scene: Scene, t: Target, h) -> list[int]:
    """The wave sources a coupling target gives residuals for (wave.coupling_residuals), by source index: every source
    whose light the target's coupling could count, whether or not it reaches the face in the scene as written, so a
    source that comes onto the fibre during the search has its block from the start and the residual vector keeps its
    length. Under the paraxial model (the hits carry chief beams) the Gaussian sources, else every source whose field
    is traced; of the target's source only, where it names one. A source not arriving has a block of zeros: its
    light is not in the coupling, as the report has it."""
    if "chief_Q" in h:
        eligible = [i for i, s in enumerate(scene.sources) if s.type == "gaussian"]
    else:
        eligible = [i for i, s in enumerate(scene.sources) if s.wave]
    if t.source is not None:
        eligible = [i for i in eligible if scene.sources[i].name == t.source]
    # and any the hits name (they come from these sources; kept should a model add one)
    return sorted(set(eligible) | set(wave.group_indices(h)))


_FLAT = 1e-9  # a slope below this, in tolerances per variable range, is none
# The search stops where the best (undamped Gauss-Newton) step of its linear model would lower the merit by less than
# GAIN_STOP of it, unless that step would meet a target that is not met yet (_meets_more). The merit is in
# tolerances, so 1e-4 of it changes no target by more than 1e-4 of its tolerance: what is left is digits of a
# minimum whose residuals do not vanish (a trade between targets, two colours into one fibre), which Gauss-Newton
# approaches only linearly (two colours into one fibre: 6e-4, then 1.6e-5 and 1.6e-7 of the merit an iteration, predicted 2e-3,
# 6e-5, 7e-7). The search stops some 1e-4 above such a minimum (a linear rate of 0.8 leaves about 3 times the last
# predicted gain). At a minimum where the residuals vanish the model predicts the whole merit as its gain (half of
# its square), so the stop never comes early there. The prediction is that of the undamped step: a step cut short
# by the damping does not stop the search. Below _GAIN_FLOOR of the merit (the stop before GAIN_STOP was raised) it
# stops whatever that step would meet; gain_stop 1e-7 is the search as it was, 0 one that stops only on a step that
# gains nothing. 1e-3 stopped a set of solved designs in the same places as 1e-4 (2026-12-08).
GAIN_STOP = 1e-4
_GAIN_FLOOR = 1e-7


def _predicted_gain(gradient: np.ndarray, hessian: np.ndarray) -> tuple[float, np.ndarray]:
    """How much the undamped Gauss-Newton step lowers half the merit squared in the linear model, sum(r^2) / 2:
    g.H^+.g / 2 for gradient g = J^T r and H = J^T J, and that step. Divided by the merit squared it is the merit's
    own predicted relative gain, to first order."""
    if gradient.size == 0:
        return 0.0, np.zeros(0, dtype=np.float64)
    step = np.linalg.lstsq(hessian, -gradient[:, None], rcond=None)[0][:, 0]
    return max(0.0, -float(gradient @ step + 0.5 * step @ hessian @ step)), step


def _meets_more(problem: _Problem, blocks, predicted: np.ndarray) -> bool:
    """Whether the linear model's residuals after its step (`predicted`, all blocks concatenated) meet a target whose
    residuals now do not: a small gain that crosses a tolerance is worth the iterations."""
    row = 0
    for t, b in zip(problem.targets, blocks):
        after = predicted[row:row + b.size]
        row += b.size
        if not _met(t, b) and _met(t, after):
            return True
    return False


def _blind(problem: _Problem, J: np.ndarray, blocks) -> list[int]:
    """The targets (by index) that are not met and that no variable changes to first order: their rows of J are
    all below _FLAT. The search cannot see them, so it cannot have solved them."""
    out, row = [], 0
    for i, (t, b) in enumerate(zip(problem.targets, blocks)):
        rows = J[row:row + b.size]
        row += b.size
        if not _met(t, b) and float(np.abs(rows).max()) < _FLAT:
            out.append(i)
    return out
