"""Solve for placements: move what a scene's `optimize` block allows until its targets are met.

Damped least squares (Levenberg-Marquardt) on the float64 CPU trace, with a finite-difference Jacobian.
Trials reuse validated geometry when only element poses change. They include hardware and omit ray segments
unless prealignment needs them. Errors are measured in units of each target's tolerance.
A target of zero spread (spot radius, divergence, wavefront) enters ray by
ray, which is what makes the least-squares step exact at a focus; rays are matched between traces by their id.

The parts are fixed: only positions and angles change. By default the mechanics are checked on the result.
With avoid_collisions, pre-alignment and the solve reject trial placements that overlap in the primitive model.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from decimal import Decimal

import numpy as np
import yaml

from .. import mechanics, wave
from ..analysis import report as analysis
from ..analysis.measures import uses_masked_beam
from ..design import PreparedDesign
from ..engine.trace import CoincidentMonitor, chief_launch_count, rays_traced, trace, trace_many
from ..scene import (
    BEAM_MEASURES,
    MEASURES,
    WAVE_MEASURES,
    SceneError,
    Target,
    Variable,
    check_rays,
    needs_field,
    scene_from_dict,
    set_rays,
)
from ..scene import Scene as Scene
from ..scene.aiming import UnreachableAim
from ..scene.yaml_input import load_yaml
from . import path_derivatives

# What a target's residuals are lives in residuals.py; what is said about the solution and how it is written
# out, in report.py. Every name is re-exported here.
from .progress import Progress, local_model
from .report import (
    _COORDS,
    _DIGITS,
    _blind_diagnostics,
    _crossings,
    _facing,
    _finite_or_none,
    _label,
    _replace_numbers,
    _sensitivity,
    _target_detectors,
    _undetermined,
    _unit,
)
from .report import _LEAST_GAP_MM as _LEAST_GAP_MM
from .report import _depth as _depth
from .report import _number as _number
from .report import _target_label as _target_label
from .residuals import _LEAST_COUPLING as _LEAST_COUPLING
from .residuals import _by_ray, _field_errors, _into_mode, _matched, _merit, _met, _residual, _wrapped, target_hits
from .residuals import _coupling_residual as _coupling_residual
from .residuals import _dark as _dark
from .residuals import _key as _key
from .residuals import _quadratic as _quadratic
from .residuals import _whole_visibility as _whole_visibility
from .residuals import measure as target_measure

_STEP = 1e-5  # finite-difference step, mm or degrees


class _Problem:
    """The scene as data, its variables, and how to turn a vector of shifts into a traced scene."""

    def __init__(self, source: str | dict, *, installed: bool = False):
        if isinstance(source, str):
            try:
                self.data = load_yaml(source)
            except yaml.YAMLError as e:
                raise SceneError(f"the scene is not valid YAML: {e}") from None
        elif isinstance(source, dict):
            self.data = copy.deepcopy(source)  # the caller's dict is never changed
        else:
            raise SceneError(f"the scene must be YAML text or a mapping, got {type(source).__name__}")
        self.scene = scene_from_dict(self.data)
        if self.scene.optimize is None:
            raise SceneError("the scene has no 'optimize' block. Add one with 'variables' (what may move) and "
                             "'targets' (what a detector should measure); the scene guide shows the form")
        self.variables: list[Variable] = self.scene.optimize.variables
        if installed:
            # Only write changes that reproduce the same installation on reload.
            # The scene validator has already checked all adjuster travel bounds.
            fixed = {el.name for el in self.scene.elements if el.mount}
            fixed.update(name for members in self.scene.cages.values() for name in members)
            fixed.update(src.name for src in self.scene.sources if src.body)
            for v in self.variables:
                if v.vary in (*_COORDS, "along_axis", "yaw_deg", "pitch_deg"):
                    for name in v.of:
                        if name in fixed:
                            raise SceneError(f"Installed hardware fixes '{name}.{v.vary}'. "
                                             "Use a supported adjust_* control or allow repositioning.")
        elements = {e.name for e in self.scene.elements}
        self._pose_trials = not self.scene.cages and all(
            v.vary in (*_COORDS, "along_axis", "yaw_deg", "pitch_deg") and elements.issuperset(v.of)
            for v in self.variables)
        self.installed = installed
        self._trial_base: PreparedDesign | None = None
        self.objective = self.scene.optimize.objective
        self.targets: list[Target] = self.scene.optimize.targets
        # The field takes four more traces per trial; trace it only when a target is measured from it (a paraxial
        # coupling is not: needs_field).
        self.wave = needs_field(self.scene, [t.measure for t in self.targets])
        self.path_derivatives = path_derivatives.eligible(self)
        # Without a coupling target the trials trace no chief rays for one (Scene.without_couplings).
        self.couplings = any(t.measure == "coupling" for t in self.targets)
        self.placed = {s["name"]: s for s in [*self.data["sources"], *self.data["elements"]]}
        self.axes = {**{s.name: s.frame[2] for s in self.scene.sources}, **{e.name: e.axis for e in self.scene.elements}}
        self.strategy = "active-set"
        self.progress = Progress()
        self.stages: list[dict] = []
        self.traces = 0
        # A slope across a switch between pupil integration and beamlets is not a physical derivative.
        self.beam_switches: set[str] = set()
        self.unstable_slopes = False
        self.monitor_conflicts = 0
        self.missing_probe = False
        # The most rays the search may launch (max_rays of optimize_dict); None for no cap.
        self.max_rays: int | None = None
        self.rays = 0  # rays launched by every trace of the search, neighbour traces of the field included
        # For each coupling target wanted at 1 (by index), the wave sources whose light it could count
        # (_coupling_sources), whether or not it reaches the face in the scene as written: its residuals keep one
        # block per source between traces, whether that light arrives or not.
        self.coupling_sources: dict[int, list[int]] = {}
        # The shifts the search may take: each variable's range, narrowed where it would carry an element through
        # the plane of a target detector it stands in front of (stops: (variable index, 'lo' | 'hi') to
        # (element, detector, clearance in mm) for each limit so narrowed).
        self.lo = [v.lo for v in self.variables]
        self.hi = [v.hi for v in self.variables]
        # Project absolute limits onto the writable grid once. Use the original decimal
        # bounds, since recovering them from a shift can move an exact endpoint by one ulp.
        self.output_limits = {}
        scale = 10 ** _DIGITS
        for v, spec in zip(self.variables, self.data["optimize"]["variables"], strict=True):
            if "range" in spec:
                continue
            lo = math.ceil(Decimal(str(spec["min"])) * scale) / scale
            hi = math.floor(Decimal(str(spec["max"])) * scale) / scale
            if lo > hi:
                raise SceneError(f"optimize: no value of {v.of[0]}.{v.vary} within bounds at six decimal places")
            self.output_limits[v.of[0], v.vary] = lo, hi
        self.stops: dict[tuple[int, str], tuple[str, str, float]] = {}
        self._keep_in_front()
        self.avoid_collisions = self.scene.optimize.avoid_collisions
        self.rejected = 0
        self.last_collision = ""
        if self.avoid_collisions:
            for scene in (self.scene, self._scene([0.0] * len(self.variables), _DIGITS)):
                if scene is None:
                    raise SceneError("optimize: the starting scene cannot be built at six decimal places")
                collisions = mechanics.primitive_collisions(scene)["collisions"]
                if collisions:
                    raise SceneError("optimize: avoid_collisions needs a clear starting layout even at six decimal "
                                     f"places. {collisions[0]['message']}")

    def _motion(self, j: int, name: str) -> np.ndarray:
        """How far element or source `name` moves per unit of variable j, as a world vector (zero if it does not)."""
        v = self.variables[j]
        if name not in v.of or v.vary not in (*_COORDS, "along_axis"):  # an angle moves nothing
            return np.zeros(3, dtype=np.float64)
        along = self.axes[name] if v.vary == "along_axis" else tuple(float(c == v.vary) for c in _COORDS)
        return np.array(along, dtype=np.float64)

    def _keep_in_front(self):
        """Narrow each position variable so that, moved alone, it cannot carry an element through the plane of a
        target detector that it stands in front of (within the detector's diameter): the detector would then
        measure the light before that element, and the two would occupy one place."""
        detectors = _target_detectors(self.scene, self.targets)
        if self.objective is not None:
            assert self.scene.optimize is not None
            names = {spec["at"] for spec in (self.objective, *self.scene.optimize.constraints)}
            detectors = [e for e in self.scene.elements if e.name in names]
        for d in detectors:
            n = np.array(d.axis, dtype=np.float64)
            for e in self.scene.elements:
                pair = _facing(e, d)
                if pair is None:
                    continue
                gap, clearance = pair
                if gap >= -clearance:  # not in front of the detector plane as written: not ours to keep there
                    continue
                for j in range(len(self.variables)):
                    rate = float((self._motion(j, e.name) - self._motion(j, d.name)) @ n)
                    if abs(rate) < 1e-12:
                        continue
                    limit = (-clearance - gap) / rate  # the shift that brings the element to the plane
                    if rate > 0 and limit < self.hi[j]:
                        self.hi[j], self.stops[j, "hi"] = limit, (e.name, d.name, clearance)
                    elif rate < 0 and limit > self.lo[j]:
                        self.lo[j], self.stops[j, "lo"] = limit, (e.name, d.name, clearance)

    def values(self, shifts, digits: int | None = None) -> dict[tuple[str, str], float]:
        """Every number in the file that the shifts change: (name, 'x' | 'y' | 'z' | 'yaw_deg' | 'pitch_deg', or a
        polarization element's angle, 'transmission_axis_deg' | 'fast_axis_deg' | 'rotation_deg') to value.
        The search works on exact values; `digits` rounds them for writing out."""
        out: dict[tuple[str, str], float] = {}
        for v, shift in zip(self.variables, shifts):
            for name in v.of:
                raw = self.placed[name]
                if v.vary not in (*_COORDS, "along_axis"):  # a number of its own: an angle
                    out[name, v.vary] = raw[v.vary] + shift
                    continue
                along = self.axes[name] if v.vary == "along_axis" else tuple(float(c == v.vary) for c in _COORDS)
                for c, start, a in zip(_COORDS, raw["position"], along):
                    if a:
                        out[name, c] = out.get((name, c), start) + shift * a
        if digits is not None:
            out = {k: round(v, digits) for k, v in out.items()}
            for key, (lo, hi) in self.output_limits.items():
                out[key] = min(hi, max(lo, out[key]))
        return out

    def affords(self, traces: int, reserve: int = 0, *, chiefs: int = 0) -> bool:
        """Whether `traces` more traces of the scene can be launched and leave room for `reserve` after them."""
        if self.max_rays is None:
            return True
        per_trace = rays_traced(self.scene, self.wave, reserve_retrace=True)
        return self.rays + (traces + reserve) * per_trace + chiefs * chief_launch_count(self.scene) <= self.max_rays

    def run(self, shifts):
        """Trace the scene with these shifts. None where the scene cannot be built."""
        return self.run_many([shifts])[0]

    def trial(self, shifts, chief_only: bool = False):
        """Check candidate placements before tracing. Difference probes remain free to measure optical slopes
        on either side of a contact. Reject a step if even just the values written to disk cause a collision."""
        if not self.avoid_collisions:
            return self.run_many([shifts], chief_only=chief_only)[0]
        scene = self._scene(shifts)
        for candidate in (scene, self._scene(shifts, _DIGITS)):
            if candidate is None:
                return None
            collisions = mechanics.primitive_collisions(candidate)["collisions"]
            if collisions:
                self.rejected += 1
                self.last_collision = collisions[0]["message"]
                return None
        return self._trace_scenes([scene], chief_only)[0]

    def run_many(self, many, chief_only: bool = False):
        """Trace trial shifts in one batch, optionally with only chief rays for prealignment."""
        return self._trace_scenes([self._scene(shifts) for shifts in many], chief_only)

    def _trace_scenes(self, scenes, chief_only: bool):
        built = [sc for sc in scenes if sc is not None]
        # A monitor conflict can occur after the entire batch has launched. Under a hard ray cap
        # keep probes independent so no successful probe has to be paid for twice.
        if self.max_rays is not None and len(built) > 1 and (
                any(e.type == "monitor" for e in self.scene.elements) or any(s.aim for s in self.scene.sources)):
            return [self._trace_scenes([sc], chief_only)[0] for sc in scenes]
        if chief_only:
            # Prealignment steers the chief rays without hardware or a sampled field.
            for sc in built:
                for src in sc.sources:
                    src.rays = 1
                    if src.wave:
                        src.type, src.diffraction = "collimated", False
        try:
            traced = trace_many(built, device="cpu", dtype="float64", wave=self.wave and not chief_only,
                                block=not chief_only, record_segments=chief_only or self.path_derivatives)
        except (UnreachableAim, CoincidentMonitor) as error:
            if not self.traces:
                raise
            self.rays += error.rays_traced
            # Recover valid derivative probes from a failed batch.
            if len(scenes) > 1:
                self.traces += len(built)
                return [self._trace_scenes([sc], chief_only)[0] for sc in scenes]
            if isinstance(error, CoincidentMonitor):
                self.monitor_conflicts += 1
            self.traces += 1
            return [None]
        self.traces += len(scenes)
        self.rays += sum(result.rays_traced for result in traced)
        results = iter(traced)
        return [None if sc is None else (sc, next(results)) for sc in scenes]

    def shifted_data(self, values: dict[tuple[str, str], float]) -> dict:
        """Apply trial or rounded solution values to a copy of the scene data."""
        data = copy.deepcopy(self.data)
        placed = {s["name"]: s for s in [*data["sources"], *data["elements"]]}
        for (name, key), value in values.items():
            if key in _COORDS:
                placed[name]["position"][_COORDS.index(key)] = value
            else:
                placed[name][key] = value
        return data

    def verified_scene(self, data: dict) -> Scene:
        """Reload the written candidate, keeping the installed seats and hardware."""
        if not self.installed:
            return scene_from_dict(data)
        from ..mechanics.articulation import hardware_reference

        trial = scene_from_dict(data, _installation=self.scene)
        trial.hardware_reference = hardware_reference(self.scene, trial)
        return trial

    def _scene(self, shifts, digits: int | None = None):
        """The scene with these shifts, or None where it cannot be built."""
        values = self.values(shifts, digits)
        try:
            if self._pose_trials or self.installed:
                # Share the prepared API's absolute placements, copy-on-write
                # scene data and packing cache.
                if self._trial_base is None:
                    data = {k: v for k, v in self.data.items() if k != "optimize"}
                    self._trial_base = PreparedDesign(data, installed=self.installed)
                scene = self._trial_base._place({f"{name}.{key}": value for (name, key), value in values.items()})
            else:
                data = self.shifted_data(values)
                del data["optimize"]
                scene = scene_from_dict(data)
        except SceneError:
            return None
        return scene if self.couplings else scene.without_couplings()

    def hits(self, run, target: Target):
        """The rays a target is about, or None if there are none."""
        if run is None:
            return None
        scene, res = run
        return target_hits(scene, res, target)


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


def _solve(problem: _Problem, max_iterations: int, x0: np.ndarray | None = None, slopes_at_end: bool = True,
           gain_stop: float | None = None, strategy: str = "active-set", initial_run=None):
    """The damped least-squares search. slopes_at_end: trace the Jacobian at the result where the search did not
    stop on one (for the sensitivity, the undetermined combinations and the blind check); without it J is None
    then. gain_stop: the relative-gain stop (GAIN_STOP, below) or None for its default."""
    from .._native import native

    gain_stop = GAIN_STOP if gain_stop is None else float(gain_stop)
    variables = problem.variables
    # the search works in units of each variable's range, within its limits narrowed by the detectors (_Problem)
    scale, lo, hi = _search_bounds(problem)
    x = np.zeros(len(variables), dtype=np.float64) if x0 is None else np.minimum(np.maximum(x0, lo), hi)
    run = problem.run(x.tolist()) if initial_run is None else initial_run
    for i, t in enumerate(problem.targets):
        h = problem.hits(run, t)
        if h is not None and _into_mode(t):
            problem.coupling_sources[i] = _coupling_sources(problem.scene, t, h)
    blocks = _residuals(problem, run)
    for t in problem.targets:
        h = problem.hits(run, t)
        if h is None:
            raise SceneError(f"optimize target {t.measure} at '{t.at}': no light{f' from {t.source!r}' if t.source else ''} "
                             "reaches it in the scene as written. If the beam passes close by, give the detector a larger "
                             "diameter while solving; otherwise trace the scene and act on its diagnostics first")
        if t.measure == "pol_angle_deg" and not math.isfinite(analysis.pol_measure(h, t.measure)):
            s1, s2, s3 = (float(v) for v in analysis.stokes(h))
            raise SceneError(f"optimize target pol_angle_deg at '{t.at}': the light there has no linear part "
                             f"(S1 {s1:.3g}, S2 {s2:.3g}, S3 {s3:.3g} over S0: "
                             f"{'circular' if abs(s3) > 0.5 else 'unpolarized'}), so it has no angle to solve from. "
                             "Start where the light is linear or elliptical, or target stokes_s1, stokes_s2 or "
                             "stokes_s3 instead")
    start_merit = _merit(blocks)
    if not math.isfinite(start_merit):
        raise SceneError("optimize: the targets give no finite number in the scene as written (a measure of a beam "
                         "that is not there); trace the scene and act on its diagnostics first")
    start = run
    problem.strategy = strategy
    progress = getattr(problem, "progress", None)
    if progress is not None and initial_run is None:
        progress.record(start_merit, problem.rays, "start")
    current_merit = start_merit
    bad_slopes = 0
    # Reserve the end Jacobian and verification trace, even for rejected trials.
    owed = len(variables) + 1
    J: np.ndarray | None = None
    trial, trial_run, trial_blocks = x, run, blocks
    rejected_before = problem.rejected
    free_hessian: np.ndarray
    free_gradient: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def linearize(merit):
        nonlocal J, bad_slopes, free_hessian, free_gradient, rejected_before, lower, upper
        assert blocks is not None  # its merit is finite (checked at the start, and of every step taken)
        r = np.concatenate(blocks)
        J, bad = _finite(_jacobian(problem, x.tolist(), run, blocks) * scale)
        bad_slopes += bad
        if bad and bad == J.size:
            return "numerical_error"
        if float(np.abs(J).max()) < _FLAT:  # nothing answers any variable: no step can be learnt, so try none
            return "no_slope"
        gradient, hessian = J.T @ r, J.T @ J
        # A variable at a limit that the slope pushes further out stays there for this step.
        free = ~(((x <= lo) & (gradient > 0)) | ((x >= hi) & (gradient < 0)))
        if strategy == "active-set":
            # Solve the rectangular model directly for the stationarity test.
            # The bounded step may release any of these coordinates.
            model_step = np.linalg.lstsq(J[:, free], -r, rcond=None)[0]
            gained = max(0.0, -0.5 * float(gradient[free] @ model_step))
        else:
            gained, model_step = _predicted_gain(gradient[free], hessian[free][:, free])
        if gained < gain_stop * merit ** 2 and (
                gained < _GAIN_FLOOR * merit ** 2 or not _meets_more(problem, blocks, r + J[:, free] @ model_step)):
            # The linear model's best step would lower the merit by less than gain_stop of it, and would meet no target
            # not met yet (or gains less than _GAIN_FLOOR, digits of the merit, whatever it meets): a minimum to all
            # that matters. Where the residuals do not vanish there, Gauss-Newton only creeps on (linearly).
            return "converged"
        rejected_before = problem.rejected
        if strategy == "active-set":
            lower, upper = (lo - x) / scale, (hi - x) / scale
            free_hessian, free_gradient = hessian, gradient
            return np.ones(len(x), dtype=bool)
        free_hessian, free_gradient = hessian[free][:, free], gradient[free]
        return free

    def step(damping):
        if strategy == "projected":
            return _damped_step(free_hessian, free_gradient, damping).tolist(), -1.0
        return native.bench_step(free_hessian.ravel().tolist(), free_gradient.tolist(),
                                 lower.tolist(), upper.tolist(), damping)

    def evaluate(candidate):
        nonlocal trial, trial_run, trial_blocks, current_merit
        trial = candidate
        trial_run = problem.trial(candidate.tolist())
        trial_blocks = _residuals(problem, trial_run)
        value = _merit(trial_blocks)
        # placement_search accepts exactly the strict improvements.
        if progress is not None:
            progress.record(value, problem.rays, "accepted" if value < current_merit else "rejected")
            current_merit = min(current_merit, value)
        return value

    def accept():
        nonlocal x, run, blocks, J
        x, run, blocks = trial, trial_run, trial_blocks
        J = None

    history, status = native.placement_search(
        x, lo, hi, scale, start_merit, max_iterations, linearize, step,
        evaluate, lambda count: bool(problem.affords(count, owed)), accept, lambda: problem.rejected - rejected_before)
    if J is None and slopes_at_end:
        J, bad = _finite(_jacobian(problem, x.tolist(), run, blocks) * scale)
        bad_slopes += bad
    if status == "converged" and J is not None and _blind(problem, J, blocks):
        status = "no_slope"
    return x, start, history, status, J, scale, blocks, bad_slopes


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


def _result(problem: _Problem, solution, values: dict, end, max_iterations: int, report: dict | None) -> dict:
    """The optimizer's answer, measured on the solved scene as written out (`end`: that scene and its trace)."""
    x, start, history, status, J, scale, blocks, bad_slopes = solution
    converged = status == "converged"
    diagnostics: list[str] = []
    if status == "iteration_limit":
        diagnostics.append(f"The search stopped at its limit of {max_iterations} iterations while still improving; "
                           "run it again on the solved scene or raise the limit.")
    elif status == "ray_limit":
        diagnostics.append(f"The search stopped after {len(history) - 1} iterations while still improving: its next "
                           f"step would have passed the {problem.max_rays} rays it may launch. The best point so far "
                           "is kept.")
    elif status == "numerical_error":
        diagnostics.append("The search stopped without finding a minimum: its trial scenes gave no finite measure of "
                           "the targets. The beam is probably lost or degenerate near the start; trace the scene and "
                           "act on its diagnostics, or narrow the variables' ranges.")
    elif status == "no_slope":
        diagnostics += _blind_diagnostics(problem, _blind(problem, J, blocks), end)
    if problem.monitor_conflicts:
        diagnostics.append(f"Rejected {problem.monitor_conflicts} placements with coincident monitor hits.")
        if problem.missing_probe and J is not None:
            diagnostics.append("Sensitivity is unavailable because a final probe could not be traced.")
            J = None
    if problem.beam_switches:
        names = ", ".join(sorted(problem.beam_switches))
        diagnostics.append(f"Beam size at {names} switched between masked-pupil propagation and beamlets during "
                           "a slope calculation. The change can distort alignment. Check the result at higher "
                           "ray counts and nearby positions.")
        if problem.unstable_slopes and J is not None:
            diagnostics.append("Sensitivity is unavailable because the final probes crossed that model boundary.")
            J = None
    if problem.rejected:
        diagnostics.append(f"Rejected {problem.rejected} trial placements for primitive collisions. "
                           f"Last rejected placement: {problem.last_collision}")
    if bad_slopes:
        diagnostics.append(f"{bad_slopes} slopes of the targets came out as no finite number and were taken as zero.")

    variables = []
    for j, (v, shift) in enumerate(zip(problem.variables, x.tolist())):
        # at a limit to the digits written out (a step that stops just short of one is there for the solved file)
        left, right = shift - problem.lo[j], problem.hi[j] - shift
        side = ("lo" if left <= right else "hi") if min(left, right) <= 5e-7 else None
        stop = problem.stops.get((j, side)) if side is not None else None
        entry = {"of": list(v.of), "vary": v.vary, "unit": _unit(v), "change": round(shift, _DIGITS) + 0.0,
                 "allowed": [round(v.lo, _DIGITS), round(v.hi, _DIGITS)], "at_limit": side is not None}
        if len(v.of) == 1 and v.vary != "along_axis":
            raw = problem.placed[v.of[0]]
            entry["start"] = raw["position"][_COORDS.index(v.vary)] if v.vary in _COORDS else raw[v.vary]
            entry["value"] = values[v.of[0], v.vary]
            if (v.of[0], v.vary) in problem.output_limits:
                entry["change"] = round(entry["value"] - entry["start"], _DIGITS) + 0.0
        entry["active_bound"] = {"lo": "lower", "hi": "upper"}.get(side) if side else None
        variables.append(entry)
        if stop:
            element, detector, clearance = stop
            entry["stopped_by"] = detector
            diagnostics.append(f"{_label(v)} stopped at {shift:+g} {_unit(v)}, where '{element}' reaches the plane of "
                               f"detector '{detector}' (its position {clearance:.3g} mm in front of it): the search keeps "
                               f"it in front, since past that '{detector}' would measure the light before '{element}'. "
                               f"If the target wants it further, move '{detector}' or choose other parts.")
        elif entry["at_limit"]:
            diagnostics.append(f"{_label(v)} stopped at its limit of {shift:+g} {_unit(v)}. If the layout allows, widen its "
                               "range; otherwise the targets are not reachable with these variables.")
    diagnostics += _crossings(problem, end[0])

    def show(t: Target, numbers):
        if numbers is None:
            return None
        return round(numbers[0], 9) if MEASURES[t.measure][0] == 1 else [round(a, 9) for a in numbers]

    def measured(t: Target, hits, res):
        """Also check each paraxial path during its fit, even when no scene summary was requested."""
        if hits is None:
            return None, {}
        if t.measure == "coupling" and "chief_Q" in hits:
            paths = wave.paraxial.path_couplings(hits)
            eta = wave.paraxial.coupling_from_paths(paths, wave.paraxial.arrived(hits))
            return [eta], wave.paraxial.fit_quality(paths)
        return target_measure(hits, t.measure, t.reference, analysis.fields(res)).tolist(), {}

    targets = []
    for t in problem.targets:
        h0, h1 = problem.hits(start, t), problem.hits(end, t)
        with _field_errors(t):
            before, quality_start = measured(t, h0, start[1])
            after, quality_end = measured(t, h1, end[1])
        met = after is not None and all(abs(_wrapped(t, a - b)) <= t.tolerance for a, b in zip(after, t.target))
        entry = {"at": t.at, "measure": t.measure, "target": show(t, t.target), "tolerance": t.tolerance,
                 "start": show(t, before), "value": show(t, after), "met": met}
        entry.update({k: getattr(t, k) for k in ("source", "reference") if getattr(t, k) is not None})
        if t.measure == "coupling":
            entry["model"] = "paraxial" if "chief_Q" in h0 else "field"
            entry.update(quality_end)
            diagnostics.extend(analysis.fiber_diagnostics(t.at, quality_end, source=t.source, start=quality_start))
        targets.append(entry)
        if not met:
            diagnostics.append(f"Target {t.measure} at '{t.at}' is {show(t, after)}, not within {t.tolerance:g} of {show(t, t.target)}.")
        p0, p1 = float(h0["power"].sum()), float(h1["power"].sum()) if h1 is not None else 0.0
        if t.measure != "power" and p1 < 0.99 * p0:
            diagnostics.append(f"The power on '{t.at}' fell from {p0:.4g} to {p1:.4g} ({100 * (p1 / p0 - 1):.1f}%): light is "
                               f"being cut on the way (scene_diagnostics says where). A 'power' target at '{t.at}' would hold it.")
    # Where the search is blind, its slopes say nothing about which variables matter.
    diagnostics = list(dict.fromkeys(diagnostics)) + ([] if status == "no_slope" or J is None
                                                      else _undetermined(problem, J, x, scale))

    final_merit = _merit(_residuals(problem, end))
    met_all = all(t["met"] for t in targets)
    model = None if J is None or bad_slopes else local_model(J, blocks, x, problem.lo, problem.hi)
    search = problem.progress.report(problem.strategy, final_merit, problem.rays, met_all,
                                     valid=math.isfinite(final_merit), converged=converged, model=model)
    search["stages"] = problem.stages
    return {
        "search": search,
        "collision_rejections": problem.rejected,
        "scene": problem.scene.name,
        "converged": converged,
        "status": status,
        "all_targets_met": met_all,
        "valid": math.isfinite(final_merit),
        "iterations": len(history) - 1,
        "traces": problem.traces,
        "rays_traced": problem.rays,
        "merit": {"start": round(history[0], 6), "end": _finite_or_none(final_merit),
                  "history": [round(m, 6) for m in history],
                  "meaning": "root sum of squares of the target errors, each in units of its tolerance (a coupling "
                             "or a visibility wanted at 1 adds ln(measure) / ln(1 - tolerance) to the sum of squares, a "
                             "dark port its power / tolerance)"},
        "variables": variables,
        "targets": targets,
        "sensitivity": None if J is None else {
            "meaning": "for each variable at the solution, with the others held: 'slopes_per_unit' is the change of each "
                       "measure per mm or degree (spreads at a zero target have none: they grow both ways), "
                       "'holds_targets' is how far it may move [down, up] before a target leaves its tolerance, and "
                       "'limited_by' names that target. null where a target is not met at all; a linear estimate.",
            "variables": _sensitivity(problem, J, scale, blocks),
        },
        "diagnostics": diagnostics,
        "scene_diagnostics": None if report is None else report["diagnostics"],
    }


def _staged_solve(problem: _Problem, maximum: int, x0, sensitivity: bool, gain_stop, strategy: str, stages):
    """Warm start on cheaper ray sets, keeping the original variable origins and bounds."""
    if strategy not in ("active-set", "projected"):
        raise SceneError("least squares requires strategy active-set or projected")
    if not stages:
        return _solve(problem, maximum, x0, sensitivity, gain_stop, strategy)
    sampled = [s.rays for s in problem.scene.sources if s.given is None]
    previous = 0
    remaining = maximum
    warm = x0
    for count in stages:
        if type(count) is not int or not sampled or not previous < count < min(sampled):
            raise SceneError("ray_stages must increase below the full ray count of every sampled source")
        previous = count
    # Keep the full-resolution start, a check on the warm start, final
    # derivatives and verification. Never compare merits across ray sets.
    per_trace = rays_traced(problem.scene, problem.wave, reserve_retrace=True)
    reserve = (len(problem.variables) + 3) * per_trace
    for count in stages:
        if remaining < 2:
            break
        coarse = _Problem(problem.data, installed=problem.installed)
        set_rays(coarse.scene, count)
        for src in coarse.scene.sources:
            if src.given is None:
                coarse.placed[src.name]["rays"] = count
        coarse._trial_base = None
        if problem.max_rays is not None:
            coarse.max_rays = problem.max_rays - problem.rays - reserve
            if not coarse.affords(len(problem.variables) + 3):
                continue
        limit = min(4, remaining - 1)
        try:
            trial = _solve(coarse, limit, warm, False, gain_stop, strategy)
        except SceneError:
            # A sparse pupil can miss the target entirely.
            break
        finally:
            problem.rays += coarse.rays
            problem.traces += coarse.traces
            problem.rejected += coarse.rejected
            problem.stages.append({"rays_per_source": count, "rays": coarse.rays,
                                   "accepted": coarse.progress.accepted, "rejected": coarse.progress.rejected})
        warm = trial[0]
        remaining -= min(limit, len(trial[2]))
    if warm is x0:
        return _solve(problem, remaining, x0, sensitivity, gain_stop, strategy)
    initial = np.zeros(len(problem.variables)) if x0 is None else x0
    start = problem.run(initial.tolist())
    for i, target in enumerate(problem.targets):
        hits = problem.hits(start, target)
        if hits is not None and _into_mode(target):
            problem.coupling_sources[i] = _coupling_sources(problem.scene, target, hits)
    original = _merit(_residuals(problem, start))
    problem.progress.record(original, problem.rays, "start")
    candidate = problem.trial(warm.tolist())
    score = _merit(_residuals(problem, candidate))
    problem.progress.record(score, problem.rays, "accepted" if score < original else "rejected")
    if score < original:
        solution = _solve(problem, remaining, warm, sensitivity, gain_stop, strategy, candidate)
        return (solution[0], start, [original, *solution[2]], *solution[3:])
    return _solve(problem, remaining, initial, sensitivity, gain_stop, strategy, start)


def optimize(text: str, max_iterations: int = 40, use_vendor: bool = False, png: str | None = None,
             gain_stop: float | None = None, allow_large: bool = False, *, settings: dict | None = None,
             collision_mode: str = "cad", rays: int | None = None, finalize: Callable[[str, set[str]], str] | None = None,
             installed: bool = False, strategy: str | None = None, starts: int = 1,
             ray_stages: tuple[int, ...] = (), search_report: bool = False) -> tuple[dict, str]:
    """Solve the `optimize` block of a scene given as YAML text. Returns the result and the solved scene text,
    which is the input with only the varied numbers changed. gain_stop: the relative-gain stop, GAIN_STOP if None.
    A scene whose rays would take too much memory to trace is refused before anything is traced unless allow_large
    (check_rays). Editor settings and ray overrides apply only to this run. The optional finalizer resolves
    automatic hardware on the rounded placement before its verification trace. collision_mode only controls
    the final report. The solver always honors avoid_collisions. Set search_report=True to require the
    full search history even for scalar scenes eligible for the compact native driver."""
    if installed and finalize is not None:
        raise SceneError("An installed solve cannot reselect mounting hardware in a finalizer")
    problem = _Problem(text if settings is None else {**load_yaml(text), "optimize": settings}, installed=installed)
    if rays is not None:
        set_rays(problem.scene, rays)
        # Collision checks may have prepared the original ray counts already.
        problem._trial_base = None
        for source in problem.scene.sources:
            if source.given is None:
                problem.placed[source.name]["rays"] = source.rays
    check_rays(problem.scene, allow_large)
    _replace_numbers(text, problem.values([0.0] * len(problem.variables)))  # can the result be written? before solving
    solved_text = ""

    def verify_scene(values) -> Scene:
        nonlocal solved_text
        solved_text = _replace_numbers(text, values)
        if finalize is not None:
            solved_text = finalize(solved_text, {name for name, _ in values})
        scene = problem.verified_scene(load_yaml(solved_text))
        if rays is not None:
            set_rays(scene, rays)
        return scene

    if problem.objective is not None:
        from .placement import solve_placement

        if ray_stages:
            raise SceneError("ray_stages requires least-squares targets")

        if png or gain_stop is not None:
            raise SceneError("optimization PNG and gain_stop require least-squares targets")
        if (not search_report and settings is None and rays is None and finalize is None and not use_vendor
                and strategy is None and type(starts) is int and starts == 1
                and collision_mode in ("primitives", "skipped") and type(max_iterations) is int
                and 0 < max_iterations <= 2147483647):
            import json

            from .._native import native, workers
            from ..geometric import _material, _part

            try:
                report_text, solved_text = native.inline_optimize(
                    text, _part, _material, workers(), collision_mode, max_iterations, installed)
            except ValueError:
                pass  # Unsupported geometry or diagnostics need the complete driver.
            else:
                native_result = json.loads(report_text)
                native_result.pop("collision_mode", None)
                return native_result, solved_text
        result, _, _ = solve_placement(problem, max_iterations, use_vendor=use_vendor,
                                       collision_mode=collision_mode, verify_scene=verify_scene,
                                       strategy=strategy or "hybrid", starts=starts)
        return result, solved_text
    if type(starts) is not int or starts != 1:
        raise SceneError("multiple starts require a scalar objective")
    solution = _staged_solve(problem, max_iterations, None, True, gain_stop, strategy or "active-set", ray_stages)
    x, start, history = solution[:3]
    values = problem.values(x.tolist(), _DIGITS)
    # Everything reported is measured on the scene as written out, rounding included.
    solved = verify_scene(values)
    if finalize is not None and problem.avoid_collisions:
        collisions = mechanics.primitive_collisions(solved)["collisions"]
        if collisions:
            raise SceneError("Final placement has a collision. " + collisions[0]["message"])
    end = (solved, trace(solved, device="cpu", dtype="float64", wave=problem.wave))
    problem.rays += end[1].rays_traced
    report = analysis.summarize(*end, use_vendor=use_vendor, collisions=collision_mode)
    result = _result(problem, solution, values, end, max_iterations, report)
    if png:
        from ..view.render import render_optimization

        result["png"] = str(render_optimization(problem, start, end, history, png))
    return result, solved_text


def optimize_dict(data: dict, max_iterations: int = 40, prealign: bool = False,
                  collision_mode: str = "primitives", max_rays: int | None = None, summarize: bool = True,
                  sensitivity: bool = True, gain_stop: float | None = None, *, installed: bool = False,
                  strategy: str | None = None, starts: int = 1, ray_stages: tuple[int, ...] = ()) -> tuple[dict, dict]:
    """optimize() on a scene given as data, in memory: no YAML text in or out, no ray segments kept and, with
    collision_mode "primitives", no CAD kernel loaded. Returns the result and the solved scene data (a new dict:
    `data` is not changed), with only the varied numbers changed, rounded as optimize() writes them.

    prealign: when some target detector gets no light from the scene as given, first steer the variables so that
    the chief ray of the light it wants passes through the detector centre (tracing without hardware in the way);
    the solve then starts there. The result's "prealign" says whether it ran and how close it brought the ray.

    max_rays caps launch counts for the search and final verification, including automatic polarization retraces.
    The solver reserves the worst case before each step and charges actual launches in "rays_traced". It stops
    before a step that could exceed the cap (status "ray_limit") and keeps the best point so far. Below the initial
    reservation least_rays(data, prealign), SceneError is raised before tracing. With a cap, wavelength warnings
    cover the actual hits of the verified scene, without a separate trace through obstructing hardware.

    "field_unresolved" names the detectors of field targets whose field at the result is not resolved at the rays
    traced (_unresolved: read from the end trace, no ray more).

    For a caller that reads only the solution, its merit, status, iterations and rays:
    summarize=False skips the report of the solved scene (its "scene_diagnostics" and "collisions" are None), and
    sensitivity=False skips the Jacobian traced at the result, where the search ended on a step, only for the
    "sensitivity" (None then), the undetermined-variable diagnostics and the blind check (a search that stops blind
    there reports "converged", not "no_slope"); where it ended on slopes it traced, they are reported as ever. The
    search takes the same steps and stops in the same place either way; only "rays_traced" and "traces" are lower,
    by the Jacobian not traced. gain_stop: as GAIN_STOP, for this call."""
    if collision_mode not in ("primitives", "cad"):
        raise SceneError(f"collision_mode must be 'primitives' or 'cad', not {collision_mode!r}")
    problem = _Problem(data, installed=installed)
    problem.max_rays = max_rays
    if problem.objective is not None:
        from .placement import solve_placement

        if ray_stages:
            raise SceneError("ray_stages requires least-squares targets")

        if prealign or gain_stop is not None:
            raise SceneError("prealign and gain_stop require least-squares targets")
        result, solved_data, _ = solve_placement(problem, max_iterations, summarize=summarize,
                                                  collision_mode=collision_mode, strategy=strategy or "hybrid", starts=starts)
        return result, solved_data
    if not problem.affords(len(problem.variables) + 2 + bool(prealign)):
        raise SceneError(f"optimize: the search may launch {max_rays} rays, and it needs at least "
                         f"{least_rays(data, prealign)} (a trace of the start, one per variable for the slopes, and "
                         f"one of the result{', and one to see whether to pre-align' if prealign else ''}); nothing "
                         "was traced")
    x0, pre = _prealign(problem) if prealign else (None, {"ran": False})
    if type(starts) is not int or starts != 1:
        raise SceneError("multiple starts require a scalar objective")
    solution = _staged_solve(problem, max_iterations, x0, sensitivity, gain_stop, strategy or "active-set", ray_stages)
    x = solution[0]
    values = problem.values(x.tolist(), _DIGITS)
    solved_data = problem.shifted_data(values)
    solved = problem.verified_scene(solved_data)
    use_hits = summarize and max_rays is not None and bool(analysis.parts_to_check(solved))
    end = (solved, trace(solved, device="cpu", dtype="float64", wave=problem.wave,
                         record_segments=True if use_hits else "chief" if summarize else False))
    problem.rays += end[1].rays_traced
    reached = analysis.reached_by_trace(*end) if use_hits else None
    report = analysis.summarize(*end, collisions=collision_mode, reached=reached) if summarize else None
    result = _result(problem, solution, values, end, max_iterations, report)
    result["prealign"] = pre
    result["collisions"] = None if report is None else report["collisions"]
    result["field_unresolved"] = _unresolved(problem, end)
    return result, solved_data


def _unresolved(problem: _Problem, end) -> list[str]:
    """The detectors of the field targets (WAVE_MEASURES) at which the field of the scene as written out is not
    resolved at the rays it was traced with (a beamlet phase error above analysis.EXPANSION_LIMIT): its couplings,
    port powers and beam sizes there are those of a blurred field. Read from the end trace, so it costs no ray."""
    out = []
    for at in sorted({t.at for t in problem.targets if t.measure in WAVE_MEASURES}):
        hits = end[1].detector_hits.get(at)
        if not analysis.lit(hits) or "beam_source" not in hits:
            continue
        groups = [b for b in analysis.fields(end[1]).groups(hits) if b.power > 1e-300]
        if groups and max(wave.expansion_error(b) for b in groups) > analysis.EXPANSION_LIMIT:
            out.append(at)
    return out


def as_angles(data: dict, variables: list[dict]) -> None:
    """Write each element whose yaw_deg or pitch_deg a variable varies with both angles (the optimizer varies
    numbers that are in the scene): an 'axis' becomes the angles of the same direction, a missing angle is 0."""
    by_name = {e.get("name"): e for e in data.get("elements") or []}
    for v in variables:
        if not isinstance(v, dict) or v.get("vary") not in ("yaw_deg", "pitch_deg"):
            continue
        of = v.get("of")
        names = of if isinstance(of, list) else [of]
        el = by_name.get(names[0]) if len(names) == 1 else None
        if el is None:
            continue
        axis = el.get("axis")
        if isinstance(axis, list) and len(axis) == 3 and math.hypot(*axis) > 0:
            x, y, z = (c / math.hypot(*axis) for c in axis)
            del el["axis"]
            el["yaw_deg"] = math.degrees(math.atan2(y, x)) if math.hypot(x, y) > 1e-12 else 0.0
            el["pitch_deg"] = math.degrees(math.asin(max(-1.0, min(1.0, z))))
        el.setdefault("yaw_deg", 0.0)
        el.setdefault("pitch_deg", 0.0)


def least_rays(data: dict, prealign: bool = False) -> int:
    """Initial reservation for optimize_dict, including possible automatic retraces: a trace of the start,
    one per variable for the slopes, and one of the result. Prealignment adds a check for dark targets.
    A dark start that requires chief-ray steering may need additional budget."""
    problem = _Problem(data)
    if problem.objective is not None:
        if prealign:
            raise SceneError("prealign requires least-squares targets")
        return 2 * rays_traced(problem.scene, False, reserve_retrace=True)
    return (len(problem.variables) + 2 + bool(prealign)) * rays_traced(problem.scene, problem.wave, reserve_retrace=True)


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
