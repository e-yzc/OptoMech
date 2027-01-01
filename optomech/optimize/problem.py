"""Map bounded shifts to scenes, trace batches and track ray budgets."""

from __future__ import annotations

import copy
import math
from decimal import Decimal

import numpy as np
import yaml

from .. import mechanics
from ..design import PreparedDesign
from ..engine.trace import CoincidentMonitor, chief_launch_count, rays_traced, trace_many
from ..scene import (
    Scene,
    SceneError,
    Target,
    Variable,
    needs_field,
    scene_from_dict,
)
from ..scene.aiming import UnreachableAim
from ..scene.yaml_input import load_yaml
from . import path_derivatives
from .progress import Progress
from .report import (
    _COORDS,
    _DIGITS,
    _facing,
    _target_detectors,
)
from .residuals import (
    target_hits,
)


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
