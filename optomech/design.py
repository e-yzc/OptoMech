"""Repeated placement trials over a validated scene. Parameter values are absolute, in mm and degrees."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType

import yaml

from . import mechanics
from .engine.trace import TraceResult, rays_traced, trace_many
from .scene import POLARIZATION_VARIES, Nominal, Scene, SceneError
from .scene.articulation import ADJUSTMENT_FIELDS
from .scene.yaml_input import load_yaml


@dataclass(frozen=True)
class Evaluation:
    """One placement, its actual trace and the parameters used to build it. Treat scene data as read-only."""

    scene: Scene
    result: TraceResult
    params: dict[str, float]

    def hits(self, element: str, **options):
        from .rays import hits

        return hits(self.scene, self.result, element, **options)

    def check_path(self, through, **options):
        from .rays import check_path

        return check_path(self.scene, self.result, through, **options)

    def audit_aim(self, source: str, *, tolerance_mm: float = 1e-7):
        from .scene.aiming import audit_aim

        return audit_aim(self.scene, self.result, source, tolerance_mm=tolerance_mm)


class PreparedDesign:
    """Reuse Nominal's validated geometry and packing cache, rebuilding on changes other than element poses."""

    def __init__(self, data: dict, *, history: bool = True, device: str = "auto",
                 wave: bool | None = None, avoid_collisions: bool = False, installed: bool = False):
        self._base = Nominal(data, installed=installed)
        # Validate a supplied solve specification once. Trials can move outside its variable
        # ranges and should share the same pose-only fast path as scenes without a solver.
        self._base.data.pop("optimize", None)
        self._base.scene.optimize = None
        self._locations = {spec["name"]: (section, i)
                           for section in ("elements", "sources", "obstacles")
                           for i, spec in enumerate(self._base.data.get(section) or []) if "name" in spec}
        self._history = history
        self._device = device
        self._wave = wave
        self.avoid_collisions = avoid_collisions
        self.ray_cost = rays_traced(self._base.scene, wave, reserve_retrace=True)

    @property
    def _search_batch_size(self) -> int:
        from .scene.build import TRACE_BYTES_MAX, trace_bytes

        return max(1, int(TRACE_BYTES_MAX / max(1, trace_bytes(self._base.scene))))

    @property
    def adjustment_limits(self) -> dict[str, tuple[float, float]]:
        """Absolute actuator limits in the same coordinates as evaluate()."""
        from .scene.articulation import adjustment_limits

        return {f"{el.name}.{key}": bounds for el in self._base.scene.elements
                for key, bounds in adjustment_limits(el).items()}

    def _place(self, params: dict[str, float]) -> Scene:
        # Only copy the sections and entries being varied. In particular a large launch list is shared.
        base = self._base.data
        data = base.copy()
        for key, value in params.items():
            if not isinstance(key, str) or not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                raise SceneError(f"expected a named finite placement value, got {key!r} = {value!r}")
            name, _, attr = key.rpartition(".")
            if name not in self._locations:
                raise SceneError(f"unknown placement {key!r}; use a scene name and coordinate such as camera.z")
            section, i = self._locations[name]
            if data[section] is base[section]:
                data[section] = list(base[section])
            spec = data[section][i] = data[section][i].copy()
            position = "center" if section == "obstacles" else "position"
            if attr in ("x", "y", "z") and position in spec:
                coords = list(spec[position])
                coords["xyz".index(attr)] = float(value)
                spec[position] = coords
            elif self._base.installed and section == "elements" and attr in ADJUSTMENT_FIELDS:
                spec[attr] = float(value)
            elif attr in ("yaw_deg", "pitch_deg", "wavelength_nm", *POLARIZATION_VARIES, *ADJUSTMENT_FIELDS) and attr in spec:
                spec[attr] = float(value)
            else:
                raise SceneError(f"cannot vary {key!r}; use x, y, z or an explicit angle or wavelength in the scene")
        return self._base.copy(data)

    def evaluate(self, params: Mapping[str, float] | None = None) -> Evaluation:
        """Evaluate one placement, relative to the original scene on every call."""
        return self.evaluate_many([{} if params is None else params])[0]

    def evaluate_many(self, candidates: Iterable[Mapping[str, float]]) -> list[Evaluation]:
        """Trace one batch. The results are in input order, including duplicate placements."""
        params = [dict(p) for p in candidates]
        if not params:
            return []
        scenes = [self._place(p) for p in params]
        results = trace_many(scenes, device=self._device, wave=self._wave,
                             record_segments=self._history, record_paths=self._history)
        return [Evaluation(s, r, p) for s, r, p in zip(scenes, results, params, strict=True)]


@dataclass(frozen=True)
class DesignCase:
    """A prepared scene and an optional mapping from shared values to its absolute placements."""

    design: PreparedDesign
    placements: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None


@dataclass(frozen=True)
class CaseEvaluation:
    """One configuration's trace, actual launch count, and any geometry failure."""

    evaluation: Evaluation | None
    rays_traced: int
    reason: str | None = None
    collision: bool = False
    skipped: bool = False


@dataclass(frozen=True)
class GroupEvaluation:
    """The named configurations evaluated at one shared parameter vector."""

    cases: Mapping[str, CaseEvaluation]
    params: Mapping[str, float]

    @property
    def rays_traced(self) -> int:
        return sum(case.rays_traced for case in self.cases.values())

    def __getitem__(self, name: str) -> Evaluation:
        """Get a configuration's trace, raising KeyError if it could not be produced."""
        case = self.cases[name]
        if case.evaluation is None:
            raise KeyError(f"{name}: {case.reason}")
        return case.evaluation


class PreparedDesignGroup:
    """Trace named configurations with shared search parameters and independent placements."""

    def __init__(self, cases: Mapping[str, PreparedDesign | DesignCase], *,
                 avoid_collisions: bool = False, early_exit: bool = False):
        if not cases or any(not isinstance(name, str) or not name for name in cases):
            raise SceneError("PreparedDesignGroup: provide at least one case with a nonempty name")
        self.cases: Mapping[str, DesignCase] = MappingProxyType({
            name: case if isinstance(case, DesignCase) else DesignCase(case)
            for name, case in cases.items()
        })
        self.avoid_collisions = avoid_collisions
        self.early_exit = early_exit
        self.ray_cost = sum(case.design.ray_cost for case in self.cases.values())

    def evaluate(self, params: Mapping[str, float] | None = None) -> GroupEvaluation:
        """Trace each case in input order, optionally stopping after a geometry failure."""
        return self._evaluate(params, verify=False)

    def verify(self, params: Mapping[str, float] | None = None) -> GroupEvaluation:
        """Trace every case at the selected point, including after a geometry failure."""
        return self._evaluate(params, verify=True)

    def _evaluate(self, params: Mapping[str, float] | None, *, verify: bool) -> GroupEvaluation:
        shared = MappingProxyType(dict(params) if params is not None else {})
        results: dict[str, CaseEvaluation] = {}
        stopped = None
        for name, case in self.cases.items():
            if stopped is not None:
                results[name] = CaseEvaluation(None, 0, f"skipped after failure in {stopped!r}", skipped=True)
                continue
            result = results[name] = self._evaluate_case(case, shared, verify=verify)
            if self.early_exit and not verify and result.reason is not None:
                stopped = name
        return GroupEvaluation(MappingProxyType(results), shared)

    def _evaluate_case(self, case: DesignCase, shared: Mapping[str, float], *, verify: bool) -> CaseEvaluation:
        evaluate = getattr(case.design, "verify", case.design.evaluate) if verify else case.design.evaluate
        evaluation = None
        launched = 0
        try:
            placements = case.placements(shared) if case.placements is not None else shared
            evaluation = evaluate(placements)
            launched = evaluation.result.rays_traced
            if self.avoid_collisions or case.design.avoid_collisions:
                collisions = mechanics.primitive_collisions(evaluation.scene)["collisions"]
                if collisions:
                    return CaseEvaluation(evaluation, launched, collisions[0]["message"], collision=True)
        except SceneError as error:
            return CaseEvaluation(evaluation, launched + error.rays_traced, str(error))
        return CaseEvaluation(evaluation, launched)


def prepare_scene(source: str | Path | dict, *, history: bool = True, device: str = "auto",
                  wave: bool | None = None, avoid_collisions: bool = False, installed: bool = False) -> PreparedDesign:
    """Prepare a mapping or YAML file. Set history=False for compact detector-only evaluations.

    With installed=True, pose errors move the optics relative to the nominal supports.
    Use adjust_* controls to move hardware within the catalog travel limits.
    """
    if isinstance(source, (str, Path)):
        try:
            data = load_yaml(Path(source).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise SceneError(f"cannot load scene {source}: {exc}") from None
    else:
        data = source
    return PreparedDesign(data, history=history, device=device, wave=wave, avoid_collisions=avoid_collisions,
                          installed=installed)
