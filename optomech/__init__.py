"""Public API. Importing the CLI entry point must not initialize the optical engine."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._prefetch import main

# Keep the imports visible to type checkers and frozen application builders.
if TYPE_CHECKING:
    from ._api import physical_optics, trace_report
    from .analysis.convergence import check_convergence
    from .analysis.extinction import extinction
    from .analysis.field_quality import Preview as Preview
    from .analysis.field_quality import check_field_quality as check_field_quality
    from .analysis.jones import JonesPupil, jones_pupil
    from .analysis.reciprocal import reciprocal_coupling, reciprocal_overlap
    from .analysis.report import summarize
    from .design import (
        CaseEvaluation,
        DesignCase,
        Evaluation,
        GroupEvaluation,
        PreparedDesign,
        PreparedDesignGroup,
        prepare_scene,
    )
    from .engine.stream import TraceBatch, trace_batches, trace_coherent
    from .engine.trace import TraceResult, trace, trace_many
    from .engine.trace import ghost_orders as ghost_orders
    from .geometric import geometric_trace
    from .geometry import Frame
    from .mechanics import box_from_frame, convex_blocker, rear_box
    from .optimize.design import GroupMeasure, optimize_design, score_design
    from .rays import HitResult, PathResult, RayBundle, aimed_grid, check_path, hits
    from .scene import Scene, SceneError, load_scene, scene_from_dict
    from .scene import check_rays as check_rays
    from .scene.aiming import PupilAim, audit_aim, resolve_aim
    from .tolerancing import ToleranceStudy, prepare_tolerance

__all__ = [
    "JonesPupil", "jones_pupil", "reciprocal_overlap", "reciprocal_coupling", "extinction",
    "ToleranceStudy", "prepare_tolerance",
    "TraceBatch", "trace_batches", "trace_coherent",
    "CaseEvaluation", "DesignCase", "GroupEvaluation", "GroupMeasure", "PreparedDesignGroup",
    "Evaluation", "Frame", "HitResult", "PathResult", "PreparedDesign", "PupilAim", "RayBundle", "Scene", "SceneError", "TraceResult",
    "aimed_grid", "audit_aim", "box_from_frame", "check_path", "convex_blocker", "hits", "load_scene", "main", "optimize_design", "prepare_scene", "rear_box", "resolve_aim",
    "geometric_trace", "check_convergence", "physical_optics", "scene_from_dict", "score_design", "summarize", "trace", "trace_many", "trace_report",
]


_EXPORTS = {
    "._api": ("physical_optics", "trace_report"),
    ".analysis.convergence": ("check_convergence",),
    ".analysis.field_quality": ("Preview", "check_field_quality"),
    ".analysis.extinction": ("extinction",),
    ".analysis.jones": ("JonesPupil", "jones_pupil"),
    ".analysis.reciprocal": ("reciprocal_coupling", "reciprocal_overlap"),
    ".analysis.report": ("summarize",),
    ".design": ("CaseEvaluation", "DesignCase", "Evaluation", "GroupEvaluation", "PreparedDesign",
                "PreparedDesignGroup", "prepare_scene"),
    ".engine.stream": ("TraceBatch", "trace_batches", "trace_coherent"),
    ".engine.trace": ("TraceResult", "ghost_orders", "trace", "trace_many"),
    ".tolerancing": ("ToleranceStudy", "prepare_tolerance"),
    ".geometric": ("geometric_trace",),
    ".geometry": ("Frame",),
    ".mechanics": ("box_from_frame", "convex_blocker", "rear_box"),
    ".optimize.design": ("GroupMeasure", "optimize_design", "score_design"),
    ".rays": ("HitResult", "PathResult", "RayBundle", "aimed_grid", "check_path", "hits"),
    ".scene": ("Scene", "SceneError", "check_rays", "load_scene", "scene_from_dict"),
    ".scene.aiming": ("PupilAim", "audit_aim", "resolve_aim"),
}
# Submodules historically available as attributes after just `import optomech`.
_MODULES = {"_native", "analysis", "cli", "design", "engine", "geometry", "mechanics", "optimize",
            "parts", "rays", "scene", "sequential", "wave"}


def __getattr__(name: str):
    if name in _MODULES:
        return import_module(f".{name}", __name__)
    for module, names in _EXPORTS.items():
        if name in names:
            value = getattr(import_module(module, __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODULES | {name for names in _EXPORTS.values() for name in names})
