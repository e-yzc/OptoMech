from typing import TYPE_CHECKING

from .analysis.convergence import check_convergence
from .analysis.field_quality import Preview, check_field_quality
from .analysis.report import summarize
from .cli import main
from .design import (
    CaseEvaluation,
    DesignCase,
    Evaluation,
    GroupEvaluation,
    PreparedDesign,
    PreparedDesignGroup,
    prepare_scene,
)
from .engine.trace import TraceResult, ghost_orders, trace, trace_many
from .geometry import Frame
from .mechanics import box_from_frame, convex_blocker, rear_box
from .optimize.design import GroupMeasure, optimize_design, score_design
from .rays import HitResult, PathResult, RayBundle, aimed_grid, check_path, hits
from .scene import Scene, SceneError, check_rays, load_scene, scene_from_dict
from .scene.aiming import PupilAim, audit_aim, resolve_aim

if TYPE_CHECKING:
    from .analysis.physical import PhysicalResult

__all__ = [
    "CaseEvaluation", "DesignCase", "GroupEvaluation", "GroupMeasure", "PreparedDesignGroup",
    "Evaluation", "Frame", "HitResult", "PathResult", "PreparedDesign", "PupilAim", "RayBundle", "Scene", "SceneError", "TraceResult",
    "aimed_grid", "audit_aim", "box_from_frame", "check_path", "convex_blocker", "hits", "load_scene", "main", "optimize_design", "prepare_scene", "rear_box", "resolve_aim",
    "check_convergence", "physical_optics", "scene_from_dict", "score_design", "summarize", "trace", "trace_many", "trace_report",
]


def physical_optics(scene: Scene, detector: str, *, source: str, width_mm: float | None = None, samples: int = 512,
                    padding: int = 2, result: TraceResult | None = None, allow_large: bool = False,
                    solver: str = "auto", output_width_mm: float | None = None) -> "PhysicalResult":
    """Propagate a Gaussian or collimated source along traced routes to a detector or monitor.

    Return the complex field, transverse coordinates in mm and a JSON-ready report.
    Inspect report["diagnostics"] and check convergence in width_mm, samples and padding.
    For split routes reuse trace(scene, record_paths=True). Read .irradiance for the intensity
    summed across independent components, and report["coupled_power"] for a resolved fibre.
    """
    from .analysis.physical import physical_optics as propagate

    if result is None:
        check_rays(scene, allow_large)
    return propagate(scene, detector, source=source, width_mm=width_mm, samples=samples, padding=padding, result=result,
                     solver=solver, output_width_mm=output_width_mm)


def trace_report(scene: Scene, *, ghosts: int | None = None, allow_large: bool = False,
                 field_quality: str = "full", on_preview: Preview | None = None) -> dict:
    """Run the standard trace command in Python, including its memory guard and ghost settings.

    Use the scene's fresnel.ghost_order (default zero) unless ghosts overrides it.
    Set field_quality="fast" to defer beam fits, or "progressive" to send the fast
    report to on_preview before returning the full report from the same trace.
    For raw ray arrays use trace instead, passing ghost_order explicitly to include ghosts.
    """
    check_field_quality(field_quality)
    check_rays(scene, allow_large)
    order = ghost_orders(scene) if ghosts is None else ghosts
    return summarize(scene, trace(scene, ghost_order=order, record_segments="report"),
                     field_quality=field_quality, on_preview=on_preview)
