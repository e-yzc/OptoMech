"""Public convenience wrappers, loaded only when requested."""

from .analysis.field_quality import Preview, check_field_quality
from .analysis.physical import PhysicalResult
from .analysis.report import collision_mode, summarize
from .engine.trace import TraceResult, ghost_orders, trace
from .scene import Scene, check_rays


def physical_optics(scene: Scene, detector: str, *, source: str, width_mm: float | None = None, samples: int = 512,
                    padding: int = 2, result: TraceResult | None = None, allow_large: bool = False,
                    solver: str = "auto", output_width_mm: float | None = None,
                    plane_widths_mm: dict[str, float] | None = None, tolerance: float | None = None,
                    max_samples: int | None = None) -> "PhysicalResult":
    """Propagate a Gaussian or collimated source along traced routes to a detector or monitor.

    Return the complex field, transverse coordinates in mm and a JSON-ready report.
    Inspect report["diagnostics"] and check convergence in width_mm, samples and padding.
    For split routes reuse trace(scene, record_paths=True). Read .irradiance for the intensity
    summed across independent components, and report["coupled_power"] for a resolved fibre.
    Set tolerance to refine the grid up to max_samples and inspect report["convergence"].
    """
    from .analysis.physical import physical_optics as propagate

    if result is None:
        check_rays(scene, allow_large)
    return propagate(scene, detector, source=source, width_mm=width_mm, samples=samples, padding=padding, result=result,
                     solver=solver, output_width_mm=output_width_mm, plane_widths_mm=plane_widths_mm,
                     tolerance=tolerance, max_samples=max_samples)


def trace_report(scene: Scene, *, ghosts: int | None = None, allow_large: bool = False,
                 field_quality: str = "full", on_preview: Preview | None = None, collisions: str = "auto") -> dict:
    """Run the standard trace command in Python, including its memory guard and ghost settings.

    Use the scene's fresnel.ghost_order (default zero) unless ghosts overrides it.
    Set field_quality="fast" to defer beam fits, or "progressive" to send the fast
    report to on_preview before returning the full report from the same trace.
    For raw ray arrays use trace instead, passing ghost_order explicitly to include ghosts.
    """
    mode = collision_mode(collisions)
    check_field_quality(field_quality)
    check_rays(scene, allow_large)
    order = ghost_orders(scene) if ghosts is None else ghosts
    return summarize(scene, trace(scene, ghost_order=order, record_segments="report"),
                     field_quality=field_quality, on_preview=on_preview, collisions=mode)
