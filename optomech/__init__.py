from .analysis.report import summarize
from .cli import main
from .engine.trace import TraceResult, ghost_orders, trace
from .scene import Scene, SceneError, check_rays, load_scene, scene_from_dict

__all__ = ["Scene", "SceneError", "TraceResult", "load_scene", "main", "scene_from_dict", "summarize", "trace", "trace_report"]


def trace_report(scene: Scene, *, ghosts: int | None = None, allow_large: bool = False) -> dict:
    """Run the standard trace command in Python, including its memory guard and ghost settings.

    Use the scene's fresnel.ghost_order (default two) unless ghosts overrides it.
    For raw ray arrays use trace instead, passing ghost_order explicitly to include ghosts.
    """
    check_rays(scene, allow_large)
    order = ghost_orders(scene) if ghosts is None else ghosts
    return summarize(scene, trace(scene, ghost_order=order, record_segments="report"))
