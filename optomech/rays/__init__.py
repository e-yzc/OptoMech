"""Structured geometric ray input and named, launch-aligned trace queries."""

from .bundle import RayBundle, aimed_grid, expand_sources
from .groups import FieldStats
from .queries import HitEvents, HitResult, LossEvents, PathResult, check_path, hits

__all__ = ["FieldStats", "HitEvents", "HitResult", "LossEvents", "PathResult", "RayBundle", "check_path",
           "aimed_grid", "expand_sources", "hits"]
