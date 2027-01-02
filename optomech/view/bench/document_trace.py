"""Build and trace a scene version, retaining launch identities for notes."""

from __future__ import annotations

import copy
import tempfile
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from ...engine.trace import TraceResult, ghost_orders, trace
from ...scene import Scene, SceneError, check_rays, scene_from_dict, set_rays
from ...scene.derive import Nominal, _same
from ...scene.yaml_input import load_yaml
from ..shared import notes
from .editing import can_patch_data
from .payload import _clean, _source_of, build_payload, ray_point

# How far apart two launches are: the distance of their start points plus this lever (mm) times the distance of their
# unit directions, so a point source's rays (one start, many directions) are told apart as well as a collimated one's.
_LAUNCH_LEVER_MM = 100.0


class _Launches:
    """Each traced ray's launch: its first segment's start point and direction, wavelength and source. A note pinned
    to a ray keeps its launch, so it finds the same ray again once the ray ids move (a source's `rays` changed)."""

    def __init__(self, res: TraceResult):
        first = np.nonzero(res.seg_bounce == 0)[0]
        ids, at = np.unique(res.seg_ray[first], return_index=True)  # the first bounce-0 segment of each ray
        rows = first[at]
        d = res.seg_end[rows] - res.seg_start[rows]
        n = np.linalg.norm(d, axis=1, keepdims=True)
        self.ids, self.point, self.wavelength = ids, res.seg_start[rows], res.seg_wavelength_nm[rows]
        self.dir = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
        firsts, names = _source_of(res)
        self.source = [names[int(np.searchsorted(firsts, r, side="right")) - 1] if firsts.size else None
                       for r in ids.tolist()]

    def of(self, ray_id: int) -> dict | None:
        """The launch of a ray, as a note's anchor keeps it; None for a ray with no recorded first segment."""
        k = int(np.searchsorted(self.ids, ray_id))
        if k >= self.ids.size or self.ids[k] != ray_id:
            return None
        # These numbers identify the launch, even for two rays just straddling an edge. Round only for display.
        return {"source": self.source[k], "point_mm": self.point[k].tolist(),
                "dir": self.dir[k].tolist(), "wavelength_nm": float(self.wavelength[k])}

    def match(self, launch: dict, ray_id: int | None = None) -> tuple[int, float] | None:
        """The ray launched nearest to `launch` (of its source and wavelength), and how far off (mm, with the
        direction weighed by _LAUNCH_LEVER_MM); `ray_id` wins a tie. None when no ray of that source and wavelength
        was traced."""
        ok = np.abs(self.wavelength - float(launch.get("wavelength_nm", np.nan))) < 1e-6
        if launch.get("source") is not None:
            ok &= np.array([s == launch["source"] for s in self.source], dtype=bool)
        if not ok.any():
            return None
        cost = (np.linalg.norm(self.point - np.asarray(launch["point_mm"], dtype=float), axis=1)
                + _LAUNCH_LEVER_MM * np.linalg.norm(self.dir - np.asarray(launch["dir"], dtype=float), axis=1))
        cost[~ok] = np.inf
        best = int(np.argmin(cost))
        k = int(np.searchsorted(self.ids, ray_id)) if ray_id is not None else -1
        if 0 <= k < self.ids.size and self.ids[k] == ray_id and cost[k] == cost[best]:
            best = k
        return int(self.ids[best]), float(cost[best])


class StaleVersion(SceneError):
    """A request made for a version of the scene (or of a step) that is no longer the one traced here: the page that
    sent it shows an older bench and must load the scene again before it asks about rays, ghosts, beams or notes."""


def _drawing_order(scene: Scene, show: bool | None) -> int:
    """Follow the scene unless the viewer explicitly requests or hides the ghost layer."""
    if show is None:
        return ghost_orders(scene)
    return (ghost_orders(scene) or 2) if show else 0


class Traced:
    """One scene as shown: the scene, its trace, its payload, and the beam images drawn of it."""

    def __init__(self, scene: Scene, res: TraceResult, raw: dict | None, *, defer_collisions: bool = False):
        self.scene, self.res = scene, res
        self.draft_base: dict | None = None
        self.payload = build_payload(scene, res, raw=raw, defer_collisions=defer_collisions)
        if raw and "optimize" in raw:
            self.payload["optimization"] = _clean(raw["optimize"])
        if raw and ("thermal" in raw or "tolerancing" in raw):
            self.payload["benchStudies"] = {"thermal": "thermal" in raw, "saved": "tolerancing" in raw}
        self.frames = notes.element_frames(scene)
        self.beams: dict[str, bytes] = {}
        self.measurements: dict[str, tuple[tuple, dict]] = {}
        self._launches: _Launches | None = None

    @cached_property
    def ghost_drawing(self) -> TraceResult:
        """Keep only the extra drawing segments for this version, leaving the report and scene untouched."""
        if self.res.ghost_order:
            return self.res
        reflected = trace(self.scene, device=self.res.device, ghost_order=_drawing_order(self.scene, True))
        return replace(self.res, ghost_order=reflected.ghost_order, ghost_segments=reflected.ghost_segments)

    @cached_property
    def draft_nominal(self) -> Nominal:
        """Keep reusable geometry and packing private to this saved version, without viewer ray overrides."""
        assert self.draft_base is not None
        return Nominal(self.draft_base)

    @property
    def launches(self) -> _Launches:
        if self._launches is None:
            self._launches = _Launches(self.res)
        return self._launches

    def beam_png(self, detector: str) -> bytes:
        """The `beam` command's image of the traced field at a detector, drawn once."""
        if detector not in self.beams:
            from ..shared.render import beam_hits, render_beam

            hits = beam_hits(self.scene, self.res, detector)
            with tempfile.TemporaryDirectory() as tmp:
                path = render_beam(self.scene, hits, detector, Path(tmp) / "beam.png", result=self.res)
                self.beams[detector] = Path(path).read_bytes()
        return self.beams[detector]

    def placed(self, all_notes: list[dict]) -> list[dict]:
        return notes.place(all_notes, self.frames, lambda i, b, t, branch: ray_point(self.res, i, b, t, branch, self.scene),
                           match_ray=lambda launch, i: self.launches.match(launch, i))


def _build_scene(data: dict, rays: int | None, allow_large: bool, *, nominal: Nominal | None = None) -> Scene:
    scene = scene_from_dict(data) if nominal is None else nominal.copy(data)
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return scene


def trace_document(data: dict, rays: int | None, device: str, allow_large: bool = False, *,
                   defer_collisions: bool = False) -> Traced:
    scene = _build_scene(copy.deepcopy(data), rays, allow_large)
    return Traced(scene, trace(scene, device=device, ghost_order=ghost_orders(scene)), data,
                  defer_collisions=defer_collisions)


def _trace_yaml(text: str, label: str, mapping_error: str, rays: int | None, device: str,
                allow_large: bool = False, *, drawing: _Drawing | None = None, defer_collisions: bool = False) -> Traced:
    try:
        data = load_yaml(text)
    except yaml.YAMLError as e:
        raise SceneError(f"{label} is not valid YAML: {e}") from None
    if not isinstance(data, dict):
        raise SceneError(mapping_error)
    # Validate the actual serialized candidate and rebuild all mechanics and reports.
    # A sampled drawing or a draft without requested reflections cannot supply a save.
    if (drawing is not None and drawing.rays == rays and drawing.device == device
            and drawing.preview.res.ghost_order == ghost_orders(drawing.preview.scene)
            and _same(data, drawing.data)):
        scene = _build_scene(copy.deepcopy(data), rays, allow_large)
        traced = Traced(scene, drawing.preview.res, data, defer_collisions=defer_collisions)
    else:
        traced = trace_document(data, rays, device, allow_large, defer_collisions=defer_collisions)
    if can_patch_data(text):
        traced.draft_base = data
    return traced


@dataclass
class Preview:
    scene: Scene
    res: TraceResult
    mount_updates: dict | None = None
    measurements: dict[str, tuple[tuple, dict]] = field(default_factory=dict)
    field_ray_limit: int | None = None


class _Drawing(NamedTuple):
    key: str
    ghosts: bool | None
    preview: Preview
    data: dict
    rays: int | None
    device: str
