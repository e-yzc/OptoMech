"""Trace and cache the bench shown for a scene file or a recorded tool call."""

from __future__ import annotations

import copy
import hashlib
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

from ..engine.trace import TraceResult, ghost_orders, trace
from ..parts import catalog
from ..scene import Scene, SceneError, check_rays, scene_from_dict, set_rays
from ..scene.yaml_input import load_yaml
from . import notes
from .payload import _clean, _source_of, build_payload, ray_point
from .recording import Session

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


class Traced:
    """One scene as shown: the scene, its trace, its payload, and the beam images drawn of it."""

    def __init__(self, scene: Scene, res: TraceResult, raw: dict | None):
        self.scene, self.res = scene, res
        self.payload = build_payload(scene, res, raw=raw)
        self.frames = notes.element_frames(scene)
        self.beams: dict[str, bytes] = {}
        self._launches: _Launches | None = None

    @property
    def launches(self) -> _Launches:
        if self._launches is None:
            self._launches = _Launches(self.res)
        return self._launches

    def beam_png(self, detector: str) -> bytes:
        """The `beam` command's image of the traced field at a detector, drawn once."""
        if detector not in self.beams:
            from .render import beam_hits, render_beam

            hits = beam_hits(self.scene, self.res, detector)
            with tempfile.TemporaryDirectory() as tmp:
                path = render_beam(self.scene, hits, detector, Path(tmp) / "beam.png")
                self.beams[detector] = Path(path).read_bytes()
        return self.beams[detector]

    def placed(self, all_notes: list[dict]) -> list[dict]:
        return notes.place(all_notes, self.frames, lambda i, b, t, branch: ray_point(self.res, i, b, t, branch, self.scene),
                           match_ray=lambda launch, i: self.launches.match(launch, i))


def trace_document(data: dict, rays: int | None, device: str, allow_large: bool = False) -> Traced:
    scene = scene_from_dict(copy.deepcopy(data))
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return Traced(scene, trace(scene, device=device, ghost_order=ghost_orders(scene)), data)


def _trace_yaml(text: str, label: str, mapping_error: str, rays: int | None, device: str,
                allow_large: bool = False) -> Traced:
    try:
        data = load_yaml(text)
    except yaml.YAMLError as e:
        raise SceneError(f"{label} is not valid YAML: {e}") from None
    if not isinstance(data, dict):
        raise SceneError(mapping_error)
    return trace_document(data, rays, device, allow_large)


class _SceneDoc:
    """A scene file, traced again whenever it is saved. A version that cannot be traced keeps the last good trace
    (the page keeps showing it), so `traced` and `traced_version` always name the same bench."""

    kind = "scene"

    def __init__(self, scene_path: Path, rays: int | None, device: str, allow_large: bool = False):
        self.path, self.rays, self.device, self.allow_large = scene_path, rays, device, allow_large
        self.lock = threading.Lock()
        self.version: str | None = None
        self.body: dict = {}
        self.traced: Traced | None = None
        self.traced_version: str | None = None  # the version `traced` was traced from
        self.notes_path = notes.sidecar_path(scene_path)

    def current(self, step: int | None = None, have: str | None = None) -> dict:
        with self.lock:
            try:
                version = str(self.path.stat().st_mtime_ns)
            except FileNotFoundError:
                return {"version": "missing", "error": f"scene file not found: {self.path}"}
            if version != self.version:
                self.version = version
                try:
                    traced = _trace_yaml(
                        self.path.read_text(encoding="utf-8"), str(self.path),
                        "scene file must be a mapping with 'sources' and 'elements'", self.rays, self.device,
                        self.allow_large,
                    )
                    self.traced, self.traced_version = traced, version
                    self.body = traced.payload
                except (SceneError, catalog.CatalogError, RuntimeError) as e:
                    self.body = {"error": str(e)}
                except (OSError, UnicodeDecodeError) as e:
                    self.body = {"error": f"cannot read the scene file {self.path}: {e}"}
                except Exception as e:  # a fault of the engine, not of the scene
                    # Shown on the page all the same, so that the page never keeps the scene before this edit as if
                    # it were this one; the traceback goes to the terminal that runs the viewer.
                    traceback.print_exc(file=sys.stderr)
                    self.body = {"error": f"the engine failed on this version of the scene ({type(e).__name__}: {e}); "
                                          "this is a fault in OptoMech, not a mistake in the scene: please report "
                                          "it with the scene file"}
            return {"version": version, "mode": "scene", "file": self.path.name, **self.body}

    def check(self, step: int | None, version: str | None) -> None:
        """Raise StaleVersion unless `version` (the one a page draws; None: not pinned) is the version traced here.
        The file is not read again: a page answered from the trace it shows is never answered from a newer file."""
        with self.lock:
            self._verify(version)

    def _verify(self, version: str | None) -> None:  # with the lock held
        if version is not None and version != self.traced_version:
            raise StaleVersion(f"the scene changed: the page shows version {version} of {self.path.name}, the viewer "
                               f"has traced {self.traced_version or 'no version'} since; load the scene again")

    def traced_at(self, step: int | None = None, version: str | None = None) -> Traced:
        """The trace shown: of exactly `version` where it is given (else StaleVersion), else of the file as it is
        now (the last good trace where that version could not be traced)."""
        if version is None:
            self.current()
        with self.lock:
            self._verify(version)
            traced = self.traced
        if traced is None:
            raise SceneError("the scene has not been traced: fix the error the page shows")
        return traced


class StepSequence(Protocol):
    @property
    def count(self) -> int: ...


class ReplayDoc[Replay: StepSequence]:
    """Base for document providers serving cached, traced steps to the viewer."""

    kind: str

    def __init__(self, folder: Path, rays: int | None, device: str, replay: Replay, notes_path: Path):
        self.folder, self.rays, self.device = folder, rays, device
        self.replay: Replay = replay
        self.lock = threading.Lock()
        self.cache: dict[int, Traced | str] = {}
        self.notes_path = notes_path
        self.metadata = folder / f"{self.kind}.json"
        self.mtime = self.metadata.stat().st_mtime_ns
        # A version from earlier in this run is valid while its step still displays the same bench.
        self.epoch = self.mtime
        self._timeline = 0  # a late call can change the panel without changing the bench

    def _step(self, step: int | None) -> int:
        count = self.replay.count
        return count if step is None else max(0, min(int(step), count))

    def _refresh(self) -> None:
        try:
            mtime = self.metadata.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if mtime != self.mtime:
            self.mtime = mtime
            self._reload()

    def _reload(self) -> None:
        raise NotImplementedError

    def _version_key(self, k: int) -> str:
        """Identify the requested step and the bench to display in _current."""
        return str(k)

    def _verify(self, k: int, version: str | None) -> None:  # with the lock held, after _refresh
        """Raise StaleVersion unless `version` (the one a page draws; None: not pinned) is of step k of this run."""
        key = self._version_key(k)
        if version is not None:
            stamp, _, shown = version.partition("-")
            m, _, timeline = stamp.partition(":")
            if not (m.isdigit() and timeline.isdigit() and self.epoch <= int(m) <= self.mtime and shown == key):
                raise StaleVersion(f"the {self.kind} changed: the page shows version {version}, not step {k} of the "
                                   f"{self.kind} in {self.folder.name} now; load the step again")

    def check(self, step: int | None, version: str | None) -> None:
        with self.lock:
            self._refresh()
            self._verify(self._step(step), version)

    def _current(self, step: int) -> dict:
        raise NotImplementedError

    def current(self, step: int | None = None, have: str | None = None) -> dict:
        """The step shown, or only {'version', 'unchanged'} where `have` (the version the page holds) is still it: an
        idle page's poll checks only file and directory stamps."""
        with self.lock:
            self._refresh()
            k = self._step(step)
            key = self._version_key(k)
            version = f"{self.mtime}:{self._timeline}-{key}"
            if have == version:
                return {"version": version, "unchanged": True}
            return {"version": version, "bench_version": key, "mode": self.kind, **self._current(k)}


class _SessionDoc(ReplayDoc[Session]):
    """A recorded agent session (optomech.view.recording): step k shows the bench as it stood after the k-th tool
    call, traced when first shown and kept per bench (calls that change nothing share one trace)."""

    kind = "session"

    def __init__(self, folder: Path, rays: int | None, device: str, allow_large: bool = False):
        super().__init__(folder, rays, device, Session(folder), folder / "session.notes.yaml")
        self.allow_large = allow_large
        self._shown: dict[int, int | None] = {}
        self._digests: dict[int, str] = {}

    def _reload(self) -> None:
        run = self.replay.identity, self.replay.meta.get("started")
        self.replay.refresh()
        self._shown.clear()
        if (self.replay.identity, self.replay.meta.get("started")) != run:
            self.cache.clear()
            self._digests.clear()
            self.epoch = self.mtime

    def _version_key(self, k: int) -> str:
        # The recorder publishes whole files by rename. A late step can replace a fallback without a
        # session.json edit. Resolve once per request so verification and inspection use the same trace.
        try:
            stamp = (self.folder / "steps").stat().st_mtime_ns
        except FileNotFoundError:
            stamp = 0
        if stamp != self._timeline:
            self._shown.clear()
            self._timeline = stamp
        if k not in self._shown:
            got = self.replay.bench_at(k)
            if got is None:
                self._shown[k] = None
            else:
                j, text = got
                digest = hashlib.sha256(text.encode()).hexdigest()
                if digest != self._digests.get(j):
                    try:
                        self.cache[j] = _trace_yaml(text, f"the scene of step {j}",
                                                    "this step needs a mapping with 'sources' and 'elements'",
                                                    self.rays, self.device, self.allow_large)
                    except (SceneError, catalog.CatalogError, RuntimeError) as e:
                        self.cache[j] = str(e)
                    self._digests[j] = digest
                self._shown[k] = j
        bench = self._shown[k]
        key = "none" if bench is None else f"{bench}-{self._digests[bench]}"
        return f"{self.replay.identity}-{k}-{key}"

    def _current(self, k: int) -> dict:
        shown = self.replay.step(k) or {"k": k}
        call = {key: shown.get(key) for key in ("say", "tool", "ok", "error", "at")}
        args = dict(shown.get("args") or {})
        if isinstance(args.get("scene_yaml"), str):
            args["scene_yaml"] = f"(the scene: {len(args['scene_yaml'].splitlines())} lines, drawn on the bench)"
        result = shown.get("result")
        if isinstance(result, dict) and isinstance(result.get("scene_yaml"), str):
            result = {**result, "scene_yaml": "(the solved scene, drawn on the bench)"}
        bench = self._shown[k]
        got = None if bench is None else self.cache[bench]
        body = ({"error": "no bench yet: the agent has not written a scene by this step"} if got is None
                else {"error": got} if isinstance(got, str) else got.payload)
        session = {**self.replay.summary(), "step": k, "call": call, "args": args, "result": result,
                   "bench_step": bench}
        return {"file": self.folder.name, **body, "session": _clean(session)}

    def traced_at(self, step: int | None = None, version: str | None = None) -> Traced:
        """The bench of a step, traced; where `version` is given, only if it is still that step's (else StaleVersion)."""
        with self.lock:
            self._refresh()
            k = self._step(step)
            self._verify(k, version)
            bench = self._shown[k]
            got = None if bench is None else self.cache[bench]
        if not isinstance(got, Traced):
            raise SceneError(f"step {step} has no bench that could be traced")
        return got
