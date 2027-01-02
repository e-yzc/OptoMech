"""Serve immutable recorded steps and trace each bench on demand."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Protocol

from ...parts import catalog
from ...scene import SceneError
from ..bench.document_trace import StaleVersion, Traced, _trace_yaml
from ..bench.payload import _clean
from ..recording import Session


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
