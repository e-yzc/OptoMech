"""A local library of independent scene files, shared by all tabs of one GUI."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import tempfile
import threading
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import yaml

from ..scene import SceneError, check_rays, scene_from_dict, set_rays
from ..scene.yaml_input import load_yaml
from .assets import STATIC
from .documents import _SceneDoc
from .shared import notes

# Capture the bundled viewer build once. An in-place app update can replace
# the HTML and stamp on disk while the old server is still running.
BUILD_ID = ((Path(__file__).parents[2] / "viewer-build-id").read_text(encoding="ascii").strip()
            if getattr(sys, "frozen", False) else "source")

EXAMPLES = {
    "clipped_beam": ("Beam clipping", "Find the mount and post blocking the beam."),
    "beam_expander": ("Beam expander", "Follow a folded beam to two cameras."),
    "fiber_to_fiber": ("Fibre coupling", "Inspect coupling between two single-mode fibres."),
    "michelson": ("Michelson interferometer", "Explore interference at the camera."),
    "confocal_spectrometer": ("Confocal microscope", "Follow five wavelengths through the spectrometer."),
    "cooke_triplet": ("Cooke triplet", "Compare spots at three field angles and adjust the image plane."),
}


def _lens(data: dict) -> bool:
    return data.get("kind") in ("sequential-surfaces", "lens-draft")


@lru_cache(maxsize=512)
def _preview(path: Path, version: int) -> list | None:
    """XY layout only. Don't trace or resolve parts while browsing a directory."""
    points = []
    try:
        if path.stat().st_size > 128_000:
            # Avoid parsing a large bench just to recognise a long surface table.
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream.read(128_000).splitlines():
                    if line.startswith("kind:") and _lens({"kind": line[5:].strip()}):
                        return None
            return []
        data = load_yaml(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return []
        if _lens(data):
            return None
        for key in ("sources", "elements"):
            items = data.get(key)
            if not isinstance(items, list):
                continue
            for item in items[:64]:
                if not isinstance(item, dict) or not isinstance(item.get("position"), list):
                    continue
                x, y = map(float, item["position"][:2])
                axis = item.get("axis")
                angle = (math.atan2(float(axis[1]), float(axis[0])) if isinstance(axis, list)
                         else math.radians(float(item.get("yaw_deg", 0))))
                if all(map(math.isfinite, (x, y, angle))):
                    points.append((x, y, angle, key == "sources"))
    except (OSError, ValueError, TypeError, IndexError, OverflowError, yaml.YAMLError):
        return []
    return points


def _version(path: Path) -> str:
    sidecar = notes.sidecar_path(path)
    return f"{path.stat().st_mtime_ns}:{sidecar.lstat().st_mtime_ns if sidecar.exists() else '-'}"


def _home_file() -> Path:
    return Path.home() / ".config" / "optomech" / "designs-home"


def default_workspace() -> Path:
    try:
        saved = Path(_home_file().read_text(encoding="utf-8").strip())
        if saved.is_absolute() and saved.is_dir():
            return saved
    except (OSError, UnicodeError):
        pass
    return Path.home() / "OptoMech"


class Workspace:
    def __init__(self, root: Path, rays: int | None = None, device: str = "auto", allow_large: bool = False):
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.rays, self.device, self.allow_large = rays, device, allow_large
        self.lock = threading.Lock()
        self.docs: dict[Path, _SceneDoc] = {}
        self.recent: dict[Path, None] = {}

    def set_home(self, folder: str) -> None:
        """Switch the library without moving files. Remember the folder for future launches."""
        if not isinstance(folder, str) or not folder.strip() or "\n" in folder or "\r" in folder:
            raise SceneError("Enter an absolute folder path.")
        path = Path(folder.strip()).expanduser()
        if not path.is_absolute() or not path.is_dir() or not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            raise SceneError("Choose an existing, readable and writable folder using its full path.")
        root = path.resolve()
        pref = _home_file()
        with self.lock:
            pref.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=pref.parent, delete_on_close=False) as tmp:
                tmp.write(str(root).encode())
                tmp.close()
                os.replace(tmp.name, pref)
            if self.root == root:
                return
            self.root = root
            self.docs.clear()
            self.recent.clear()

    def _path(self, filename: str) -> Path:
        if not isinstance(filename, str):
            raise SceneError("Choose a YAML scene in this workspace.")
        path = self.root / filename
        if (not filename or filename.startswith(".") or "/" in filename or "\\" in filename
                or not filename.lower().endswith((".yaml", ".yml")) or path.stem.lower().endswith(".notes")
                or path.is_symlink() or any(ord(c) < 32 for c in filename)):
            raise SceneError("Choose a YAML scene in this workspace.")
        return path

    def listing(self) -> dict:
        files = []
        for file in self.root.iterdir():
            try:
                path = self._path(file.name)
                if path.is_file():
                    stat = path.stat()
                    points = _preview(path, stat.st_mtime_ns)
                    files.append({"file": file.name, "modified": stat.st_mtime, "version": _version(path),
                                  "editor": "lens" if points is None else "bench", "points": points or []})
            except (SceneError, OSError):
                continue
        return {"folder": str(self.root), "designs": sorted(files, key=lambda f: f["modified"], reverse=True),
                "examples": [{"id": key, "title": title, "hint": hint,
                              "points": _preview(STATIC / "examples" / f"{key}.yaml", 0)}
                             for key, (title, hint) in EXAMPLES.items()]}

    def lens_document(self, request: dict, *, save: bool) -> dict:
        """Read a prescription or replace the version this tab actually opened."""
        from . import lens

        with self.lock:
            path = self._path(request["file"])
            original = path.read_bytes()
            version = hashlib.sha256(os.fsencode(path) + b"\0" + original).hexdigest()
            text = original.decode("utf-8-sig")
            data = load_yaml(text)
            if not isinstance(data, dict) or not _lens(data):
                raise SceneError("Open a lens prescription from Home.")
            if save:
                if request.get("version") != version:
                    raise SceneError("This file changed on disk. Download your edits before reopening it.")
                text = lens.export(request["p"], request.get("optimizer"))["text"]
                if len(text.encode()) > 1_000_000:
                    raise SceneError("The prescription exceeds the workspace file limit.")
                lens.load(text, 2)
                with tempfile.NamedTemporaryFile(dir=self.root, delete_on_close=False) as tmp:
                    tmp.write(text.encode())
                    tmp.close()
                    if path.is_symlink() or path.read_bytes() != original:
                        raise SceneError("The prescription changed during save.")
                    os.replace(tmp.name, path)
                return {"version": hashlib.sha256(os.fsencode(path) + b"\0" + text.encode()).hexdigest()}
        return {"version": version, "design": lens.load(text, request["preview"], restore_sampling=True)}

    def document(self, filename: str) -> _SceneDoc:
        with self.lock:
            path = self._path(filename)
            if path not in self.docs:
                if not path.is_file():
                    raise SceneError("Design not found in this workspace.")
                self.docs[path] = _SceneDoc(path, self.rays, self.device, self.allow_large)
            # Bound the number of full traces kept when a user browses a large library.
            self.recent.pop(path, None)
            self.recent[path] = None
            if len(self.recent) > 4:
                oldest = next(iter(self.recent))
                self.recent.pop(oldest)
                self.docs[oldest].release_trace()
            doc = self.docs[path]
        if doc.version is not None and doc.traced is None and not doc.body:
            doc.current()
        return doc

    def _destination(self, name: str) -> Path:
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise SceneError("Enter a design name of up to 100 characters.")
        path = self._path(name.strip() + ".yaml")
        if any(f.stem.casefold() in (path.stem.casefold(), path.stem.casefold() + ".notes")
               and f.suffix.lower() in (".yaml", ".yml") for f in self.root.iterdir()):
            raise SceneError("That name is already in use. Choose another name.")
        return path

    def manage(self, request: dict) -> dict:
        """Keep file operations separate from trace history. Preserve comments and sidecars."""
        action = request.get("action")
        if action not in ("rename", "duplicate", "delete"):
            raise SceneError("Unknown design action.")
        with self.lock:
            path = self._path(request.get("file", ""))
            sidecar = notes.sidecar_path(path)
            doc = self.docs.get(path)
            with doc.lock if doc else nullcontext(), notes._exclusive(sidecar):
                if not path.is_file() or request.get("version") != _version(path):
                    raise SceneError("This design changed. Refresh Home before trying again.")
                if sidecar.is_symlink() or (sidecar.exists() and not sidecar.is_file()):
                    raise SceneError("Cannot manage this design because its notes are not a regular file.")
                annotations = notes.read(sidecar, path.name)
                if action == "delete":
                    path.unlink()
                    sidecar.unlink(missing_ok=True)
                    result = {"deleted": path.name}
                else:
                    target = self._destination(request.get("name", ""))
                    dest_notes = notes.sidecar_path(target)
                    created = []
                    try:
                        with target.open("xb") as stream:
                            created.append(target)
                            if action == "duplicate":
                                stream.write(path.read_bytes())
                        if annotations["scene"] is not None:
                            # The notes API verifies the owner by filename on every read.
                            annotations["scene"] = target.name
                            with dest_notes.open("x", encoding="utf-8") as out:
                                created.append(dest_notes)
                                yaml.safe_dump(annotations, out, sort_keys=False, allow_unicode=True)
                        if action == "rename":
                            path.replace(target)
                            if annotations["scene"] is not None:
                                sidecar.unlink()
                    except (OSError, yaml.YAMLError):
                        if target in created and action == "rename" and not path.exists():
                            target.replace(path)
                        for dst in created:
                            dst.unlink(missing_ok=True)
                        raise
                    result = {"file": target.name}
                if action != "duplicate":
                    self.docs.pop(path, None)
                    self.recent.pop(path, None)
                return result

    def create(self, request: dict) -> dict:
        destination = self._destination(request.get("name", ""))
        name = destination.stem
        if request.get("template") == "lens":
            text = yaml.safe_dump(dict(kind="lens-draft", name=name, entrance_pupil_mm=4))
        elif request.get("template") == "example":
            key = request.get("example")
            if key not in EXAMPLES:
                raise SceneError("Choose a workspace example.")
            text = (STATIC / "examples" / f"{key}.yaml").read_text(encoding="utf-8")
        elif "yaml" in request:
            text = request["yaml"]
            if not isinstance(text, str):
                raise SceneError("Choose a YAML scene file.")
        else:
            source = {"name": "Laser", "type": "collimated", "position": [0, 0, 75], "axis": [1, 0, 0],
                      "diameter": 2, "wavelength_nm": request.get("wavelength", 633), "rays": 300}
            elements = []
            if request.get("template") == "focus":
                elements = [{"name": "L1", "part": "LA1509-A", "position": [50, 0, 75], "axis": [1, 0, 0]},
                            {"name": "Camera", "part": "CS165MU/M", "position": [150, 0, 75], "axis": [1, 0, 0]}]
            text = yaml.safe_dump({"name": name, "sources": [source], "elements": elements},
                                  sort_keys=False, default_flow_style=None, allow_unicode=True)
        try:
            data = load_yaml(text)
        except yaml.YAMLError as exc:
            raise SceneError(f"Invalid YAML: {exc}") from None
        if not isinstance(data, dict):
            raise SceneError("Expected a scene with sources and elements.")
        if _lens(data):
            from . import lens

            lens.load(text, 2)
        else:
            scene = scene_from_dict(data)
            if self.rays is not None:
                set_rays(scene, self.rays)
            check_rays(scene, self.allow_large)
        with self.lock:
            if destination.parent != self.root:
                raise SceneError("The Designs folder changed. Refresh Home before trying again.")
            path = self._destination(name)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        return {"file": path.name, "editor": "lens" if _lens(data) else "bench"}
