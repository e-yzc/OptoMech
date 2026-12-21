"""A local library of independent scene files, shared by all tabs of one GUI."""

from __future__ import annotations

import threading
from pathlib import Path

import yaml

from ..scene import SceneError, check_rays, scene_from_dict, set_rays
from ..scene.yaml_input import load_yaml
from .documents import _SceneDoc


class Workspace:
    def __init__(self, root: Path, rays: int | None = None, device: str = "auto", allow_large: bool = False):
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.rays, self.device, self.allow_large = rays, device, allow_large
        self.lock = threading.Lock()
        self.docs: dict[Path, _SceneDoc] = {}
        self.recent: dict[Path, None] = {}

    def _path(self, filename: str) -> Path:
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
                    files.append({"file": file.name, "modified": path.stat().st_mtime})
            except (SceneError, FileNotFoundError):
                continue
        return {"folder": str(self.root), "designs": sorted(files, key=lambda f: f["modified"], reverse=True)}

    def document(self, filename: str) -> _SceneDoc:
        path = self._path(filename)
        with self.lock:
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

    def create(self, request: dict) -> dict:
        name = request.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise SceneError("Enter a design name of up to 100 characters.")
        name = name.strip()
        path = self._path(name + ".yaml")
        if "yaml" in request:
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
        scene = scene_from_dict(data)
        if self.rays is not None:
            set_rays(scene, self.rays)
        check_rays(scene, self.allow_large)
        with self.lock:
            if any(f.stem.casefold() == name.casefold() and f.suffix.lower() in (".yaml", ".yml")
                   for f in self.root.iterdir()):
                raise SceneError("That name is already in use. Choose another name.")
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        return {"file": path.name}
