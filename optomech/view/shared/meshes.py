"""Optional CAD boundary for the viewer. Only encoded triangles stay in memory."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

from ...parts import catalog, vendor
from ...scene import SceneError


class MeshStore:
    """Bound the per-workspace cache and serialize calls into OpenCascade."""

    def __init__(self, limit: int = 32 * 1024**2):
        self.limit = limit
        self.size = 0
        self.cache: OrderedDict[tuple, bytes] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, part: str, *, measured: bool) -> bytes:
        try:
            record = catalog.load_part(part)
            # Include the drawing datum, modeled dimensions and the actual STEP revision.
            path = vendor.step_path(record) if measured else None
            stamp = (path, path.stat().st_mtime_ns) if path and path.is_file() else None
            key = measured, json.dumps(record, default=str), stamp
            with self.lock:
                if key in self.cache:
                    self.cache.move_to_end(key)
                    return self.cache[key]
                from ...mechanics import cad

                if measured:
                    mesh = cad.vendor_mesh(part)
                else:
                    mesh = cad.mesh(cad.model_body(record, table_holes=False), 0.04)
                data = json.dumps(mesh, separators=(",", ":")).encode()
                if len(data) <= self.limit:
                    while self.size + len(data) > self.limit:
                        self.size -= len(self.cache.popitem(last=False)[1])
                    self.cache[key] = data
                    self.size += len(data)
                return data
        except (catalog.CatalogError, RuntimeError, OSError, ImportError, ValueError) as exc:
            if measured:
                return json.dumps({"error": str(exc)}).encode()
            raise SceneError(f"Model unavailable: {exc}") from None
