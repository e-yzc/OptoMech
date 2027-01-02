"""Build-time access to the offline Pyodide distribution. The browser never needs the CDN."""

import base64
import gzip
import hashlib
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[3] / ".cache/web"
VERSION = "314.0.7"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
HASHES = {
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "pyodide.asm.mjs": "f7cdc8ece80678ceb712f8e65ebe6d3a83203a180c399865f49612a051693635",
    "pyodide.asm.wasm": "cc36e3cab04fdfc9a63ff13eb52eae2b911bf46c025cc7b281f394bd3de1d5e6",
    "pyodide.mjs": "6f1d60f7bf529beb300f0f47983c921d3982363640ba20af0e38efdddbc66109",
    "python_stdlib.zip": "fa1957e5777068fc4f7437f96d860ae2fbe9c19732ba06c84e004ec16dd7dd7a",
}


def assets() -> dict[str, str]:
    CACHE.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, expected in HASHES.items():
        path = CACHE / (name + ".gz")
        if path.exists():
            compressed = path.read_bytes()
            data = gzip.decompress(compressed)
        else:
            with urllib.request.urlopen(CDN + name, timeout=120) as response:
                data = response.read()
            compressed = gzip.compress(data, compresslevel=9, mtime=0)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}. Check {path} and the runtime version.")
        if not path.exists():
            path.write_bytes(compressed)
        result[name] = base64.b64encode(compressed).decode("ascii")
    return result


def notices() -> str:
    return Path(__file__).with_name("NOTICES.txt").read_text(encoding="utf-8")
