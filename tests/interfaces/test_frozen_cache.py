"""The packaged viewer can reuse trusted kernels without relying on its working directory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_frozen_numba_cache(tmp_path):
    bundle = tmp_path / "Frameworks"
    bundle.mkdir()
    resources = tmp_path / "Resources" if sys.platform == "darwin" else bundle
    stamp = "a" * 64
    token = bundle / "kernel-build-id"
    token.write_text(stamp)
    # A fresh interpreter for each launch. Exercise Numba itself with a synthetic
    # frozen filename, in a folder with no sources or writable bundle required.
    script = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import kernel_cache
sys.frozen = True
sys._MEIPASS = sys.argv[2]
kernel_cache.configure(Path(sys.argv[3]))
import numba
from optomech.engine import kernels
def cube(x):
    return x*x*x
cube.__module__ = kernels.__name__
fn = numba.njit(cache=True)(cube)
assert fn(5) == 125
print('hits:',sum(fn.stats.cache_hits.values()))
"""

    def run(directory, cache):
        directory.mkdir()
        p = subprocess.run([sys.executable, "-c", script, str(SCRIPTS), str(bundle), str(cache)],
                           check=True, cwd=directory, capture_output=True, text=True)
        return p.stdout

    original = tmp_path / "original"
    assert "hits: 0" in run(tmp_path / "cwd1", original)
    assert "hits: 1" in run(tmp_path / "cwd2", original)
    seed = resources / "kernel-seed" / stamp
    shutil.copytree(original / stamp, seed)
    # Unknown files in the seed directory must never be copied.
    (seed / "optomech.engine.kernels" / "stray.py").touch()
    fresh = tmp_path / "fresh"
    assert "hits: 1" in run(tmp_path / "cwd3", fresh)
    assert not list(fresh.rglob("stray.py"))
    if os.name != "nt":
        assert fresh.stat().st_mode & 0o077 == 0
    token.write_text("b" * 64)
    assert "hits: 0" in run(tmp_path / "cwd4", fresh)
