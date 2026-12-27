"""The portable viewer must trace without the reference compiler or a writable JIT cache."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_build_id_tracks_python_native_and_dependency_changes(tmp_path):
    identify = runpy.run_path(str(ROOT / "scripts/build_portable.py"))["viewer_build_id"]
    names = ["uv.lock", "scripts/portable.py", "optomech/kernel.py", "native/physics.h", "native/module.cpp"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("old")
    before = identify(tmp_path)
    for name in names:
        path = tmp_path / name
        path.write_text("changed")
        assert identify(tmp_path) != before
        path.write_text("old")
    assert identify(tmp_path) == before


def test_builder_excludes_jit(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    namespace = runpy.run_path(str(ROOT / "scripts/build_portable.py"))
    (tmp_path / "build").mkdir()
    monkeypatch.setitem(namespace["build"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(namespace["build"].__globals__, "viewer_build_id", lambda root: "build")
    namespace["build"]()
    (cmd,) = [cmd for cmd in commands if "PyInstaller" in cmd]
    assert {"numba", "llvmlite"} <= {b for a, b in zip(cmd, cmd[1:]) if a == "--exclude-module"}
    assert "_optomech_native" in cmd


def test_viewer_kernels_without_jit():
    pytest.importorskip("_optomech_native")
    # A separate process prevents previously imported Numba modules masking a dependency.
    subprocess.run([sys.executable, "-c", """
import os, sys
sys.frozen = True
sys.modules["numba"] = sys.modules["llvmlite"] = None
os.environ["OPTOMECH_BACKEND"] = "cpp"
from optomech import load_scene, trace_report
from optomech.engine import kernels
assert kernels._convex_span.py_func is kernels._convex_span
report = trace_report(load_scene("examples/fiber_to_fiber.yaml"))
assert report["detectors"]
"""], cwd=ROOT, check=True)
