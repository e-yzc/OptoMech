"""The portable viewer must trace without the reference compiler or a writable JIT cache."""

import importlib.util
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_build_id_tracks_python_native_and_dependency_changes(tmp_path):
    identify = runpy.run_path(str(ROOT / "scripts/build_portable.py"))["viewer_build_id"]
    names = ["uv.lock", "scripts/portable.py", "scripts/build_portable.py", "scripts/macos.m",
             "optomech/kernel.py", "native/physics.h", "native/module.cpp"]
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


@pytest.mark.parametrize("with_cad", [True, False])
def test_builder_excludes_unused_modules(monkeypatch, tmp_path, with_cad):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    namespace = runpy.run_path(str(ROOT / "scripts/build_portable.py"))
    (tmp_path / "build").mkdir()
    monkeypatch.setitem(namespace["build"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(namespace["build"].__globals__, "viewer_build_id", lambda root: "build")
    if not with_cad:
        monkeypatch.setitem(namespace["build"].__globals__, "stage_cad", lambda _: pytest.fail("unexpected CAD setup"))
    namespace["build"](with_cad=with_cad)
    (cmd,) = [cmd for cmd in commands if "PyInstaller" in cmd]
    excluded = {b for a, b in zip(cmd, cmd[1:]) if a == "--exclude-module"}
    assert {"numba", "llvmlite", "sklearn", "ezdxf", "lib3mf", "mypy", "jedi"} <= excluded
    assert "matplotlib" not in excluded
    cad_modules = {"IPython", "build123d", "OCP", "scipy"}
    assert excluded.intersection(cad_modules) == (set() if with_cad else cad_modules)
    assert ("build123d" in [b for a, b in zip(cmd, cmd[1:]) if a == "--collect-data"]) == with_cad
    assert Path(cmd[cmd.index("--distpath") + 1]).name == ("dist" if with_cad else "optics")
    assert not {"ezdxf", "lib3mf"}.intersection(b for a, b in zip(cmd, cmd[1:]) if a.startswith("--collect-"))
    assert "_optomech_native" in cmd


def test_staged_cad_round_trips_step_without_optional_formats(tmp_path):
    namespace = runpy.run_path(str(ROOT / "scripts/build_portable.py"))
    original = Path(importlib.util.find_spec("build123d").origin)
    before = original.read_bytes()
    namespace["stage_cad"](tmp_path)
    assert original.read_bytes() == before
    subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
sys.modules["ezdxf"] = sys.modules["lib3mf"] = sys.modules["sklearn"] = None
import build123d as bd
assert Path(bd.__file__).parent == Path.cwd() / "build123d"
assert not {"Mesher", "detect_primitives", "ExportDXF", "import_dxf"}.intersection(bd.__all__)
bd.export_step(bd.Box(2, 3, 4), "box.step")
assert abs(bd.import_step("box.step").volume - 24) < 1e-8
"""], cwd=tmp_path, check=True)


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


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS app lifetime")
def test_menu_app_reuses_live_port_and_recovers_after_exit(tmp_path, monkeypatch):
    from optomech.view import macos

    path = tmp_path / "viewer.port"
    path.write_text("1234")
    opened = []
    monkeypatch.setattr(macos.webbrowser, "open_new_tab", opened.append)
    with macos.instance(path) as publish:
        publish(54321)
        for _ in range(2):
            with macos.instance(path) as duplicate:
                assert duplicate is None
        assert len(set(opened)) == 2
        assert all(url.startswith("http://localhost:54321/?tab=") for url in opened)
    with macos.instance(path) as fresh:
        assert fresh is not None
        assert not path.read_text()
