"""Packaging and launch checks for the portable viewer."""

import importlib.util
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def builder(monkeypatch):
    # Match script execution even when running only the viewer tests.
    monkeypatch.syspath_prepend(str(ROOT / "scripts/packaging/desktop"))
    return runpy.run_path(str(ROOT / "scripts/packaging/desktop/build_portable.py"))


def test_build_id_tracks_python_native_and_dependency_changes(tmp_path, builder):
    identify = builder["viewer_build_id"]
    names = ["uv.lock", "scripts/packaging/desktop/portable.py", "scripts/packaging/desktop/build_portable.py", "scripts/packaging/desktop/macos.m",
             "optomech/kernel.py", "native/core/physics.h", "native/bindings/module.cpp", "scripts/packaging/desktop/platform/Viewer.cs",
             "optomech/view/static/inline/viewport.js"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old")
    before = identify(tmp_path)
    for name in names:
        path = tmp_path / name
        path.write_text("changed")
        assert identify(tmp_path) != before
        path.write_text("old")
    assert identify(tmp_path) == before


@pytest.mark.parametrize("with_cad", [True, False])
def test_builder_excludes_unused_modules(monkeypatch, tmp_path, with_cad, builder):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    (tmp_path / "build").mkdir()
    monkeypatch.setitem(builder["build"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(builder["build"].__globals__, "viewer_build_id", lambda root: "build")
    monkeypatch.setitem(builder["build"].__globals__, "stage_windows", lambda _: tmp_path)
    if not with_cad:
        monkeypatch.setitem(builder["build"].__globals__, "stage_cad", lambda _: pytest.fail("unexpected CAD setup"))
    builder["build"](with_cad=with_cad)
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


def test_staged_cad_round_trips_step_without_optional_formats(tmp_path, builder):
    original = Path(importlib.util.find_spec("build123d").origin)
    before = original.read_bytes()
    builder["stage_cad"](tmp_path)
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


def test_frozen_viewer_traces_without_optional_compilers():
    subprocess.run([sys.executable, "-c", """
import sys
sys.frozen = True
sys.modules["numba"] = sys.modules["llvmlite"] = None
from optomech import load_scene, trace_report
report = trace_report(load_scene("examples/fiber_to_fiber.yaml"))
assert report["detectors"]["fiber_out"]["wave"]["coupling"] > 0
"""], cwd=ROOT, check=True)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS app lifetime")
def test_menu_app_reuses_live_port_and_recovers_after_exit(tmp_path, monkeypatch):
    from optomech.view.desktop import macos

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


@pytest.mark.parametrize(("frozen", "option", "desktop", "open_browser"), [
    (True, [], True, True),
    (True, ["--browser"], False, True),
    (True, ["--no-browser"], False, False),
    (False, [], False, True),
])
def test_workspace_launch_mode(monkeypatch, tmp_path, frozen, option, desktop, open_browser):
    from optomech.cli import main
    from optomech.view import server

    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "argv", ["OptoMech", "--port", "0"])
    calls = []
    monkeypatch.setattr(server, "serve", lambda scene, **kwargs: calls.append(kwargs))
    assert main(["gui", "--port", "0", "--workspace", str(tmp_path), *option]) == 0
    assert calls[0]["desktop"] is desktop
    assert calls[0]["open_browser"] is open_browser


@pytest.mark.parametrize("exit_code", [None, 0, 1])
def test_desktop_window_lifetime(monkeypatch, exit_code):
    import threading
    from unittest.mock import Mock

    from optomech.view import desktop

    address = "http://localhost:1234"
    server = Mock()
    done = threading.Event()
    server.serve_forever.side_effect = lambda: done.wait(5)
    server.shutdown.side_effect = done.set
    browser = Mock(side_effect=lambda url: done.set())
    monkeypatch.setattr(desktop.webbrowser, "open", browser)
    window = Mock()
    window.wait.return_value = exit_code
    monkeypatch.setattr(desktop, "_window", Mock(return_value=window, side_effect=OSError if exit_code is None else None))
    desktop.run(server, address)
    server.serve_forever.assert_called_once()
    if exit_code == 0:
        server.shutdown.assert_called_once()
        browser.assert_not_called()
    else:
        browser.assert_called_once_with(address)
        server.shutdown.assert_not_called()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS app lifetime")
def test_desktop_reopen_and_silent_duplicate(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from optomech.view.desktop import macos

    library = Mock()
    monkeypatch.setattr(macos, "_library", lambda: library)
    monkeypatch.setattr(macos.webbrowser, "open_new_tab", lambda url: pytest.fail(url))
    path = tmp_path / "desktop.port"
    with macos.instance(path, native=True) as publish:
        publish(5555)
        for silent in (True, False):
            with macos.instance(path, native=True, silent=silent) as duplicate:
                assert duplicate is None
    library.reopen_viewer.assert_called_once_with(5555)
