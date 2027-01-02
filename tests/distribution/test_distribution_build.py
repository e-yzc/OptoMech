"""The unified entry point delegates to exactly the requested packager."""

import runpy
import subprocess
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = runpy.run_path(str(ROOT / "build_dist.py"))
TARGETS = {
    "desktop": ("scripts/packaging/desktop/build_portable.py",),
    "desktop-lite": ("scripts/packaging/desktop/build_portable.py", "--without-cad"),
    "html": ("scripts/packaging/web/build.py",),
    "html-lite": ("scripts/packaging/web/build_inspector.py",),
    "cli": ("scripts/packaging/cli/build_cli.py",),
    "cli-tools": ("scripts/packaging/cli/build_cli.py", "--with-tools"),
    "cli-cad": ("scripts/packaging/cli/build_cli.py", "--with-cad"),
}


def test_checkout_does_not_shadow_wheel_frontend():
    # cibuildwheel runs python -m build with the checkout first on sys.path.
    spec = PathFinder.find_spec("build", [str(ROOT)])
    assert spec is None or spec.loader is None  # An ignored build/ directory is fine.


@pytest.mark.parametrize("target", [*TARGETS, "all"])
def test_build_only_selected_editions(target, monkeypatch, tmp_path):
    commands = []

    def run(cmd, cwd, env):
        assert cwd == ROOT
        assert "VIRTUAL_ENV" not in env
        assert cmd[:2] == ["uv", "run"]
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("shutil.which", lambda name: "/sdk/emcmake" if target in ("all", "html-lite") else None)
    assert BUILD["main"]([target]) == 0
    expected = list(TARGETS) if target == "all" else [target]
    assert len(commands) == len(expected)
    for name, command in zip(expected, commands, strict=True):
        suffix = TARGETS[name]
        assert tuple(command[-len(suffix):]) == suffix
        if name.startswith("cli") or name == "html-lite":
            assert command[2:] == list(suffix)
        if name == "desktop-lite":
            assert "--no-dev" in command


def test_preview_and_invalid_target_cannot_build(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected build"))
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert BUILD["main"](["all", "--dry-run"]) == 0
    assert capsys.readouterr().out.count("uv run ") == len(TARGETS)
    for args in ([], ["invalid"], ["cli", "html"], ["html-lite"]):
        with pytest.raises(SystemExit) as error:
            BUILD["main"](args)
        assert error.value.code == 2


def test_all_stops_on_first_failure(monkeypatch):
    commands = []

    def fail(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 17)

    monkeypatch.setattr("shutil.which", lambda name: "/sdk/emcmake")
    monkeypatch.setattr(subprocess, "run", fail)
    assert BUILD["main"](["all"]) == 17
    assert len(commands) == 1
