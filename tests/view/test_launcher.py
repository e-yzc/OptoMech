"""Exercise the launcher without installing dependencies or opening a browser."""

import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "Launch_OptoMech.py"


def test_portable_launcher(tmp_path, monkeypatch):
    archive = tmp_path / "Portable workspace.pyz"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("shutil.which", lambda *a, **kw: "/tools/uv")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "unrelated")
    calls = []

    def launch(cmd, env):
        assert "UV_PROJECT_ENVIRONMENT" not in env
        assert cmd[:3] == ["/tools/uv", "run", "--project"]
        assert cmd[4:] == ["--frozen", "--no-dev", "--extra", "cad", "optomech", "gui", "--port", "0"]
        calls.append(Path(cmd[3]))
        return 0

    monkeypatch.setattr(subprocess, "call", launch)
    monkeypatch.setattr(sys, "argv", [str(archive), "--port", "0"])
    for version in ("one", "one", "two"):
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.write(LAUNCHER, "__main__.py")
            bundle.writestr("project/uv.lock", version)
        runpy.run_path(str(archive), run_name="__main__")
        assert (calls[-1] / "uv.lock").read_text() == version
    assert calls[0] == calls[1] != calls[2]
    assert (calls[0] / "uv.lock").read_text() == "one"


def test_checkout_launcher(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda *a, **kw: "/tools/uv")
    monkeypatch.setattr(sys, "argv", [str(LAUNCHER)])
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda cmd, env: calls.append(cmd))
    runpy.run_path(str(LAUNCHER), run_name="__main__")
    assert calls == [["/tools/uv", "run", "--project", str(ROOT), "--frozen", "optomech", "gui"]]
