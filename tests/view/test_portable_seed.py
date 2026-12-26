"""Frozen kernel assets are compiled from a trusted example and isolated from local data."""

import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


def builder():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/build_portable.py"))


def test_frozen_build_traces_entire_gallery(tmp_path, monkeypatch):
    from optomech.view import documents, workspace

    fringe = tmp_path / "michelson_fringes.yaml"
    doc = Mock()
    doc.return_value.current.return_value = {}
    monkeypatch.setattr(documents, "_SceneDoc", doc)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "kernel_cache", Mock())
    monkeypatch.setattr(sys, "argv", ["viewer", "--prepare-kernels", str(fringe)])
    monkeypatch.setattr(sys, "stderr", Mock())
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/portable.py"))["start"]()
    expected = {workspace.STATIC / "examples" / f"{key}.yaml" for key in workspace.EXAMPLES}
    assert {call.args[0] for call in doc.call_args_list} == {fringe, *expected}
    assert doc.return_value.current.call_count == len(expected) + 1


def test_kernel_build_id_tracks_engine_and_dependency_changes(tmp_path):
    identify = builder()["kernel_build_id"]
    for directory in ["first", "second"]:
        root = tmp_path / directory
        (root / "scripts").mkdir(parents=True)
        (root / "optomech").mkdir()
        for name in ["uv.lock", "scripts/portable.py", "scripts/kernel_cache.py", "optomech/kernel.py"]:
            (root / name).write_text("old")
    before = identify(tmp_path / "first")
    (root / "optomech/ui.js").write_text("changed")
    assert identify(root) == before
    for name in ["optomech/kernel.py", "uv.lock", "scripts/kernel_cache.py", "scripts/portable.py"]:
        (root / name).write_text("changed")
        assert identify(root) != before
        (root / name).write_text("old")


def test_seed_only_contains_cache_from_isolated_frozen_runtime(tmp_path, monkeypatch):
    prepare = builder()["prepare_seed"]
    build = "8" * 64
    monkeypatch.setenv("NUMBA_CACHE_DIR", "/unrelated")
    monkeypatch.setenv("OPTOMECH_UPDATE_KEY", "unrelated")
    viewer = tmp_path / "OptoMech"

    def generate(cmd, *, cwd, env, check, timeout):
        assert cmd == [viewer, "--prepare-kernels", cwd / "michelson_fringes.yaml"]
        assert cwd == tmp_path / "home" == Path(env["HOME"]) == Path(env["USERPROFILE"])
        assert "NUMBA_CACHE_DIR" not in env and "OPTOMECH_UPDATE_KEY" not in env
        assert env["OPTOMECH_BACKEND"] == "numba"
        assert cmd[2].is_file() and check and timeout
        for token, module in [(build, "optomech.engine.kernels"), (build, "optomech.wave.field"),
                              (build, "other"), ("9" * 64, "optomech.wave")]:
            target = cwd / ".optomech/jit" / token / module
            target.mkdir(parents=True)
            for name in ("calc.nbi", "calc.1.nbc", "private.yaml"):
                (target / name).write_text(name)

    monkeypatch.setattr(subprocess, "run", generate)
    seed = prepare(viewer, tmp_path, build)
    assert sorted(p.relative_to(seed).as_posix() for p in seed.rglob("*") if p.is_file()) == [
        f"{build}/optomech.engine.kernels/calc.1.nbc", f"{build}/optomech.engine.kernels/calc.nbi",
        f"{build}/optomech.wave.field/calc.1.nbc", f"{build}/optomech.wave.field/calc.nbi",
    ]


def test_packaging_rejects_trace_only_seed(tmp_path, monkeypatch):
    build = "7" * 64

    def generate(cmd, *, cwd, **kwargs):
        target = cwd / ".optomech/jit" / build / "optomech.engine.kernels"
        target.mkdir(parents=True)
        (target / "nearest.1.nbc").touch()

    monkeypatch.setattr(subprocess, "run", generate)
    with pytest.raises(RuntimeError, match="wave field kernel"):
        builder()["prepare_seed"](tmp_path / "OptoMech", tmp_path, build)


def test_packaging_fails_if_no_matching_kernels(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="no compiled"):
        builder()["prepare_seed"](tmp_path / "OptoMech", tmp_path, "7" * 64)
