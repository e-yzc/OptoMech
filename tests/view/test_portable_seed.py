"""Frozen kernel assets are compiled from a trusted example and isolated from local data."""

import runpy
import subprocess
from pathlib import Path

import pytest


def builder():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/build_portable.py"))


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
        assert cmd[2].is_file() and check and timeout
        for token, module in [(build, "optomech.engine.kernels"), (build, "other"), ("9" * 64, "optomech.wave")]:
            target = cwd / ".optomech/jit" / token / module
            target.mkdir(parents=True)
            for name in ("calc.nbi", "calc.1.nbc", "private.yaml"):
                (target / name).write_text(name)

    monkeypatch.setattr(subprocess, "run", generate)
    seed = prepare(viewer, tmp_path, build)
    assert sorted(p.relative_to(seed).as_posix() for p in seed.rglob("*") if p.is_file()) == [
        f"{build}/optomech.engine.kernels/calc.1.nbc", f"{build}/optomech.engine.kernels/calc.nbi"
    ]


def test_packaging_fails_if_no_matching_kernels(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="no compiled"):
        builder()["prepare_seed"](tmp_path / "OptoMech", tmp_path, "7" * 64)
