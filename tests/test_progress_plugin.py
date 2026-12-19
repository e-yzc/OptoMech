"""The progress file of tests/conftest.py: a write never fails a run, even when the file cannot be replaced."""

import json
import os

from conftest import _Progress


class _Cache:
    def get(self, key, default):
        return default

    def mkdir(self, name):
        raise AssertionError("OPTOMECH_TEST_PROGRESS is set; the cache must not be asked for a folder")


class _Config:
    cache = _Cache()


def _progress(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTOMECH_TEST_PROGRESS", str(tmp_path / "progress.json"))
    p = _Progress(_Config())
    p.items = ["a", "b"]
    return p


def test_under_xdist_the_total_comes_from_the_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTOMECH_TEST_PROGRESS", str(tmp_path / "progress.json"))
    p = _Progress(_Config())  # the controller: it collected nothing
    p.pytest_xdist_node_collection_finished(None, ["a", "b", "c"])
    p.pytest_xdist_node_collection_finished(None, ["a", "b", "c"])  # every worker reports the same tests
    assert json.loads(p.path.read_text())["total"] == 3


def test_write_survives_a_locked_target(tmp_path, monkeypatch):
    p = _progress(tmp_path, monkeypatch)
    real = os.replace
    calls = {"n": 0}

    def once_locked(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        real(src, dst)

    monkeypatch.setattr(os, "replace", once_locked)
    p.write()  # locked once, then replaced
    assert calls["n"] == 2
    assert json.loads(p.path.read_text())["total"] == 2

    def always_locked(src, dst):
        raise PermissionError(32, "locked")

    monkeypatch.setattr(os, "replace", always_locked)
    p.items.append("c")
    p.write()  # skipped silently, the old file stays
    assert json.loads(p.path.read_text())["total"] == 2
    assert not list(tmp_path.glob("*.tmp"))  # no tmp file left behind
