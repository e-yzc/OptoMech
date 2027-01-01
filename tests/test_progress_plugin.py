"""The progress file of tests/conftest.py: a write never fails a run, even when the file cannot be replaced."""

import json
import os
from types import SimpleNamespace

import conftest
import pytest
from conftest import _Progress, pytest_collection_modifyitems


class _Cache:
    def get(self, key, default):
        return default

    def mkdir(self, name):
        raise AssertionError("OPTOMECH_TEST_PROGRESS is set; the cache must not be asked for a folder")


class _Config:
    cache = _Cache()
    pluginmanager = SimpleNamespace(get_plugin=lambda name: None)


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


def test_progress_throttles_bursts_and_flushes_final_timings(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTOMECH_TEST_PROGRESS", str(tmp_path / "progress.json"))
    saved = {"a": .2, "b": .4}
    monkeypatch.setattr(_Config.cache, "get", lambda key, default: saved)
    monkeypatch.setattr(_Config.cache, "set", lambda key, value: saved.update(value), raising=False)
    now = 10.0
    monkeypatch.setattr(conftest, "time", SimpleNamespace(monotonic=lambda: now, strftime=lambda fmt: "test"))
    p = _Progress(_Config())
    p.collect("abcdefgh")
    assert p.remaining == pytest.approx(2.4)
    p.pytest_runtest_logstart("a", None)
    p.pytest_runtest_logstart("b", None)

    def finish(name, duration):
        for when, seconds in (("setup", .01), ("call", duration), ("teardown", .02)):
            p.pytest_runtest_logreport(SimpleNamespace(nodeid=name, when=when, duration=seconds,
                                                      passed=True, failed=False, outcome="passed"))

    finish("b", .1)
    now += .1
    p.write()
    state = json.loads(p.path.read_text())
    assert state["running"] == "a" and state["done"] == 1
    assert state["left_s_estimate"] == 1.9
    finish("a", .2)
    for i, name in enumerate("cdefgh", 3):
        p.pytest_runtest_logstart(name, None)
        finish(name, i / 10)
    assert json.loads(p.path.read_text()) == state
    p.pytest_sessionfinish(None, 0)
    state = json.loads(p.path.read_text())
    assert state["done"] == state["passed"] == 8 and state["running"] is None
    assert state["left_s_estimate"] == 0
    assert [row["test"] for row in state["slowest"]] == list("hgfed")
    assert saved["h"] == state["slowest"][0]["s"] == .83


@pytest.mark.parametrize("option,env,expr", [(False, "", ""), (True, "", ""), (False, "1", ""), (False, "", "slow")])
def test_slow_selection_preserves_requested_cases(monkeypatch, option, env, expr):
    monkeypatch.setenv("OPTOMECH_SLOW", env)
    deselected = []
    config = SimpleNamespace(getoption=lambda name: option, option=SimpleNamespace(markexpr=expr),
                             hook=SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items)))
    fast = SimpleNamespace(get_closest_marker=lambda name: None)
    slow = SimpleNamespace(get_closest_marker=lambda name: pytest.mark.slow)
    items = [fast, slow]
    pytest_collection_modifyitems(config, items)
    if option or env or expr:
        assert items == [fast, slow] and not deselected
    else:
        assert items == [fast] and deselected == [slow]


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
