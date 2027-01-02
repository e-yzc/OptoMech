"""Progress of a test run, kept in a file while it runs, with a time left from earlier runs.

During a run, `.cache/pytest/d/progress/progress.json` (or the path in OPTOMECH_TEST_PROGRESS)
is refreshed periodically and at session end. It shows counts, the latest running test and its start time,
elapsed and estimated remaining seconds, and the slowest tests so far. Read it from another
shell while a long run goes on:

    Get-Content .cache/pytest/d/progress/progress.json

The estimate sums each remaining test's duration from the last run that ran it (pytest's cache,
`optomech/durations`), and the mean of the known ones for a test never timed. The terminal gets one line at the
start (tests, expected seconds, the file) and a line for each test over SLOW_S seconds.
"""

import json
import os
import sys
import time
from pathlib import Path

import pytest

# Tests sit in one folder per package area and some import shared pieces from a test module in another folder
# (`from test_generic import ...`); test file names are unique across folders, so every folder is on the path.
_TESTS = Path(__file__).parent
sys.path[:0] = [str(d) for root in (_TESTS, _TESTS / "physics") for d in sorted(root.iterdir())
                if d.is_dir() and d.name.isidentifier() and not d.name.startswith("_")]

SLOW_S = 30.0  # a test that takes longer is named in the terminal as it ends
REFRESH_S = 0.25
_KEY = "optomech/durations"


class _Progress:
    def __init__(self, config):
        self.config = config
        try:
            self.path = Path(os.environ.get("OPTOMECH_TEST_PROGRESS") or config.cache.mkdir("progress") / "progress.json")
        except OSError:
            self.path = Path(config.rootpath) / ".cache" / "pytest" / "d" / "progress" / "progress.json"
        try:
            self.known: dict[str, float] = dict(config.cache.get(_KEY, {}))
        except (OSError, TypeError, ValueError):
            self.known = {}
        self.items: list[str] = []
        self.taken: dict[str, float] = {}  # nodeid -> setup + call + teardown seconds, this run
        self.outcome = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
        self.failed: list[str] = []
        self.running: dict[str, float] = {}
        self.slowest: list[tuple[str, float]] = []
        self.done = 0
        self.t0 = time.monotonic()
        self.next_write = 0.0
        self.mean = sum(self.known.values()) / len(self.known) if self.known else 0.0
        self.remaining: float | None = None

    def collect(self, ids):
        self.items = list(ids)
        if self.known:
            self.remaining = sum(self.known.get(n, self.mean) for n in self.items)
        self.write()

    def write(self):
        now = time.monotonic()
        self.next_write = now + REFRESH_S
        current = next(reversed(self.running), None)
        left = self.remaining
        if left is not None:
            for name, start in self.running.items():
                left -= min(self.known.get(name, self.mean), now - start)
            left = max(0.0, left)
        state = {
            "done": self.done, "total": len(self.items),
            **self.outcome,
            "running": current,
            "running_s": round(now - self.running[current], 1) if current else None,
            "elapsed_s": round(now - self.t0, 1),
            "left_s_estimate": None if left is None else round(left, 1),
            "failed_tests": self.failed,
            "slowest": [{"test": n, "s": round(s, 2)} for n, s in self.slowest],
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # Never fail a run over this file: a reader or a second run may hold it open (WinError 32 on Windows).
        # Retry the replace a few times, then skip this write; the next one tries again.
        tmp = self.path.with_name(f"{self.path.stem}.{os.getpid()}.tmp")  # per process, so two runs never share it
        try:
            tmp.write_text(json.dumps(state, indent=1))
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except OSError:
                    if attempt < 4:
                        time.sleep(0.02)
            tmp.unlink(missing_ok=True)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        if not session.items:
            return
        self.t0 = time.monotonic()
        self.collect(item.nodeid for item in session.items)
        expected = self.remaining
        tr = self.config.pluginmanager.get_plugin("terminalreporter")
        if tr is not None:
            eta = "no earlier timings" if expected is None else f"about {expected:.0f} s from the last runs"
            tr.write_line(f"progress: {len(self.items)} tests, {eta}; live in {self.path}")

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        """Under pytest-xdist (-n) the controller, which writes the file, collects nothing itself: the tests are the
        ones each worker collected (all the same). 'running' is then the test a worker started last."""
        if not self.items:
            self.collect(ids)

    def pytest_runtest_logstart(self, nodeid, location):
        now = time.monotonic()
        self.running[nodeid] = now
        # Publish long tests immediately even when they follow a burst of short ones.
        if not self.done or now >= self.next_write or self.known.get(nodeid, 0) >= 1:
            self.write()

    def pytest_runtest_logreport(self, report):
        n = report.nodeid
        self.taken[n] = self.taken.get(n, 0.0) + report.duration
        if report.when == "call" or (report.when == "setup" and not report.passed):
            key = "error" if report.when == "setup" and report.failed else report.outcome
            self.outcome[key] += 1
            if report.failed:
                self.failed.append(n)
        elif report.when == "teardown" and report.failed:
            self.outcome["error"] += 1
            self.failed.append(n)
        if report.when == "teardown":
            self.running.pop(n, None)
            self.done += 1
            if self.remaining is not None:
                self.remaining -= self.known.get(n, self.mean)
            s = self.taken[n]
            if len(self.slowest) < 5 or s > self.slowest[-1][1]:
                self.slowest.append((n, s))
                self.slowest.sort(key=lambda pair: -pair[1])
                del self.slowest[5:]
            tr = self.config.pluginmanager.get_plugin("terminalreporter")
            if tr is not None and s >= SLOW_S:
                tr.write_line(f"\nslow: {n} took {s:.0f} s ({self.done}/{len(self.items)} done)")

    def pytest_sessionfinish(self, session, exitstatus):
        try:
            known = dict(self.config.cache.get(_KEY, {}))
            known.update({n: round(s, 3) for n, s in self.taken.items()})
            self.config.cache.set(_KEY, known)
        except (OSError, TypeError, ValueError):
            pass  # the durations are only for the next estimate
        self.running.clear()
        self.write()


def pytest_configure(config):
    # Registered here, not in pyproject.toml: editing that file makes uv rebuild the project, which fails on Windows
    # while optomech.exe is running (the MCP server).
    config.addinivalue_line("markers", "slow: takes over about 20 s; run with --slow or OPTOMECH_SLOW=1")
    # One writer only: not in xdist workers, not without a cache (-p no:cacheprovider), not when only collecting.
    if hasattr(config, "workerinput") or getattr(config, "cache", None) is None or config.option.collectonly:
        return
    config.pluginmanager.register(_Progress(config), "optomech_progress")


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="also run the tests marked slow (over about 20 s each); OPTOMECH_SLOW=1 does the same")
    parser.addoption("--bit-exact", action="store_true", default=False,
                     help="hold the golden traces bit for bit (tests/data/golden/traces.json), on the machine that wrote "
                          "them; OPTOMECH_GOLDEN_BIT_EXACT=1 does the same")


def pytest_collection_modifyitems(config, items):
    """Deselect slow cases unless requested by --slow, OPTOMECH_SLOW or a marker expression."""
    if config.getoption("--slow") or os.environ.get("OPTOMECH_SLOW") or "slow" in (config.option.markexpr or ""):
        if hasattr(config, "workerinput"):
            # Start multi-minute cases while the other workers still have a queue.
            # Use a stable order across workers, even on a cold timing cache.
            def start_first(item):
                mark = item.get_closest_marker("slow")
                return mark is not None and mark.kwargs.get("first", False)

            items.sort(key=start_first, reverse=True)
        return
    selected = []
    slow = []
    for item in items:
        if item.get_closest_marker("slow"):
            slow.append(item)
        else:
            selected.append(item)
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = selected


@pytest.fixture
def field_coupling(monkeypatch):
    """Scenes that do not name their coupling model take 'field' (the traced field's overlap) in place of the default
    'paraxial': for the tests of the field itself (its validity gate, its rays, its seams and edges), which a fibre
    face would otherwise judge by the chief ray's beam (wave.paraxial)."""
    from optomech.scene import build

    real = build._coupling_model
    monkeypatch.setattr(build, "_coupling_model", lambda spec: "field" if spec is None else real(spec))
