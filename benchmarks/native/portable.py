"""Time two packaged macOS viewers with fresh profiles and compare detector reports.

uv run benchmarks/native/portable.py path/to/old.app dist/OptoMech.app
"""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from statistics import median

GALLERY = ("clipped_beam", "beam_expander", "fiber_to_fiber", "michelson", "confocal_spectrometer")


def measure(app, example):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryDirectory() as home:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        def request(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
            with client.open(req, timeout=120) as response:
                return json.load(response)

        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPTOMECH_", "NUMBA_", "PYTHON"))}
        env.update(HOME=home, OPTOMECH_SMOKE_TEST="1", PATH="/usr/bin:/bin")
        executable = app.resolve() / "Contents/MacOS/OptoMech"
        start = time.perf_counter()
        process = subprocess.Popen([executable, "--no-browser", "--port", str(port)], env=env, cwd=home)
        try:
            while True:
                try:
                    listing = request("/api/designs")
                    break
                except OSError:
                    if process.poll() is not None or time.perf_counter() - start > 60:
                        raise
                    time.sleep(.01)
            ready = time.perf_counter()
            assert example in {s["id"] for s in listing["examples"]}
            timings = [ready - start]
            for i in range(2):
                before = time.perf_counter()
                file = request("/api/designs", dict(template="example", example=example, name=f"run{i}"))["file"]
                api = f"/design/{file}/api/"
                assert request(api + "scene?opening=1")["opening"]
                trace_start = time.perf_counter()
                scene = request(api + "scene?defer_collisions=1")
                editable = time.perf_counter()
                assert scene["editor"] and scene["report"]["collisions"] is None
                checked = request(api + "collisions?version=" + scene["version"])
                # Report time is a subset of time to edit. It includes JSON transfer.
                timings.extend([editable - before, editable - trace_start, time.perf_counter() - editable])
                expected_mode = "primitives" if scene.get("cad_available") is False else "cad"
                assert checked["version"] == scene["version"] and checked["collision_bodies"]["mode"] == expected_mode
                if expected_mode == "primitives":
                    assert "approximate" in checked["collision_bodies"]["note"]
                if i == 0:
                    detectors = scene["report"]["detectors"]
                else:
                    assert detectors == scene["report"]["detectors"]
            request("/api/quit", {})
            assert process.wait(timeout=20) == 0
            return timings, detectors
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apps", nargs="+", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--example", choices=GALLERY, action="append")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print("Medians in ms: Home, first editable, first report, first collisions, repeat editable, repeat report, repeat collisions")
    startup = {app: [] for app in args.apps}
    for example in args.example or GALLERY:
        samples = {p: [] for p in args.apps}
        expected = None
        for i in range(args.runs):
            for app in (args.apps if i % 2 == 0 else reversed(args.apps)):
                times, result = measure(app, example)
                if expected is None:
                    expected = result
                assert result == expected, (app, example)
                samples[app].append(times)
                startup[app].append(times[0])
        for app, trials in samples.items():
            print(example, app, *(round(median(column) * 1000) for column in zip(*trials)), flush=True)
    for app, times in startup.items():
        print(f"Home across {len(times)} launches of {app}: {median(times) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
