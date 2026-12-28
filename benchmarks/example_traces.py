"""Time the example benches from the repository root.

    uv run --locked python benchmarks/example_traces.py > timings.csv

The reference in example_traces_m5.csv was measured at c333a44 on an Apple M5,
macOS 26.5.2, CPython 3.12.13, ten workers, with CAD. Each column is a separate
median of three warm runs after one initial call per distinct file. The report
includes tracing, and the total includes loading and reporting. The CLI column
is one fresh process per workspace example including startup and JSON output.
Compare on the same machine with the same extras. CLI startup can vary widely.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import optomech
from optomech.scene import load_prescription
from optomech.sequential.bench import to_bench

WORKSPACE = Path("optomech/view/static/examples")


def measure(path, baseline_ghosts):
    trace = optomech.trace
    elapsed = 0.0

    def timed_trace(*args, **kwargs):
        nonlocal elapsed
        start = perf_counter()
        result = trace(*args, **kwargs)
        elapsed += perf_counter() - start
        return result

    with patch.object(optomech, "trace", timed_trace):
        start = perf_counter()
        if path.parent == Path("examples/sequential"):
            scene = optomech.scene_from_dict(to_bench(load_prescription(path)))
        else:
            scene = optomech.load_scene(path)
        loaded = perf_counter()
        ghosts = 2 if baseline_ghosts and scene.ghost_order is None else None
        report = optomech.trace_report(scene, ghosts=ghosts)
        end = perf_counter()
    mode = report["mechanics"]["collision_bodies"]["mode"]
    if mode != "cad":
        raise RuntimeError(f"{path} used {mode}. Run uv sync --locked with the CAD dependencies.")
    return loaded - start, elapsed, end - loaded, end - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ghosts", action="store_true",
                        help="Reproduce the original default of two reflections for scenes without a ghost order")
    args = parser.parse_args()
    groups = {}
    for root in (Path("examples"), WORKSPACE):
        for path in sorted(root.rglob("*.yaml")):
            groups.setdefault(path.read_bytes(), []).append(path)

    rows = {}
    for path, *_ in groups.values():
        measure(path, args.baseline_ghosts)
        samples = [measure(path, args.baseline_ghosts) for _ in range(3)]
        rows[path] = [round(1000 * median(column), 4) for column in zip(*samples)]

    # Run fresh processes after the in-process series to avoid warming caches midway.
    executable = Path(sys.executable).with_name("optomech.exe" if sys.platform == "win32" else "optomech")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["setup", "load_ms", "trace_ms", "report_ms", "total_ms", "cli_ms"])
    for path, *copies in groups.values():
        cli = ""
        example = next((p for p in [path, *copies] if p.parent == WORKSPACE), None)
        if example:
            cmd = [executable, "trace", example]
            if args.baseline_ghosts and optomech.load_scene(example).ghost_order is None:
                cmd.extend(["--ghosts", "2"])
            start = perf_counter()
            output = subprocess.check_output(cmd)
            cli = round(1000 * (perf_counter() - start), 4)
            if json.loads(output)["mechanics"]["collision_bodies"]["mode"] != "cad":
                raise RuntimeError(f"CLI did not use CAD for {example}")
        writer.writerow([path.as_posix(), *rows[path], cli])


if __name__ == "__main__":
    main()
