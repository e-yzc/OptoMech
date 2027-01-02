"""Compare saved native builds on identical inputs, rotating the first build each round."""

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns


def serve(binary, case, n):
    # Load this exact ABI-compatible build before importing the Python adapter.
    name = "_optomech_native"
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if case == "confocal_search":
        from bvh_replay import capture

        run, digest, checks = capture(n)
    else:
        from large_traces import check, hit_digest, prepare

        run, _, design = prepare(case, n)
        result = run()
        checks = check(case, n, result, design)
        digest = hit_digest(result)
        del result
    print(json.dumps([digest, checks], allow_nan=False), flush=True)
    for _ in sys.stdin:
        cpu = process_time_ns()
        start = perf_counter_ns()
        result = run()
        elapsed = perf_counter_ns() - start
        used = process_time_ns() - cpu
        del result
        print(json.dumps([elapsed / 1e6, used / 1e6]), flush=True)


def compare(builds, case, n, repeats):
    samples = {k: dict(wall_ms=[], cpu_ms=[]) for k in builds}
    with ExitStack() as stack:
        processes = {}
        expected = None
        for label, binary in builds.items():
            cmd = [sys.executable, __file__, "--serve", str(binary), case, str(n)]
            child = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
            processes[label] = child
            line = child.stdout.readline()
            if not line:
                raise RuntimeError(f"{case} {n} {label} failed during warm-up")
            digest, checks = json.loads(line)
            if not digest or (expected and digest != expected):
                raise RuntimeError(f"{case} {n} {label} failed parity: {digest!r}, expected {expected!r}")
            expected = digest
        labels = list(builds)
        for i in range(repeats):
            first = i % len(labels)
            for label in labels[first:] + labels[:first]:
                child = processes[label]
                print("run", file=child.stdin, flush=True)
                wall, cpu = json.loads(child.stdout.readline())
                samples[label]["wall_ms"].append(wall)
                samples[label]["cpu_ms"].append(cpu)
    for sample in samples.values():
        for key in ("wall_ms", "cpu_ms"):
            sample["median_" + key] = median(sample[key])
    print(case, n, {k: round(v["median_wall_ms"], 2) for k, v in samples.items()}, file=sys.stderr, flush=True)
    return dict(case=case, rays=n, hit_digest=expected, checks=checks, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--build", action="append", nargs=2, metavar=("LABEL", "EXTENSION"))
    defaults = ("long-hits", "mirrors")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=(*defaults, "confocal_spectrometer", "confocal_geometric", "confocal_search"),
        default=defaults,
    )
    parser.add_argument("--rays", type=int, nargs="+", default=[100000, 1000000, 2000000])
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.serve:
        serve(*args.serve[:2], int(args.serve[2]))
    else:
        if not args.build or args.repeats < 1 or min(args.rays) < 1:
            parser.error("supply builds and positive ray and repeat counts")
        builds = dict(args.build)
        if len(builds) != len(args.build) or not all(Path(path).is_file() for path in builds.values()):
            parser.error("each build needs a distinct label and an existing extension file")
        from optomech._native import workers

        results = [compare(builds, c, n, args.repeats) for n in args.rays for c in args.cases]
        print(
            json.dumps(
                dict(
                    platform=platform.platform(),
                    python=platform.python_version(),
                    workers=workers(),
                    order=list(builds),
                    results=results,
                ),
                indent=2,
            )
        )
