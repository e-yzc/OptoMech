"""Compare native Monte Carlo with the installed Python batch API on identical assemblies.

Run from the repository root with uv run python benchmarks/tolerancing.py.
Timing excludes nominal setup and warmup. The baseline receives precomputed
offsets. Both paths include detector reduction and threshold checks.
"""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import yaml

from optomech import ToleranceStudy, prepare_scene
from optomech._native import workers

SPEC = """
tolerancing:
  errors:
    - {of: L2, vary: y, half_width_mm: 0.025}
    - {of: M1, vary: tilt_y_deg, sigma_deg: 0.01}
  requirements:
    - {at: cam_transmitted, measure: centroid_displacement_mm, max: 0.1}
"""


def timed(fn, repeats):
    expected = fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        actual = fn()
        times.append(time.perf_counter() - start)
        if actual != expected:
            raise AssertionError("non-repeatable result")
    return expected, statistics.median(times)


def benchmark(rays, trials, repeats, seed, memory_only):
    data = yaml.safe_load(Path("examples/beam_expander.yaml").read_text())
    data["sources"][0]["rays"] = rays
    text = yaml.safe_dump(data, sort_keys=False) + SPEC
    start = time.perf_counter()
    study = ToleranceStudy(text)
    setup = time.perf_counter() - start
    if memory_only:
        import resource

        report = study.monte_carlo(trials, seed=seed)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(platform=platform.platform(), rays=rays, trials=trials, seed=seed,
                              native_threads=workers(), passed=report["passed"],
                              process_peak_bytes=peak if sys.platform == "darwin" else peak*1024)))
        return
    draws = study.monte_carlo(trials, seed=seed, details=True)["trials"]
    params = [{"L2.y": t["offsets"][0], "M1.yaw_deg": 135 + t["offsets"][1]} for t in draws]
    bench = prepare_scene(data, installed=True, history=False)
    ref = bench.evaluate().hits("cam_transmitted").grouped()[0].centroid

    def baseline():
        outcomes = []
        for i in range(0, trials, 64):
            for trial in bench.evaluate_many(params[i:i+64]):
                stats = trial.hits("cam_transmitted").grouped()[0]
                outcomes.append(stats.coverage == 1 and math.dist(ref, stats.centroid) <= 0.1)
        return outcomes

    outcomes, batch = timed(baseline, repeats)
    if outcomes != [t["result"]["passed"] for t in draws]:
        raise AssertionError("different per-assembly pass decisions")
    expected = sum(outcomes)
    original = os.environ.get("OPTOMECH_NUM_THREADS")
    limit = workers()
    try:
        for threads in sorted({1, limit}):
            os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
            passed, native = timed(lambda: study.monte_carlo(trials, seed=seed)["passed"], repeats)
            if passed != expected:
                raise AssertionError(f"native passed {passed}, batch passed {expected}")
            print(json.dumps(dict(platform=platform.platform(), rays=rays, trials=trials, seed=seed,
                                  repeats=repeats, native_threads=threads, baseline_threads=limit,
                                  passed=passed, setup_s=setup, batch_s=batch, native_s=native,
                                  assemblies_per_second=trials/native, speedup=batch/native)), flush=True)
    finally:
        if original is None:
            del os.environ["OPTOMECH_NUM_THREADS"]
        else:
            os.environ["OPTOMECH_NUM_THREADS"] = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, nargs="+", default=[300, 3000])
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--memory-only", action="store_true", help="measure peak process RSS for one native workload")
    args = parser.parse_args()
    if args.memory_only and (len(args.rays) != 1 or sys.platform not in ("darwin", "linux")):
        parser.error("--memory-only needs one --rays setting on macOS or Linux")
    for count in args.rays:
        benchmark(count, args.trials, args.repeats, args.seed, args.memory_only)
