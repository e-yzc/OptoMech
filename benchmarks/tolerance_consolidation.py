"""Measure prepared native trials. Use --baseline FILE to enforce a local regression limit."""

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

from optomech import prepare_tolerance
from optomech._native import workers

ROOT = Path("examples/tolerancing")


def measure(study, case, threads, trials, repeats, expected):
    os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
    # Amortize scheduler jitter for small jobs. Keep the assembly population
    # and the number of calls fixed across baseline and candidate runs.
    batch = {"recovery": 48, "prescription": 4, "doublet": 1}[case]
    times = []
    for i in range(repeats+1):
        start = time.perf_counter()
        results = [study.monte_carlo(trials, seed=73, compensate=True) for _ in range(batch)]
        elapsed = (time.perf_counter()-start)/batch
        if i:
            times.append(elapsed)
        if any(result != expected for result in results):
            raise AssertionError(f"{case} changed with worker count or repeated execution")
    result = expected
    aligned = result["aligned"]
    evaluations = aligned["evaluations"]
    if evaluations > (trials-result["passed"])*aligned["max_evaluations"]:
        raise AssertionError("Exceeded per-failed-assembly adjustment budget")
    if result.get("invalid_geometry", 0) or aligned["passed"] < result["passed"]:
        raise AssertionError("Invalid benchmark population")
    elapsed = statistics.median(times)
    return dict(case=case, threads=threads, trials=trials, seed=73, rays=result["rays_per_trial"],
                repetitions=repeats, batch=batch, median_ms=1000*elapsed, assemblies_per_second=trials/elapsed,
                passed=result["passed"], aligned=aligned["passed"], adjustment_traces=evaluations)


def compare(current, baseline, limit):
    if current["platform"] != baseline["platform"] or len(current["runs"]) != len(baseline["runs"]):
        raise ValueError("Use a baseline from the same platform and worker settings")
    failures = []
    for now, old in zip(current["runs"], baseline["runs"], strict=True):
        for key in ("case", "threads", "trials", "seed", "rays", "batch", "passed", "aligned", "adjustment_traces"):
            if now[key] != old[key]:
                raise ValueError(f"{now['case']} changed {key} from {old[key]} to {now[key]}")
        ratio = now["median_ms"]/old["median_ms"]
        if ratio > 1 + limit/100:
            failures.append(f"{now['case']} with {now['threads']} workers slowed by {100*(ratio-1):.1f}%")
    if failures:
        raise SystemExit("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-slowdown-pct", type=float, default=25)
    args = parser.parse_args()
    if min(args.trials, args.repeats) < 1 or not 0 <= args.max_slowdown_pct < math.inf:
        parser.error("expected positive counts and a finite nonnegative slowdown limit")
    capacity = workers()
    runs = []
    for case in ("recovery", "prescription", "doublet"):
        study = prepare_tolerance(ROOT / f"{case}.yaml")
        expected = study.monte_carlo(args.trials, seed=73, compensate=True)
        for n in sorted({1, capacity}):
            runs.append(measure(study, case, n, args.trials, args.repeats, expected))
    report = dict(platform=platform.platform(), runs=runs)
    print(json.dumps(report, indent=2))
    if args.baseline:
        compare(report, json.loads(args.baseline.read_text()), args.max_slowdown_pct)


if __name__ == "__main__":
    main()
