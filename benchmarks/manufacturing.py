"""Time native manufacturing studies with and without recovery.

uv run python benchmarks/manufacturing.py
All ray tracing, error sampling, adjustment and scoring happen inside Study::run.
Setup, warmup and cross-checks are excluded from median times.
"""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import yaml

from optomech import ToleranceStudy
from optomech._native import workers


def prepare(case, rays):
    name = "singlet" if case == "bench" else "prescription"
    data = yaml.safe_load(Path(f"examples/tolerancing/{name}.yaml").read_text())
    plan = data["tolerancing"]
    if case == "bench":
        data["sources"][0]["rays"] = rays
    else:
        plan["rays_per_wavelength"] = rays
        if case == "wedged":
            plan["errors"].append(dict(of="rear", vary="wedge_x_deg", half_width_deg=0.025))
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def benchmark(case, rays, trials, seed, repeats, limit):
    study = prepare(case, rays)
    reference = {}
    for threads in sorted({1, limit}):
        os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
        times = {False: [], True: []}
        for iteration in range(repeats+1):
            for align in (bool(iteration % 2), not bool(iteration % 2)):
                start = time.perf_counter()
                report = study.monte_carlo(trials, seed=seed, compensate=align)
                elapsed = time.perf_counter() - start
                if reference.setdefault(align, report) != report:
                    raise AssertionError("thread count changed the native report")
                if iteration:
                    times[align].append(elapsed)
        raw, paired = reference[False], reference[True]
        after = paired["aligned"]
        if raw["passed"] != paired["passed"] or after["passed"] - raw["passed"] != after["recovered"]:
            raise AssertionError("inconsistent paired cohort")
        if raw["invalid_geometry"]:
            raise AssertionError("invalid benchmark geometry")
        for align in (False, True):
            elapsed = statistics.median(times[align])
            evaluations = trials + (after["evaluations"] if align else 0)
            print(json.dumps(dict(platform=platform.platform(), case=case, rays_per_trial=raw["rays_per_trial"],
                                  seed=seed, trials=trials, repeats=repeats, threads=threads,
                                  compensate=align, passed=after["passed"] if align else raw["passed"],
                                  evaluations=evaluations, median_s=elapsed, assemblies_per_s=trials/elapsed)),
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cases = ("bench", "ordered", "wedged")
    parser.add_argument("--case", nargs="+", choices=cases, default=cases)
    parser.add_argument("--rays", type=int, default=200, help="rays per field and wavelength")
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.rays, args.trials, args.repeats) < 1:
        parser.error("expected positive ray, trial and repeat counts")
    capacity = workers()
    for case in args.case:
        benchmark(case, args.rays, args.trials, args.seed, args.repeats, capacity)
