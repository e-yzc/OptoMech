"""Run with uv run python benchmarks/robust.py. Timings include native report conversion."""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech._native import workers


def ordered():
    data = yaml.safe_load(Path("examples/tolerancing/prescription.yaml").read_text())
    plan = data["tolerancing"]
    plan["rays_per_wavelength"] = 64
    plan["correlations"] = [dict(errors=["front.r1", "rear.thickness"], matrix=[[1, .5], [.5, 1]])]
    common = dict(samples=64, validation_samples=128, max_evaluations=24)
    plan["robust_design"] = dict(variables=[dict(error="rear.gap_after", min=-.3, max=.3)], **common)
    plan["allocation"] = dict(variables=[dict(error="front.r1", min=.02, max=.3),
                                         dict(error="rear.gap_after", min=.02, max=.4)],
                              target_yield=.9, **common)
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def benchmark(study, case, args, capacity):
    actions = dict(correlated_mc=lambda **kw: study.monte_carlo(2048, **kw),
                   worst_case=study.worst_case, robust_design=study.robust_design, allocation=study.allocate)
    for method, action in actions.items():
        reference = None
        for threads in sorted({1, capacity}):
            if method == "worst_case" and threads > 1:
                continue  # single assembly per candidate
            os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
            times = []
            for i in range(args.repeats+1):
                start = time.perf_counter()
                result = action(seed=args.seed)
                elapsed = time.perf_counter()-start
                if i:
                    times.append(elapsed)
                if reference is None:
                    reference = result
                elif result != reference:
                    raise AssertionError("native result changed with scheduling")
            if "selected" in result:
                choice = result["selected"]
                n = result["evaluations"]*choice["training"]["samples"] + 2*choice["validation"]["samples"]
                check = choice["validation"]["yield"]
            elif method == "worst_case":
                n, check = result["evaluations"], result["loss"]
            else:
                n, check = result["samples"], result["yield"]
            median = statistics.median(times)
            print(json.dumps(dict(case=case, method=method, platform=platform.platform(), threads=threads,
                                  seed=args.seed, repeats=args.repeats, rays_per_trial=result["rays_per_trial"],
                                  assemblies=n, median_s=median, assemblies_per_s=n/median, loss_or_yield=check)),
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected positive repeats")
    capacity = workers()
    benchmark(prepare_tolerance("examples/tolerancing/robust.yaml"), "bench", args, capacity)
    benchmark(ordered(), "ordered", args, capacity)
