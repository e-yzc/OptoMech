"""Time native cost searches with uv run python benchmarks/tolerance_cost.py."""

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


def prepare(case, objective):
    path = Path("examples/tolerancing") / ("cost.yaml" if case == "bench" else "prescription.yaml")
    data = yaml.safe_load(path.read_text())
    plan = data["tolerancing"]
    if case == "ordered":
        plan["rays_per_wavelength"] = 64
        plan["allocation"] = dict(
            fixed_cost=30, cost_unit="USD", samples=64, validation_samples=128, max_evaluations=32,
            variables=[
                dict(error="front.r1", grades=[dict(scale=.05, cost=18), dict(scale=.15, cost=9),
                                                dict(scale=.3, cost=4)]),
                dict(error="rear.gap_after", min=.03, max=.4,
                     cost=dict(reference_scale=.25, reference_cost=5, exponent=1.5))])
    cfg = plan["allocation"]
    cfg.pop("cost_budget", None)
    cfg["objective"] = objective
    if objective == "maximize_yield":
        cfg["cost_budget"] = 55
    elif objective == "minimize_cost":
        cfg["target_yield"] = .83
    return ToleranceStudy(yaml.safe_dump(data, sort_keys=False))


def benchmark(case, objective, capacity, args):
    model = prepare(case, objective)
    reference = None
    for threads in sorted({1, capacity}):
        os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
        times = []
        for i in range(args.repeats+1):
            start = time.perf_counter()
            result = model.allocate(seed=args.seed)
            elapsed = time.perf_counter()-start
            if i:
                times.append(elapsed)
            if reference is None:
                reference = result
            elif reference != result:
                raise AssertionError("native report changed across runs or worker counts")
        selected = result["selected"]
        train, check = selected["training"], selected["validation"]
        if not train["feasible"]:
            raise AssertionError("benchmark found no feasible candidate")
        count = result["evaluations"]*train["samples"] + 2*check["samples"]
        median = statistics.median(times)
        print(json.dumps(dict(platform=platform.platform(), case=case, objective=objective,
                              seed=args.seed, threads=threads, repeats=args.repeats,
                              rays_per_trial=result["rays_per_trial"], evaluations=result["evaluations"],
                              assemblies=count, median_s=median, assemblies_per_s=count/median,
                              cost=check["cost"], validation_yield=check["yield"],
                              validation_feasible=check["feasible"], cost_per_good=check["cost_per_good"])),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected positive repeat count")
    capacity = workers()
    for case in ("bench", "ordered"):
        for objective in ("minimize_cost", "maximize_yield", "minimize_cost_per_good"):
            benchmark(case, objective, capacity, args)
