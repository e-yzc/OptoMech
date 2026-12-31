"""Measure paired as-built and aligned studies on the two-camera beam expander.

Run from the repository root with uv run python benchmarks/alignment.py.
Outside timing, verify the commanded poses with the installed Python bench.
"""

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import yaml

from optomech import ToleranceStudy, prepare_scene
from optomech._native import workers

CAMERAS = ("cam_transmitted", "cam_reflected")
SPEC = """
tolerancing:
  errors:
    - {of: L2, vary: y, half_width_mm: 0.025}
    - {of: L2, vary: z, half_width_mm: 0.025}
  requirements:
    - {at: cam_transmitted, measure: centroid_displacement_mm, max: 0.02}
    - {at: cam_reflected, measure: centroid_displacement_mm, max: 0.02}
  compensators:
    - {of: M1, vary: adjust_yaw_deg, min: -0.02, max: 0.02, resolution: 0.001}
    - {of: M1, vary: adjust_pitch_deg, min: -0.02, max: 0.02, resolution: 0.001}
  max_evaluations: 24
"""


def verify(data, report):
    bench = prepare_scene(data, installed=True, history=False)
    nominal = bench.evaluate()
    centers = [nominal.hits(name).grouped()[0].centroid for name in CAMERAS]
    placements = []
    for trial in report["trials"]:
        y, z = trial["offsets"]
        yaw, pitch = (s["actual"] for s in trial["alignment"]["settings"])
        placements.append({"L2.y": y, "L2.z": 75+z, "M1.adjust_yaw_deg": yaw, "M1.adjust_pitch_deg": pitch})
    for start in range(0, len(placements), 16):
        for i, trial in enumerate(bench.evaluate_many(placements[start:start+16]), start):
            aligned = report["trials"][i]["alignment"]["result"]
            for j, name in enumerate(CAMERAS):
                hit = trial.hits(name).grouped()[0]
                value = math.dist(centers[j], hit.centroid)
                row = aligned["measurements"][j]
                if not math.isclose(value, row["value"], abs_tol=1e-10) or row["met"] != (hit.coverage == 1 and value <= 0.02):
                    raise AssertionError(f"Trial {i} disagrees at {name}")


def benchmark(rays, trials, repeats, seed):
    data = yaml.safe_load(Path("examples/beam_expander.yaml").read_text())
    data["sources"][0]["rays"] = rays
    study = ToleranceStudy(yaml.safe_dump(data, sort_keys=False) + SPEC)
    detailed = study.monte_carlo(trials, seed=seed, compensate=True, details=True)
    verify(data, detailed)
    detailed["trials"] = []
    raw = study.monte_carlo(trials, seed=seed)
    if raw["passed"] != detailed["passed"]:
        raise AssertionError("as-built count changed")
    old = os.environ.get("OPTOMECH_NUM_THREADS")
    try:
        for threads in sorted({1, workers()}):
            os.environ["OPTOMECH_NUM_THREADS"] = str(threads)
            times = {True: [], False: []}
            for run in range(repeats+1):
                for enabled in (bool(run % 2), not bool(run % 2)):
                    start = time.perf_counter()
                    result = study.monte_carlo(trials, seed=seed, compensate=enabled)
                    elapsed = time.perf_counter() - start
                    if result != (detailed if enabled else raw):
                        raise AssertionError("non-repeatable report")
                    if run:
                        times[enabled].append(elapsed)
            before, paired = (statistics.median(times[flag]) for flag in (False, True))
            after = detailed["aligned"]
            print(json.dumps(dict(platform=platform.platform(), rays=rays, trials=trials, repeats=repeats,
                                  seed=seed, threads=threads, as_built_passed=raw["passed"],
                                  aligned_passed=after["passed"], recovered=after["recovered"],
                                  extra_traces=after["evaluations"], as_built_s=before, paired_s=paired,
                                  aligned_assemblies_per_second=trials/paired)), flush=True)
    finally:
        if old is None:
            del os.environ["OPTOMECH_NUM_THREADS"]
        else:
            os.environ["OPTOMECH_NUM_THREADS"] = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, nargs="+", default=[300, 3000])
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if min(*args.rays, args.trials, args.repeats) < 1:
        parser.error("rays, trials and repeats must be positive")
    for count in args.rays:
        benchmark(count, args.trials, args.repeats, args.seed)
