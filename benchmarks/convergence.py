"""Compare warm detector sampling times on one machine. Run from the repository root."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from optomech import check_convergence, load_scene

CASES = (("clipped_beam", "screen", "power"), ("michelson", "cam", "port_power"),
         ("fiber_to_fiber", "fiber_out", "coupling"))


def measure(name, detector, reading):
    scene = load_scene(f"examples/{name}.yaml")
    times = []
    for _ in range(8):  # discard the first trace series, including compilation
        start = perf_counter()
        report = check_convergence(scene, detector, reading, rays=500, max_rays=2000)
        times.append(1000 * (perf_counter() - start))
        if any(row["value"] is None for row in report["samples"]):
            raise RuntimeError(report)
    return median(times[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="previous JSON output from this machine")
    parser.add_argument("--max-ratio", type=float, default=1.25)
    args = parser.parse_args()
    results = {name: measure(name, det, reading) for name, det, reading in CASES}
    print(json.dumps(results, indent=2))
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        slower = [name for name, ms in results.items() if ms > args.max_ratio * previous[name]]
        if slower:
            raise SystemExit("Warm median exceeded the limit for " + ", ".join(slower))
