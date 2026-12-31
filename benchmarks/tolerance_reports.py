"""Run uv run python benchmarks/tolerance_reports.py for report latency."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from optomech import prepare_tolerance
from optomech._native import workers
from optomech.tolerancing import tolerance_report

EXAMPLES = Path("examples/tolerancing")


def measure(case, action, repeats):
    reference = action()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = action()
        times.append(time.perf_counter()-start)
        if result != reference:
            raise AssertionError("non-repeatable tolerance report")
    print(json.dumps(dict(case=case, platform=platform.platform(), workers=workers(), repeats=repeats,
                          bytes=len(reference.encode()), median_ms=statistics.median(times)*1000)))


def main(repeats):
    cost = EXAMPLES / "cost.yaml"
    cases = {
        "ordered_sensitivity": prepare_tolerance(EXAMPLES / "prescription.yaml").sensitivity(compensate=True),
        "recovery_2048": prepare_tolerance(EXAMPLES / "recovery.yaml").monte_carlo(2048, seed=73, compensate=True),
        "allocation": prepare_tolerance(cost).allocate(seed=73),
    }
    for name, result in cases.items():
        for fmt in ("html", "csv"):
            measure(f"{name}_{fmt}", lambda r=result, f=fmt: tolerance_report(r, f), repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected positive repeats")
    main(args.repeats)
