"""Run from the repository root with uv run python benchmarks/optimizer.py."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import yaml

from optomech import optimize_design, prepare_scene
from optomech.optimize.solver import optimize_dict


def cases(upgraded):
    example = Path("examples")
    worst = yaml.safe_load((example / "worst_field.yaml").read_text())
    design = prepare_scene(worst, history=False, wave=False)
    bounds = {"camera.x": (-1., 1.), "camera.y": (-1., 1.)}
    for gap in (0.001, 0.0):
        yield f"coupled_{gap}", lambda: optimize_design(
            design, bounds, lambda e: -e.params["camera.x"],
            constraints=[lambda e: gap - abs(e.params["camera.x"] - e.params["camera.y"])])

    def wells(e):
        x = e.params["camera.x"]
        return min(x*x + 0.1, (x - 0.87)**2 * 16)

    yield "two_wells", lambda: optimize_design(
        design, {"camera.x": (-1., 1.)}, wells, max_evaluations=150, **({"starts": 4} if upgraded else {}))
    yield "worst_field", lambda: optimize_dict(worst, summarize=False)[0]
    worst["optimize"]["variables"][0].update(min=9.999997, max=10.000003)
    yield "rounded", lambda: optimize_dict(worst, summarize=False)[0]
    confocal = yaml.safe_load((example / "fiber_confocal_draft.yaml").read_text())
    yield "confocal", lambda: optimize_dict(confocal, summarize=False)[0]
    yield "confocal_staged", lambda: optimize_dict(
        confocal, summarize=False, **({"ray_stages": (250, 750)} if upgraded else {}))[0]

    # A single oblique ray hits at (z, z). The x stop forces z to compensate.
    bench = {
        "sources": [{"type": "rays", "name": "fan", "position": [0, 0, 0], "axis": [0, 0, 1],
                     "wavelength_nm": 530, "launch": [{"direction": [1, 1, 1]}]}],
        "elements": [{"type": "detector", "name": "camera", "position": [8, 10, 11],
                      "axis": [0, 0, 1], "diameter": 30}],
        "optimize": {"variables": [{"of": "camera", "vary": "x", "min": 7, "max": 9},
                                   {"of": "camera", "vary": "z", "min": 5, "max": 15}],
                     "targets": [{"at": "camera", "measure": "centroid_mm", "target": [0, 0], "tolerance": 1}]}}
    yield "bounded", lambda: optimize_dict(bench, summarize=False)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upgraded", action="store_true", help="enable restarts and staged sampling")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    rows = {}
    for case, solve in cases(args.upgraded):
        solve()
        times = []
        for _ in range(args.repeat):
            start = perf_counter()
            result = solve()
            times.append(perf_counter() - start)
        # The target solver counts the verification rays separately from its search traces.
        rows[case] = dict(score=result["objective"] if "objective" in result else result["merit"]["end"],
                          feasible=result.get("feasible", result.get("all_targets_met")),
                          status=result["status"], rays=result["rays_traced"],
                          evaluations=result["evaluations"] if "evaluations" in result else result["traces"] + 1,
                          median_ms=round(1000 * median(times), 3))
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
