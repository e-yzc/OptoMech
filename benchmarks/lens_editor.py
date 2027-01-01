"""Run with uv run python -m benchmarks.lens_editor from the source checkout."""

import math
import statistics
from time import perf_counter

from optomech.view import lens
from optomech.view.lens_environment import at_temperature

PRESCRIPTION = dict(
    name="Thermal singlet", N=2, pupil=4, stop=1, rays=200,
    R1=50, T1=5, M1="N-BK7", D1=4.198047596571559, K1=0,
    R2=None, T2=95, M2="Air", D2=4.198047596571559, K2=0,
    spec=dict(waves=[486.1, 587.6, 656.3], fields=[[0, 0], [2, 0]], primary=2, ww=[1, 1, 1], fw=[1, 1]),
    adaptive=dict(surfaces=[1, 2], margin_mm=0.05, link_groups=True),
)
ENVIRONMENT = dict(
    reference=20, aggregation="mean", glassCTE=7.1, spacerCTE=23, detectorCTE=23, dnDT=2.5,
    cases=[
        dict(name="Cold", temperature=-40, weight=2, optimize=True, verify=True),
        dict(name="Nominal", temperature=20, weight=1, optimize=False, verify=True),
        dict(name="Hot", temperature=85, weight=1, optimize=True, verify=True),
    ],
)


def replay(p, request):
    """Check reported merit with fresh traces of each physical prescription."""
    env = request["environment"]
    cases = [(p, 1)] if not env else [
        (at_temperature(p, env, case), case["weight"]) for case in env["cases"] if case["optimize"]
    ]
    total = 0.0
    for physical, weight in cases:
        rows = lens.trace(dict(physical, rays=request["optimization"]), False)["rows"]
        spots = [row["r"] for row in rows]
        total += weight * (max(spots) + .2 * statistics.mean(spots) if request["custom"] else
                           statistics.mean((r / 1000)**2 for r in spots))
    return total / sum(w for _, w in cases)


def benchmark(label, **overrides):
    request = dict(
        p=PRESCRIPTION, bounds=dict(T2=[66.5, 123.5]), strategy="active-set", optimization=2000,
        verification=20000, goals=[dict(measure="rms_radius_mm", target=0, weight=1)],
        custom=False, formula="worst + 0.2 * mean", environment=ENVIRONMENT,
    )
    request.update(overrides)
    timings = []
    for _ in range(6):
        start = perf_counter()
        if hasattr(lens, "verify_solution"):
            trial = lens.calculate("candidate", request)
            ready = perf_counter()
            result = lens.calculate("verify_solution", dict(request, candidate=trial["design"]["p"], run=trial["run"]))
        else:
            result = lens.calculate("solve", request)
            ready = perf_counter()
        timings.append(((ready - start) * 1000, (perf_counter() - start) * 1000))
    first, total = map(statistics.median, zip(*timings[1:], strict=True))
    run = result["run"]
    p = result["design"]["p"]
    assert math.isclose(run["merit"], replay(p, request), rel_tol=1e-8)
    assert run["pupil"]["ok"]
    print(f"{label:16} {first:7.1f} {total:7.1f} {run['evaluations']:4} {run['merit']:.9g} "
          f"{p['R1']:.6f} {p['T2']:.6f} {run['pupil']['ok']} {run['stop']}", flush=True)


if __name__ == "__main__":
    print("Case              review   total eval merit R1 T2 verified stop")
    benchmark("Nominal", environment=None)
    benchmark("Custom", environment=None, custom=True)
    benchmark("Thermal")
    benchmark("Thermal fixed", p=dict(PRESCRIPTION, adaptive=None))
    benchmark("Thermal R1 T2", bounds=dict(R1=[45, 55], T2=[66.5, 123.5]))
    benchmark("Thermal custom", custom=True)
    benchmark("Thermal 20k", optimization=20000)
