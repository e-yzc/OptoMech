# Optimizer benchmarks

The hybrid search reached the known optimum in both coupled-control cases. The original search
reported convergence near the starting point. Staged confocal alignment used **54% fewer rays**
and wrote the same YAML as the original solver. Four starts found the deeper well at 4.3 times
the launch cost of a single start.

## Results

The reference is `c86c2c6`. Both revisions ran the same eight cases. Lower scores are better.
Counts include the final verification. Only the two-well and staged confocal rows opt into extra
features. The other six compare the defaults.

| Case | Score before | Score after | Evaluations before → after | Rays before → after |
|---|---:|---:|---:|---:|
| Coupled, gap 0.001 | -0.00913164 | -1 | 220 → 85 | 1,320 → 510 |
| Coupled, exact | 0 | -1 | 122 → 85 | 732 → 510 |
| Two wells | 0.1 | 2.03416e-09 | 32 → 137 | 192 → 822 |
| Worst field | 0.217734 | 0.217734 | 33 → 33 | 198 → 198 |
| Rounded focus | 0.326598 | 0.326598 | 19 → 6 | 114 → 36 |
| Confocal | 0.000112 | 0.000112 | 21 → 21 | 42,005 → 42,005 |
| Confocal, staged | 0.000112 | 0.000112 | 21 → 27 | 42,005 → 19,255 |
| Bounded focus | 0.707107 | 0.70711 | 10 → 7 | 10 → 7 |

- **Coupled controls** minimize −x over [−1, 1]² subject to |x − y| ≤ gap. Both cases admit
  x = y = 1. These and the two-well case are synthetic callbacks on a traced scene. They isolate
  search behavior from optical modeling.
- **Two wells** minimizes the smaller of x² + 0.1 and 16(x − 0.87)². Four starts share 150
  evaluations. The initial point is a local minimum. Restarts remain optional.
- **Worst field** minimizes the larger of the two fan RMS radii in mm. The exact best z is
  32/3 mm. **Rounded focus** narrows the travel to ±0.000003 mm around 10 mm. This deliberately
  excludes the feasible region. Both searches correctly report infeasibility. The cache avoids
  retracing identical six-decimal placements.
- **Confocal** reports the norm of target errors in tolerance units. The staged run uses 250,
  750 and finally 2,000 rays per sampled source. The reference uses 2,000 throughout. A separate
  full trace shows 6.6% of launched power clipped by the objective housing in the common solution.
  The targets do not constrain transmitted power.
- **Bounded focus** has minimum merit √0.5 at x = 9 mm and z = 9.5 mm. The active set saves
  three traces at the default gain threshold, with a 0.000003 increase in reported merit. The
  regression test uses a tighter gain threshold to check the analytic solution.

All runs reported convergence. Every case except rounded focus met its constraints or targets.
Convergence by itself does not establish feasibility or global optimality.

## Timing and reproduction

macOS arm64, Python 3.12.13. Each process ran one warm-up per case followed by three timed
solves. The table shows the median of three process medians in milliseconds, with their range
in parentheses. Processes ran in the order A B B A A B, where A is the reference and B is
the new solver. The machine was shared with other builds. Times varied considerably, so use
the ray and evaluation counts to compare work.

| Case | Before, ms | After, ms |
|---|---:|---:|
| Coupled, gap 0.001 | 568.8 (465.2–879.9) | 135.4 (67.8–316.8) |
| Coupled, exact | 303.4 (235.6–577.8) | 215.8 (135.6–253.5) |
| Two wells | 78.1 (56.3–110.5) | 296.7 (175.4–1149.8) |
| Worst field | 154.9 (133.1–212.9) | 109.1 (99.6–401.0) |
| Rounded focus | 103.2 (88.7–206.4) | 22.2 (16.1–129.4) |
| Confocal | 1633.8 (1119.9–2080.3) | 796.2 (655.3–1680.5) |
| Confocal, staged | 1376.8 (1127.3–1994.0) | 735.6 (418.8–1262.4) |
| Bounded focus | 43.0 (27.4–44.7) | 7.2 (4.6–12.8) |

Copy [optimizer.py](optimizer.py) into the reference checkout's `benchmarks/` directory.
Run each command from its respective checkout root.

```sh
export OPTOMECH_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# Reference
uv run --locked --no-dev python benchmarks/optimizer.py
# Updated solver
uv run --locked --extra search python benchmarks/optimizer.py --upgraded
```

Use `--repeat N` for more samples. Omit `--upgraded` on the new revision to keep a single
start and full-resolution sampling throughout. The [search regression tests](../tests/optimize/test_search.py)
also cover budget stops, verification failure, probe bounds and a tilted feasible region.
