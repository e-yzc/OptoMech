# Large geometric traces on Apple M5

The largest measured gain applies to an entire detector-plane sweep. For a single trace, the strongest lead is a fast path for non-sequential rays that follow a predictable sequence of faces. The ordered kernel already uses parallel SIMD. A blanket 100× improvement in single-trace throughput is unsupported by these measurements.

## Reproduction

From the repository root on macOS or Linux with the locked development environment, use an otherwise idle machine and a fixed worker limit. These commands produce JSON on stdout and write the extra profiles under the ignored build directory.

```sh
uv sync --locked --compile-bytecode
mkdir -p build
export OPTOMECH_NUM_THREADS=10
uv run --locked python benchmarks/large_traces.py --profile build/trace > build/trace.json
uv run --locked python benchmarks/large_traces.py --cases summary detailed hits history split --rays 2000000 --repeats 3 --profile build/large > build/large.json
uv run --locked python benchmarks/plane_sweep.py --planes 513 --rays 100000 --general-reference --repeats 5 > build/both.json
uv run --locked python benchmarks/plane_sweep.py --repeats 5 > build/sweep.json
uv run --locked python -m pstats build/trace-hits-1000000-10.prof
```

At the pstats prompt, use `sort cumulative` and `stats 20`. For native sampling, pass `--cases hits --rays 1000000 --loop 20` to the large trace script and use `sample PID 3 1 -file build/hits.txt` on the printed child PID. Release packaging strips local names. For the native samples here I relinked the same Release objects without the linker’s `-x` and `-S` flags and explicitly imported that extension for sampling only. The timed runs used the ordinary uv build.

## What the numbers measure

The [raw data](large_traces_m5.json) records warm wall times, peak process RSS, checks and separate profile passes on a 10-core Apple M5 with 32 GiB. The engine revision is `08f9e72`. Other tests and builds ran on this host during the study. These results establish the scale of the costs. Scheduler contention makes small differences and worker scaling unreliable. Compare repeated runs on the same host before attributing small differences to code.

Each case starts in a fresh Python process. One warm-up precedes five measured traces at 100k and 1M launches and three at 2M. The median includes launch, transport and returned arrays or ordered reductions. It excludes process startup, scene preparation, accuracy checks and cProfile. RSS includes imports, setup, warm-up and measured traces, sampled before validation and reporting. Only the history case times a separate warm `summarize` pass with collision checks skipped. These are public Python API timings. The native CLI, viewer, ghosts, wave optics and CAD are outside this study.

The [pair](../examples/sequential/pair.yaml) is fixed at 587.6 nm. Both engines share the same prepared scene, deterministic pupil, float64, Fresnel weighting and OPL. The eight-lens variant repeats the front lens seven times before the rear lens. It also crosses the 16-object threshold for a spatial index. The splitter sends equal power to two sensors, producing two hits per launch. Counts refer to launched rays throughout.

| Case | 100k (ms) | 1M (ms) | 2M (ms) | Peak MiB at 1M |
|---|---:|---:|---:|---:|
| Ordered summary | 2.54 | 22.11 | 97.98 | 67 |
| Ordered detailed | 1.99 | 17.31 | 117.00 | 136 |
| General hits | 72.43 | 744.57 | 3,275.15 | 660 |
| General history | 53.82 | 626.81 | 2,041.01 | 1,339 |
| General split | 35.44 | 429.21 | 2,182.17 | 1,368 |
| Eight lenses ordered detailed | 5.32 | 47.10 | — | 136 |
| Eight lenses general hits | 270.62 | 3,436.43 | — | 659 |

**Timing variability matters.** The table uses the last complete run at each size. The raw file also includes the preceding full runs under `repeat_runs`. With concurrent jobs, 1M general hits ranged from 745 to 1,605 ms across the two medians and 2M ordered summary from 52 to 98 ms. Avoid inferring a scaling cliff at 2M or ranking summary against detailed from this table. Across the two runs, the 1M general-to-ordered detailed ratio ranged from 26× to 43× on the pair and 71× to 73× on eight lenses. Re-run on a quiet machine before setting regression thresholds.

The general hits path returns per-ray data plus scene bookkeeping. Compare it with ordered **detailed** for a lower-overhead implementation of the same detector calculation. Ordered **summary** omits per-ray output. Full history keeps five segments per launch. At 1M rays reporting took another 70.0 ms. At 2M rays history and splitting peaked at 2,610 and 2,674 MiB respectively.

All pair and long-train comparisons matched by launch ID on both transverse coordinates, all three direction components, power and OPL. Maximum absolute differences were zero in the recorded runs. The harness rejects absolute errors above 1e−10 mm in position or OPL, 1e−12 in direction and 1e−12 divided by launch count in power. It checks ordered summary against detailed reductions, history size, and both splitter outputs against the expected count, power, direction and 60 mm OPL. These checks cover the selected fixtures. They cannot establish parity on arbitrary scenes.

## Where time went

At 1M launches, the general hits call took 43.0× the time of the ordered detailed call for the pair and 73.0× for eight lenses. These ratios quantify the gap for this optical path. They include different bookkeeping and do not predict the gain on a branching scene.

The separate 1M cProfile passes give inclusive wall-time shares. Nested rows overlap.

| Workload | Main costs |
|---|---|
| Ordered summary | 99.6% in the wrapper around the native ordered call |
| General hits | 89.0% native transport wrapper, 6.2% launch, 4.3% collection |
| General history | 87.5% bounce loop including 58.3% nearest search, 7.5% collection outside the loop |
| General split | 83.3% native transport wrapper, 10.1% collection |
| Eight lenses general | 97.2% native transport wrapper |

Even zero-cost transport would leave launch and collection. Holding those fixed caps the pair’s hits-only speedup at about 9.1× on this profile. Even on the longer train, the 2.8% outside transport limits a transport-only change to about 36×. A 100× single ordered summary would require 0.221 ms per million rays.

Native top-of-stack samples at 1M help locate the work inside these Python calls. Raw counts below exclude idle frames and are selected symbols from separate three-second samples. Counts across runs do not measure wall time.

| Case | Leading native frames and sample counts |
|---|---|
| Ordered summary | transmit_dense 6,009 · trace 2,005 · step 1,772 · sincos 875 |
| General hits | surface 2,348 · try_object 1,983 · advance 1,795 · propagate 416 |
| History | surface 3,151 · try_object 2,066 · nearest 2,042 · `interact_pol<false>` 1,107 |
| Split | advance 960 · try_object 871 · surface 760 · propagate 512 |

## What to try next

Start with the eight-lens hits-only case. For a 100× improvement its entire 1M trace would have to finish in 34.4 ms. The existing ordered detailed implementation took 47.1 ms, so routing to that kernel alone would still miss the target. A first prototype should measure the combined cost of launch, certified traversal and final hit writes while matching all reference observables.

1. **General transport.** In [advance](../native/transport_step.h) group coherent rays by their previous surface and test the likely next face in packets. Prove there is no earlier event using conservative bounds, including edge, clipping, body and tie checks. Fall back to the current nearest search for ambiguous lanes. The indexed walk already uses a previous-hit hint. A hint alone cannot replace that proof. Keep stable launch IDs, child ordering, power reductions and path hashes.
2. **Large outputs.** [Recording](../optomech/engine/recording.py) chooses the batch driver above 131,072 estimated segments for full history. Hits-only takes [native transport](../native/transport.cpp), which stages bounded steps and performs ordered tallying and compaction. Benchmark tiled structure-of-arrays storage, direct writes into final detector columns and stable per-worker prefix offsets. Compare identical outputs including segment order. Returning fewer columns or disabling history changes the workload.
3. **Ordered transport.** Profile a vectorized final sensor step and fused weighted reduction alongside [dense transmission](../native/ordered_step.h). Keep the fixed reduction order in [ordered.h](../native/ordered.h) and the scalar exceptional-lane fallback. A 100× gain from one change requires it to remove at least 99% of elapsed time. Neither pupil sampling alone nor Python overhead approaches that fraction. Before enabling a fast path, test grazing incidence, partial clipping, TIR, overlapping candidates, split children and ghost limits against the reference paths.

## A measured opportunity above 100×

| Rays × planes | Engine | Direct (s) | One trace and moments (s) | Speedup |
|---|---|---:|---:|---:|
| 100,000 × 513 | ordered | 2.427 | 0.0394 | 61.6× |
| 100,000 × 513 | general | 65.192 | 0.1579 | 412.8× |
| 1,000,000 × 1,025 | ordered | 30.803 | 0.1398 | 220.3× |

At 100k rays both engines retraced all 513 positions. At 1M the ordered engine retraced all 1,025 positions and the general engine retraced the ends and center. The general curve at 1M took 0.969 s. No general speedup is inferred at that size. Both moment curves agreed with the direct ordered reference within 1.39e-17 mm across all planes.

For a parallel sensor translated by distance d in clear air, each transverse coordinate is u + d v, where v is its direction component divided by the axial component. With fixed power weights the squared RMS radius is the sum over both axes of Var(u) + 2d Cov(u,v) + d² Var(v). The [experiment](plane_sweep.py) computes centered moments from one detailed trace. It checks forward incidence and containment at both endpoints of the 41–43 mm gap interval. The clear final space and convex aperture make those checks sufficient for this fixture.

The direct baseline sums one trace call at each plane, excluding preparation and general hit reduction. The reused path includes one trace, containment checks, reductions and every requested RMS value. Its time is the median of five warm sweeps. This measures repeated RMS queries only. A moving stop, vignetting, changing weights, another interaction, a tilted detector or a need for full per-plane history invalidates this shortcut or requires additional work. OptoMech already has a dedicated focus solver. This comparison is against explicit retracing of a sampled curve.
