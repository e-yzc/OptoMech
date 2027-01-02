# Confocal spectrometer throughput

The [showcase spectrometer](../examples/showcase/confocal_spectrometer.yaml) has 40 traced surfaces and 85 hardware blockers. At 100,000 launches, the Gaussian laser emits 70,590 rays and the five emission lines contribute 5,882 each. Wave tracing adds four offsets per laser ray for a total of 382,360 initial rows. Splits and repeated bounces bring that to 17.26 million nearest-object queries. Geometric mode uses the same sources and optics with wave propagation disabled.

## Cumulative measurements

Warm median wall time in milliseconds on Apple M5 with ten workers. The [measurements](confocal_m5.json) include CPU time, individual samples, checks, extension hashes and a separate profile of the final build. Each column adds one change to the preceding build. The ratio compares the baseline with the last build.

| Case | Launches | ea75a25 | Clip masks | Neighbor lookup | Parallel focus | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Eight lenses | 100,000 | 9.66 | 9.29 | 9.28 | 9.40 | 1.03× |
| Eight mirrors | 100,000 | 5.33 | 5.35 | 5.22 | 5.25 | 1.02× |
| Confocal geometric | 100,000 | 782.49 | 712.67 | 723.13 | 726.37 | 1.08× |
| Confocal wave | 100,000 | 5,904.56 | 5,169.66 | 5,350.13 | 5,159.99 | 1.14× |
| Eight lenses | 1,000,000 | 191.36 | 192.97 | 188.56 | 200.31 | 0.96× |
| Eight mirrors | 1,000,000 | 110.34 | 106.86 | 107.36 | 112.74 | 0.98× |

The two geometric controls run through the existing verified route. The three changes target the coupled bounce loop. Only clipping applies to the geometric confocal case. Treat small differences on unaffected paths as timing variation. Each extension runs in its own persistent process. One process traces at a time and the first build rotates each round. Each checked warm-up digest matched all builds and the saved reference. These cover the detector columns, including wave data, selected surface counters and powers, and blocker tallies. Validation and disposal of the returned object are outside the timed interval.

- [Clip masks](../native/nearest.cpp) use one 64-bit word per ray for 8–64 surfaces. The indexed search tracks the range of candidate misses. The [reduction](../native/clip.cpp) skips empty words and retains ascending surface and ray order, including prism exclusions. The confocal wave run had zero recorded clips. The mask reduces flag storage per ray from 40 bytes to eight. It leaves intersection checks and per-worker distance scratch in place.
- [Neighbor lookup](../native/focus.cpp) chains direct ray indices in contiguous arrays rebuilt each bounce. It compares all three key fields, retains the first offset per role and shares matches across duplicate direct rows. Mixing the high bits separately prevents common power-of-two strides from collapsing into one bucket.
- [Focus counting](../native/phases.cpp) validates buffers before dispatch and divides independent calculations among workers. Each ray keeps its four neighbors and the same double-precision arithmetic.

## Where the time went

The wave median fell by 12.6% and the geometric median by 7.2%. The neighbor-only step increased the wave median in this rotation. Concurrent system activity varied. The million-ray controls were 4.7% and 2.2% slower, respectively, even though they bypass the changed kernels. Compare within this run and treat the individual increments as uncertain.

A separate instrumented comparison ran the same 100k wave scene in four fresh processes in baseline, final, final, baseline order. Each pass measured elapsed time inside each native call and summed across bounces. All four detector and diagnostic digests agreed. Mean totals in milliseconds follow.

| Kernel | Baseline | Final |
|---|---:|---:|
| Nearest search including clip output | 1,754 | 2,008 |
| Clip reduction | 494 | 110 |
| Beamlet neighbor matching | 644 | 312 |
| Focus counting | 327 | 105 |

The reduction in clipping time outweighed the higher measured search cost. Their combined time fell from 2,248 to 2,119 ms. The table excludes work such as detector processing and Python bookkeeping. These instrumented calls were measured separately from the warm timing rotation, so their savings cannot be added to its medians.

## Architecture experiment

The [probe](confocal_profile.py) groups adjacent rows within each search call, excluding the axis probe and incomplete packets from the uniformity calculation. A uniform packet has a common nonnegative hit index. Chunking may split runs. The last column estimates objects in overlapping BVH leaves, sampling every sixteenth uniform packet per call. Bounds use actual hit points, so this estimate is optimistic. The probe measures native calls separately from the packet analysis and runs outside the timed comparison.

| Case | Ray steps | Uniform / complete 32-ray packets | Uniform | Objects per sampled packet |
|---|---:|---:|---:|---:|
| Confocal wave | 17,255,289 | 539,149 / 539,207 | 99.989% | 15.6 |
| Confocal geometric | 4,149,969 | 129,629 / 129,669 | 99.969% | 15.6 |

The next experiment should share the bounding volume hierarchy (BVH) search **within one bounce**. Existing launch order already keeps neighboring rays together. Use a proposed object to compute an independent distance for each lane. Enclose all segments through those distances plus the tie tolerance in an outward-rounded box. Walk the tree once for this box, then bound individual objects inside the surviving leaves before applying exact scalar or SIMD tests. Keep surface order, competing hits, aperture diagnostics, hardware and monitor ties. Retry individually for misses, mixed geometries and ambiguous bounds. A common final target alone never proves the segment is clear.

Measure visited nodes, surviving optic and body candidates, fallback rates and time separately. If bounds repeat, cache candidate lists within one geometry and search call only when a new box is fully contained. A second experiment could keep each primary ray and its four offsets together through consecutive nonbranching steps, returning to the scheduler for splits, changed paths and missing offsets. Detector beamlet reconstruction remains a separate cost.

## Reproduction

The local extensions under build/tracing are ignored. Save each compatible extension after rebuilding with the changes in the table, then run from the worktree root.

```sh
export OPTOMECH_NUM_THREADS=10
d=build/tracing/confocal2
compare_confocal() {
  uv run --locked python benchmarks/packet_simd.py \
    --build baseline "$d"/base/*.so --build masks "$d"/masks/*.so \
    --build neighbors "$d"/neighbors/*.so --build parallel "$d"/parallel/*.so "$@"
}
compare_confocal --cases long-hits mirrors confocal_geometric confocal_spectrometer --rays 100000 --repeats 4
compare_confocal --cases long-hits mirrors --rays 1000000 --repeats 8
uv run --locked python benchmarks/confocal_profile.py --rays 100000
```
