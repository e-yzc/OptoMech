# Shared BVH traversal for non-sequential rays

The [confocal probe](confocal.md) found that nearly every group of 32 adjacent rays reached a common next object. The [new search](../native/nearest_packet.h) shares the work of finding possible objects within a bounce. It leaves propagation, splitting, beamlet matching and interaction with each object unchanged.

## Cumulative measurements

Warm median elapsed milliseconds on Apple M5 with ten workers. Each build runs in its own persistent child process. One process traces at a time, rotating the first build each round. Each case uses one checked warm-up and six timed rounds per build. Timings include launch and detector arrays and omit segment history. The final column divides the baseline time by the cached time.

| Scene | Launches | Baseline | Shared | Shared + cache | Ratio |
|---|---:|---:|---:|---:|---:|
| Confocal geometric | 100,000 | 659.49 | 465.73 | 479.36 | 1.38× |
| Confocal wave | 5,100 | 319.10 | 259.73 | 267.13 | 1.19× |
| Confocal wave | 100,000 | 3,957.32 | 2,923.65 | 2,890.77 | 1.37× |
| Eight lenses | 100,000 | 11.26 | 11.06 | 11.12 | 1.01× |
| Eight lenses | 1,000,000 | 182.93 | 184.70 | 174.38 | 1.05× |
| Eight lenses | 2,000,000 | 452.84 | 442.07 | 456.67 | 0.99× |
| Eight mirrors | 100,000 | 6.29 | 6.51 | 6.44 | 0.98× |
| Eight mirrors | 1,000,000 | 94.67 | 99.45 | 98.58 | 0.96× |
| Eight mirrors | 2,000,000 | 220.18 | 214.33 | 213.67 | 1.03× |

The [raw results](packet_bvh_m5.json) include every sample from three rotations, CPU times, binary hashes and output checks. The table pools all 18 samples per case and build. Machine load varied substantially across runs. The first 100k wave medians were 3,646, 2,838 and 2,892 ms respectively. The second 100k wave medians were 3,286, 2,439 and 2,707 ms. The third rotation after the builds completed measured 4,635, 3,358 and 3,384 ms. All three favored shared traversal alone for this case. The eight-lens and eight-mirror scenes use the existing verified route, bypassing this search. Their variation provides a control for timing noise. In particular, the 1M mirror baseline ranged from 59 to 393 ms across the three rotation medians. Differences on these controls cannot be attributed reliably to the new traversal.

The stock wave case launches 5,100 rays. The 100k cases scale all six sources as in the [confocal study](confocal.md), retaining hardware, grating and splits. Geometric mode disables waves. The wave case adds four differential rays per Gaussian launch. All builds in all three rotations matched the previously saved output digests for all cases, including ordered detector columns, selected counters and powers, and blocker tallies.

## Isolated search cost

The [replay benchmark](bvh_replay.py) captured 16,384 contiguous queries from each of 36 native searches during the 100k wave trace. The window moves between calls to sample different beamlet roles. It verifies the inputs, distances, object IDs and clipping masks across builds and checks the replayed results against the captured outputs. The trace uses ten workers to prepare the data. Each replay forces one worker and times only the 589,824 native queries, excluding capture and hashing.

| Median of 18 rotations | Baseline | Shared | Shared + cache |
|---|---:|---:|---:|
| Search time | 143.50 ms | 67.46 ms | 68.39 ms |

Shared traversal made these queries 2.13× faster. The cache reduced tree walks but added 0.93 ms to the median in this sample. The overlapping ranges of observed times and small difference support no claim of additional speedup from caching.

## Candidate lists

The first ray group on each worker takes the ordinary indexed path. For each subsequent complete group, the previous hit proposes an object. Every ray must hit that object independently, giving an upper bound on its nearest distance. The union of these segments, extended by the tie tolerance and padded for roundoff, bounds the search. One depth-first traversal selects overlapping leaves. The same [object extents](../native/index_bounds.h) used to build the index refine their contents. Exact tests still resolve distance and index ties, optics and solid bodies.

The cache holds a single candidate list per worker in a single search call. It expands each axis by a quarter of the packet span, clamped to 0.25–2 mm. It keeps the proposed object in the list so the next proposal may change. Only complete containment permits reuse. Each packet checks candidates against its own bounds before testing competitors. No optical result is cached.

The following counts come from a separate diagnostic build with per-worker counters around the packet search, list reuse and tree walk. The measured binaries omit that instrumentation. Reuse is the fraction of list requests that reused the existing list. A packet that misses the proposal can fail before requesting a list. Ordinary traversal on the first group, residual lanes and retries is outside these counts.

| 100k case | Attempts | Completed | Reused lists | Packet tree walks | Reuse |
|---|---:|---:|---:|---:|---:|
| Confocal geometric | 129,309 | 129,267 | 128,524 | 743 | 99.43% |
| Confocal wave | 538,847 | 538,787 | 537,397 | 1,390 | 99.74% |

The coupled path still tests about 4.5 competing objects per completed packet, each against 32 lanes. A high cache hit rate removes the small packet tree walk while retaining that lane work. A useful next measurement would isolate the cost of rival optics, lens edges and hardware separately.

## Fallbacks and checks

The optimization requires a culled, indexed single geometry, at least 1,024 rows, at most 256 packed objects, and no monitor tie buffers. Incomplete groups, unbounded proposals, possible earlier aperture clips and lists exceeding 32 candidates return to the ordinary path. On overflow the partial cache is invalidated. [Tests](../tests/physics/test_shared_bvh.py) exercise clip masks and dense flags, a late competing hit, ties, bodies, escape, varying worker counts, residual lanes and cache overflow against exhaustive or closed-form results.

## Reproduction

Run from dev_tracing. The local extensions under build/tracing are ignored by Git. Each must be built with the same Python adapter ABI. The baseline is f021f7f. Shared uses the packet search with a fresh list for each swept box. Cache adds expanded regions, containment and per-packet refinement.

```sh
export OPTOMECH_NUM_THREADS=10
d=build/tracing/bvh
compare_bvh() {
  uv run --locked python benchmarks/packet_simd.py \
    --build baseline "$d"/baseline/*.so --build shared "$d"/shared/*.so --build cache "$d"/cache/*.so "$@"
}
compare_bvh --cases long-hits mirrors confocal_geometric confocal_spectrometer --rays 100000 --repeats 6
compare_bvh --cases long-hits mirrors --rays 1000000 2000000 --repeats 6
compare_bvh --cases confocal_spectrometer --rays 5100 --repeats 6
compare_bvh --cases confocal_search --rays 100000 --repeats 18
uv run --locked pytest -q tests/physics/test_shared_bvh.py
```
