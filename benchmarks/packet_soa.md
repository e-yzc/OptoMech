# Persistent ray packets on Apple M5

At one million launches, warm non-sequential traces took **100.4 ms through eight lenses** and **60.0 ms through eight mirrors**. Both times fell by about one third relative to the [previous SIMD build](packet_simd.md). Storing the packet in columns alone made the lens trace slower at this size. The main saving came from using those columns to check competing surfaces in pairs.

## Cumulative changes

Median wall time in milliseconds, including ray launch and construction of detector arrays. Each column adds one change. The last column divides the initial time by the final time. [Raw data](packet_soa_m5.json) include all wall and process CPU samples, extension hashes, optical checks and output digests.

| Scene | Launches | Previous SIMD | Persistent columns | Shared path | Paired competitor checks | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Eight mirrors | 100,000 | 8.54 | 8.72 | 8.58 | 5.97 | 1.43× |
| Eight mirrors | 1,000,000 | 89.23 | 88.20 | 90.45 | 59.96 | 1.49× |
| Eight mirrors | 2,000,000 | 176.81 | 176.95 | 173.39 | 122.12 | 1.45× |
| Eight lenses | 100,000 | 15.06 | 15.23 | 15.32 | 10.75 | 1.40× |
| Eight lenses | 1,000,000 | 150.30 | 158.98 | 152.52 | 100.44 | 1.50× |
| Eight lenses | 2,000,000 | 328.77 | 333.61 | 333.50 | 226.68 | 1.45× |
| Confocal with wave tracing | 5,100 | 146.65 | 146.63 | 146.65 | 146.74 | 1.00× |
| Confocal geometric | 100,000 | 490.96 | 493.58 | 498.96 | 499.70 | 0.98× |
| Confocal geometric | 1,000,000 | 8,440.47 | 7,275.04 | 7,497.08 | 7,518.74 | 1.12× |
| Confocal geometric | 2,000,000 | 13,933.17 | 14,493.24 | 13,632.94 | 13,815.66 | 1.01× |

1. [Persistent columns](../native/transport_packet.h) transpose up to 128 rays once on entry to a verified route. Position, direction, refractive index, power and optical path length stay in double-precision arrays. [SIMD kernels](../native/transport_simd.h) load and store adjacent pairs across successive faces. Original ray IDs and wavelengths remain available at detection.
2. The tracer updates the path identifier and its bias once per face for a packet with identical initial path seeds. Different seeds or any divergence return to the ordinary scheduler. Per-ray optical path length still advances independently.
3. An overlapping bounding box can belong to a face the packet just left. The tracer now evaluates the nearest valid root on the infinite plane or quadric in pairs. It skips a pair only if neither ray can cross by the proposed distance. From the first possible crossing onward, scalar tests handle ties, apertures and clipping. Odd tails, edges, toroids and higher aspheres retain scalar checks.

## Confocal spectrometer

The [showcase scene](../examples/showcase/confocal_spectrometer.yaml) exercises the general bounce loop. At its original 5,100 launches, the benchmark keeps the Gaussian wave calculation enabled. There are 3,600 laser rays and 300 rays for each of five emission lines. The camera received 5,100 hits, the two power monitors 3,600 each and the spectrum detector 1,850. The spectrum includes some 532 nm laser light.

For the larger **geometric** runs, the benchmark explicitly disables wave propagation, keeps hardware blocking and splitting, and scales each emission line to the nearest integer to N/17. The laser takes the remainder. Both modes omit segment history and check all four detectors. These counts refer to launched rays, before branching.

The geometric profile at 100k launches spent 616 of 632 ms in the bounce loop, including 372 ms in nearest-object searches. The native transport entry returned in about a microsecond. This scene bypasses the verified packet route. Treat differences among its builds as run-to-run variation. For example, individual 1M measurements across builds ranged from 6.91 to 10.14 seconds. Accelerating this scene will require work on the general search and branching path.

## Accuracy and measurement

All four builds matched byte for byte on the [hashed outputs](large_traces.py) for every case and launch count. These cover ordered detector columns, selected surface counters and powers, escape and reflection counts, and blocker counts and powers where present. The six lens and mirror digests also match the previous SIMD study. The lens check compares against ordered tracing. The mirror check uses a 270 mm path in air and eight reflections at 98% reflectance. [Regression tests](../tests/physics/test_packet_transport.py) compare with exhaustive traversal, including a tilted detector that intercepts only one ray in the final pair or odd tail.

The host ran macOS 26.5.2 on Apple M5 with CPython 3.12.13 and ten workers. Each extension ran in its own persistent process, one tracing at a time. After a checked warm-up per build and case, the starting build rotated each round. Lenses, mirrors and stock confocal used eight rounds. Scaled confocal used four. Setup, validation, process communication and result disposal fall outside the timed region. The separate profile includes profiler overhead.

## Reproduction

Run from the development worktree. The saved native extensions under build/tracing are local ignored files. For future revisions, save the installed extension after each locked build and pass each compatible binary to the [comparison script](packet_simd.py) with a distinct label.

```sh
export OPTOMECH_NUM_THREADS=10
compare_packets() {
  uv run --locked python benchmarks/packet_simd.py \
    --build simd build/tracing/planes/*.so \
    --build soa build/tracing/soa/*.so \
    --build route build/tracing/route/*.so \
    --build prefix build/tracing/prefix/*.so "$@"
}
compare_packets --cases long-hits mirrors --rays 100000 1000000 2000000 --repeats 8
compare_packets --cases confocal_spectrometer --rays 5100 --repeats 8
compare_packets --cases confocal_geometric --rays 100000 1000000 2000000 --repeats 4
uv run --locked pytest -q tests/physics/test_packet_transport.py
```

With only the current build, use the standalone benchmark.

```sh
uv run --locked python benchmarks/large_traces.py --cases confocal_spectrometer --rays 5100
uv run --locked python benchmarks/large_traces.py --cases long-hits mirrors confocal_geometric --rays 100000 1000000 --profile build/packet
```
