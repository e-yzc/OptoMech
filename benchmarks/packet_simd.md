# SIMD in non-sequential packets

The [packet tracer](packet_tracing.md) now processes pairs of rays with double-precision NEON or SSE2 instructions. On the Apple M5, SIMD reduced the time for a million rays by **30.3% through eight lenses** and **27.6% through eight mirrors**. These gains are relative to the previous packet implementation. Earlier measurements of the original per-bounce tracer came from different runs.

## Cumulative changes

Median elapsed milliseconds per warm trace, including launch and detector array construction. Each column adds one change to the preceding build. The [raw results](packet_simd_m5.json) contain every sample, CPU timings, extension hashes and checked output digests.

| Scene | Launches | Scalar packets | Intersections | Refraction | Reflection | Plane roots | Overall speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight lenses | 100k | 20.81 | 17.88 | 15.75 | 16.09 | 15.02 | 1.39× |
| Eight lenses | 1M | 226.38 | 191.55 | 167.52 | 164.04 | 157.69 | 1.44× |
| Eight lenses | 2M | 498.37 | 430.96 | 376.91 | 367.30 | 354.82 | 1.40× |
| Eight mirrors | 100k | 11.34 | 9.75 | 10.08 | 8.97 | 8.68 | 1.31× |
| Eight mirrors | 1M | 125.19 | 107.30 | 108.60 | 97.47 | 90.63 | 1.38× |
| Eight mirrors | 2M | 296.55 | 257.49 | 256.89 | 235.44 | 221.17 | 1.34× |

At 1M the intersection change saved 34.83 ms on lenses and 17.89 ms on mirrors. Refraction saved another 24.03 ms on lenses. The mirror-specific response saved 11.13 ms on mirrors. Treat small changes on the unrelated scene as timing variation. Both scenes contain flat faces, so the plane specialization applies to both.

Total CPU milliseconds across all threads at 1M fell from 1,661 to 1,051 for lenses and from 771 to 474 for mirrors. The reductions in CPU time support the wall-clock result even as scheduling changes.

## Accuracy and scope

The [SIMD kernels](../native/transport_simd.h) reuse the scalar coordinate transforms, stable quadratic roots, Snell transmission and unpolarized Fresnel functions. The plane specialization evaluates the same non-degenerate root with the original sign choice. The nearest positive root must land inside the projected aperture. The [packet search](../native/transport_packet.h) still checks other candidate objects and tie order before applying the response. Competing surfaces use their ordinary scalar tests.

The response kernel requires a verified route without polarization, ghosts or segment recording. A pair must have compatible wavelength and incidence. Mixed pairs, TIR, medium mismatch, odd tails, complex mirror coatings and unsupported surface geometries keep the scalar fallbacks. Accumulation order and per-ray path IDs are unchanged. The measurements cover the two geometric scenes only.

All 30 build/scene/size combinations passed the optical checks. Every warm-up digest matched both the scalar build in the same run and the saved reference from the previous packet study. The digest covers detector columns in launch order plus the counters and powers listed in [hit_digest](large_traces.py). Timed repetitions exclude validation. [Tests](../tests/physics/test_packet_transport.py) also compare with exhaustive scalar search, including reverse refraction, a coated window, a single lane undergoing total internal reflection, wrong-medium diagnostics, mixed wavelengths and odd counts.

## Reproduction

The host was an Apple M5 with ten workers, macOS 26.5.2 and CPython 3.12.13. The [comparison script](packet_simd.py) loads each saved extension in a separate persistent child process. Only one child traces at a time. Each child makes one checked warm-up call per case and size. Ten rounds rotate the starting build so each goes first twice. Elapsed time and process CPU time exclude setup, IPC, validation and releasing the returned object. Absolute times varied across preliminary runs, so compare builds within the same rotation.

Run from the development worktree with the locally saved extensions. These binaries are ignored by Git. To compare future revisions, save the installed extension after each locked build and pass its path with a distinct label. The builds must share the Python adapter ABI.

```sh
OPTOMECH_NUM_THREADS=10 uv run --locked python benchmarks/packet_simd.py \
  --build scalar build/tracing/scalar/*.so \
  --build intersections build/tracing/intersections/*.so \
  --build refraction build/tracing/refraction/*.so \
  --build reflection build/tracing/reflection/*.so \
  --build planes build/tracing/planes/*.so \
  --repeats 10 > build/tracing/repeat.json
uv run --locked pytest -q tests/physics/test_packet_transport.py
```

The arm64 object contains packed double-precision division and square root instructions. The scalar fallback and x86-64 SSE2 configuration passed compile checks. Runtime measurements and byte-level parity apply to arm64 here.
