# Eight lenses and eight mirrors

This experiment uses the non-sequential Python trace with detector hits and `record_segments=False`. The eight-lens train from [large traces](large_traces.md) has 16 refracting faces and a detector. The new mirror train uses four pairs of parallel flats. Each pair turns the beam from +x to +y and back. All eight mirrors reflect 98% of incident power. Nine 30 mm legs give a 270 mm optical path in air. Both cases use a deterministic 4 mm collimated pupil at 587.6 nm.

## Results

Warm milliseconds per trace on an Apple M5 with 10 workers, CPython 3.12.13 and NumPy 2.4.6. The [individual timings](packet_tracing_m5.json) include the separate profiling passes at 100k and 1M. The baseline is a fresh run of the native extension from `08f9e72`. The earlier study had more concurrent host activity. Use this experiment's baseline for these comparisons.

| Scene | Launches | Baseline ms | Final ms | Speedup | Peak MiB before → after |
|---|---:|---:|---:|---:|---:|
| Eight lenses | 100k | 159.0 | 19.6 | 8.1× | 127 → 107 |
| Eight lenses | 1M | 1,219.8 | 199.9 | 6.1× | 657 → 450 |
| Eight lenses | 2M | 2,058.4 | 395.7 | 5.2× | 1,252 → 836 |
| Eight mirrors | 100k | 49.7 | 11.1 | 4.5× | 111 → 81 |
| Eight mirrors | 1M | 413.3 | 112.3 | 3.7× | 632 → 428 |
| Eight mirrors | 2M | 709.7 | 229.6 | 3.1× | 1,221 → 811 |

Each change builds on the preceding one. Ratios in this table use the original baseline. Background tests overlapped the first baseline. The two-million-ray comparison ran separately in reverse order. Scheduler noise affects small differences, particularly at 100k.

| Native changes through this stage | 1M lenses ms | vs base | 1M mirrors ms | vs base |
|---|---:|---:|---:|---:|
| Original | 1,219.8 | 1.00× | 413.3 | 1.00× |
| Packet search | 482.2 | 2.53× | 238.6 | 1.73× |
| Trace successive bounces in each packet | 244.9 | 4.98× | 119.6 | 3.46× |
| Direct detector columns | 242.0 | 5.04× | 112.3 | 3.68× |
| Reject unreachable lens edges | 199.9 | 6.10× | 112.3 | 3.68× |

After the suite and package builds finished, I repeated all five builds in reverse order at 1M. Absolute times varied substantially. The lens median went from 1,993 to 365 ms (5.47×), and the mirror median from 632 to 169 ms (3.74×). All ten detector and tally digests matched the baseline. The raw file includes these runs under `reverse_order_repeat`. Treat small timing differences between consecutive stages as inconclusive. In particular the direct column change reduced peak memory consistently but slowed the lens case in the repeat.

The first two changes saved most of the time. Direct columns primarily reduced memory by removing the intermediate array of hit objects. The last stage also defers column allocation until the first packet reaches the detector. Mirrors have no lens edges, so their near-identical final two timings serve as a control.

## How it works

[Packet search](../native/transport_packet.h) intersects the proposed face separately for every ray. A box enclosing all starting points and candidate hits contains every straight segment. Other objects outside the box cannot intervene. The bounds include near-aperture misses for clipping. A circular edge can also be skipped when the entire box projects strictly inside its cylinder. Overlapping candidates still use the original intersection and tie rules. A miss, clip or competing hit returns the packet to the regular search.

The broad phase currently targets 6–64 packed surfaces composed of refractors, mirrors, lens edges and detectors, at least 1,024 launches, enabled culling and no hardware bodies. The faster multi-bounce route additionally requires scalar hits without segments, ghosts, streaming budgets, image sinks or wave and special tally requirements. It verifies the proposed route for every packet. A divergent route discards provisional results and restarts the regular scheduler. Late divergence can therefore add work. The ordinary scheduler can still use packet search for eligible bounces. The code preserves per-bounce launch order when summing power, including the final partial tile.

## Reproduction and numerical checks

Run from the worktree root with the locked development build. For a baseline comparison run this same benchmark script against the original engine in a separate checkout. Each case uses a fresh process, one warm-up and the median of five calls at 100k and 1M or three at 2M. The measured interval includes launch, traversal and result construction. Scene preparation, checks and profiling are outside it.

```sh
uv sync --locked
mkdir -p build
export OPTOMECH_NUM_THREADS=10
uv run --locked python benchmarks/large_traces.py --cases long-hits mirrors --profile build/packet > build/packet.json
uv run --locked python benchmarks/large_traces.py --cases long-hits mirrors --rays 2000000 --repeats 3 > build/packet-2m.json
uv run --locked pytest -q tests/physics/test_packet_transport.py
```

Separate before/after passes produced identical SHA-256 digests at all six sizes and scenes. The digest covers every detector column, surface counts, hit and clipped power, escapes, internal reflections and bounce-limit counts. Exact bytes are a same-platform check. Independently, ordered and non-sequential lens results matched exactly on all seven compared values per ray. Mirror checks cover all nine hit counts, IDs, direction, power and OPL. Maximum mirror OPL error was below 1e−10 mm. [Regression tests](../tests/physics/test_packet_transport.py) also compare with exhaustive search across thread counts, clipping, competing and coincident detectors, history modes and bounce limits.

A 100× single trace would require about 12.2 ms for the million-ray lens case and 4.1 ms for the mirrors on this baseline. Both remain outside the measured range. The next profiling targets are the repeated face tests and surface response within confirmed packets, followed by launch and Python result assembly. These results do not predict performance for splitting, hardware-heavy or strongly divergent paths.
