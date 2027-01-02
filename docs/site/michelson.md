# Michelson interferometer port power

A beamsplitter cube divides a 633 nm beam between two 100 mm arms. At equal arm lengths the returning fields interfere constructively at the camera. The optimization varies the position of mirror M1 to minimize camera port power.

A displacement Δx of M1 changes the round-trip optical path by 2Δx. A phase change of π therefore requires **Δx = 633 nm / 4 ≈ 158 nm**.

## Optimize the mirror position

The allowed displacement of M1 is ±300 nm along x. Run the commands from the [repository root](index.md#run-a-scene). The optimizer overwrites `dark.yaml` if it exists.

```sh
uv run optomech trace examples/michelson.yaml
uv run optomech optimize examples/michelson.yaml -o dark.yaml
uv run optomech trace dark.yaml
```

<figure>
<a href="figures/michelson-merit.png"><img src="figures/michelson-merit.png" alt="Optimizer history and M1 translation of 0.000158 mm at the camera port minimum" /></a>
<figcaption><span>Camera port power after a 158 nm displacement of M1</span><a href="figures/michelson-merit.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Coherent and geometric power

The optimized x coordinate of M1 is 200.000158 mm, compared with 200 mm initially. Both readings under `detectors.cam` are fractions of the input power.

| Reading | Equal arms | After moving M1 |
| --- | ---: | ---: |
| `wave.port_power` | 0.874764 | 0.0000054 |
| `power` | 0.437382 | 0.437382 |

`wave.port_power` includes the relative phase of the returning fields. Destructive interference at the camera redirects light towards the source port. The geometric reading `power` sums individual ray powers and remains constant as the relative phase changes.

`uv run optomech trace dark.yaml --rays 3000` reproduces the minimum to the precision shown. In an experiment, spatial overlap and path length stability during the exposure also limit the extinction.
