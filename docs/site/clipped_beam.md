# Beam clipping by a lens mount and a mirror post

A 26 mm diameter beam propagates 75 mm above the breadboard. The beam clears the mirror centred at 130 mm but intersects its TR75/M support post. The post accounts for the largest power loss in this trace.

The LMR1/M retaining ring has a 22.9 mm clear aperture. For a centred beam with uniform irradiance, the expected fraction of launched power blocked by the ring is **1 − (22.9 / 26)² ≈ 22.4%**.

## Blocked power by component

From the [repository root](index.md#run-a-scene), run the example with its original 600 rays and then with 3,000.

```sh
uv run optomech trace examples/clipped_beam.yaml
uv run optomech trace examples/clipped_beam.yaml --rays 3000
```

Look up the two part numbers under `blocked`. Both percentages refer to the power launched by the source.

| Part | 600 rays | 3,000 rays |
| --- | ---: | ---: |
| LMR1/M lens mount | 22.50% | 22.43% |
| TR75/M mirror post | 28.72% | 28.54% |

In the side view, the chief ray intersects the exposed section of the TR75/M post between the top of the holder at 40 mm and the bottom of the mirror mount at 104.6 mm.

<figure>
<a href="figures/clipped_beam-post.png"><img src="figures/clipped_beam-post.png" alt="Beam intersecting the exposed post below high_mirror in 3D and the corresponding gap in the screen irradiance" /></a>
<figcaption><span>Post obstruction and screen irradiance at 600 rays</span><a href="figures/clipped_beam-post.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Detector power and optical losses

At 3,000 rays, the two obstructions account for 50.97% of the launched power. The screen receives about 42.3%. Fresnel reflections at both uncoated lens surfaces and clipping at the lens bezel account for the remaining loss. The lens aperture is slightly smaller than the retaining ring opening, so the trace reports the bezel loss in `diagnostics`.

`blocked` reports ray intersections with hardware. `collisions` reports overlaps between mechanical components when requested. A post can obstruct the beam even when `collisions` is empty. Use `--collisions` for approximate shapes or `--cad` for solids and check `mechanics.collision_bodies.mode` in the report.
