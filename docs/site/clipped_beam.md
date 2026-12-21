# Where does the beam get clipped?

The beam runs 75 mm above the breadboard. The centre of the mirror is at 130 mm. There's plenty of room for the beam to pass underneath, yet the mirror assembly accounts for the largest loss in this setup.

We can estimate the loss at the lens first. The source illuminates a uniform disc 26 mm across. The retaining ring of the LMR1/M mount leaves a 22.9 mm opening. From the ratio of the two areas, we'd expect the ring to block **1 − (22.9 / 26)² ≈ 22.4%** of the launched power.

From the [repository root](index.html#run-a-scene), run the example with its original 600 rays and then with 3,000.

```sh
uv run optomech trace examples/clipped_beam.yaml
uv run optomech trace examples/clipped_beam.yaml --rays 3000
```

Look up the two part numbers under `blocked`. Both percentages refer to the power launched by the source.

| Part | 600 rays | 3,000 rays |
| --- | ---: | ---: |
| LMR1/M lens mount | 22.50% | 22.43% |
| TR75/M mirror post | 28.72% | 28.54% |

The TR75/M is the post holding up the mirror. In the side view, follow the beam past the focus as it expands again. At the post, the chief ray passes above the holder, which ends at 40 mm, and below the mirror mount, which starts at 104.6 mm. It hits the exposed post.

## Accounting for the rest of the power

Subtracting the two blocked fractions leaves about 49%. Only 42.3% reaches the screen. The uncoated lens reflects some light at each face. There's also a small loss at the lens bezel. You'll find it in `diagnostics` because the lens itself has a slightly smaller clear aperture than the retaining ring.

The post can stand there without touching any other piece of hardware. That's why a search for mechanical overlaps in `collisions` can miss the whole problem. To check what geometry the collision calculation used, look at `mechanics.collision_bodies.mode`. The lightweight installation uses simplified shapes. Even with solid models, check the actual supports and clearances before building.
