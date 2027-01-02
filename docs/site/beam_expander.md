# Spot displacement due to fold mirror rotation

A two-lens beam expander increases the beam diameter from 1.5 mm to approximately 3 mm. Mirror M1 directs the beam into a beamsplitter cube. Both cameras are 200 mm from M1 along their respective paths.

Increasing the yaw of M1 by 0.1° rotates the reflected beam by 0.2°. The predicted displacement at each sensor is **200 mm × tan(0.2°) = 0.698 mm**. The extra reflection in the cube reverses the sign of the horizontal displacement at the reflected port.

## Compare detector centroids

From the [OptoMech directory](index.md#run-a-scene), trace the original layout and make a working copy.

```sh
uv run optomech trace examples/beam_expander.yaml
cp examples/beam_expander.yaml tilted.yaml
```

<figure>
<a href="../../examples/showcase/images/beam_expander_3d.png"><img src="../../examples/showcase/images/beam_expander_3d.png" alt="Mounted two-camera beam expander with M1 selected and the initial yaw visible in Properties" /></a>
<figcaption><span>M1 at the initial yaw of 135°</span><a href="../../examples/showcase/images/beam_expander_3d.png">Full-size screenshot ↗</a></figcaption>
</figure>

Find M1 in `tilted.yaml` and change its `yaw_deg` from `135` to `135.1`. Leave the beamsplitter and cameras where they are.

```sh
uv run optomech trace tilted.yaml
```

For each entry in `detectors`, subtract the initial `centroid_mm[0]` from the final value. The x coordinate is relative to the centre of each sensor. Both traces below use 300 rays.

| Camera | Before (mm) | After (mm) | Change (mm) |
| --- | ---: | ---: | ---: |
| `cam_transmitted` | +0.0015 | +0.6996 | +0.6981 |
| `cam_reflected` | −0.0015 | −0.6996 | −0.6981 |

## Sampling error

Repeat both traces with `--rays 3000`. The initial centroids approach zero with finer sampling. The displacement remains approximately ±0.698 mm.

The [STEP assembly example](cad_bom.md) uses the same bench.
