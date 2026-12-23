# A small tilt of the fold mirror

The two lenses expand a 1.5 mm beam to about 3 mm. Both cameras see the expanded beam, and both are 200 mm from M1 along the folded paths. A small turn of M1 should move the spots by the same distance on the two sensors. The sign takes a little more thought.

A mirror rotation of 0.1° turns the reflected beam by 0.2°. At either camera we'd therefore expect a displacement of about **200 mm × tan(0.2°) = 0.698 mm**.

## Which way does each spot move?

From the [OptoMech directory](index.html#run-a-scene), trace the original layout and make a working copy.

```sh
uv run optomech trace examples/beam_expander.yaml
cp examples/beam_expander.yaml tilted.yaml
```

Find M1 in `tilted.yaml` and change its `yaw_deg` from `135` to `135.1`. Leave the beamsplitter and cameras where they are.

```sh
uv run optomech trace tilted.yaml
```

Under `detectors`, the first number in `centroid_mm` is the horizontal position relative to the centre of that sensor. Here are the simulated readings with the original 300 rays.

| Camera | Before (mm) | After (mm) | Change (mm) |
| --- | ---: | ---: | ---: |
| `cam_transmitted` | +0.0015 | +0.6996 | +0.6981 |
| `cam_reflected` | −0.0015 | −0.6996 | −0.6981 |

The transmitted beam travels straight through the cube. The other beam undergoes one more reflection, reversing the horizontal displacement in the second camera's coordinates.

The tiny initial offset is worth checking before you adjust anything else. Repeat both traces with `--rays 3000`. As the sampling gets finer, the initial centroids approach zero while the change stays close to 0.698 mm.

You can use the same scene to [compare the parts list with the STEP assembly](cad_bom.html).
