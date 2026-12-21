# Finding the dark fringe in a Michelson interferometer

Move one mirror by a quarter of a wavelength and the camera should go from bright to dark. If you follow the rays in the drawing, though, they still take the same two paths back to the camera.

The cube splits a 633 nm beam into two arms, each 100 mm long. The returns add constructively at the camera with the mirrors in their starting positions. Moving M1 by a distance Δx changes the round trip by 2Δx. To introduce a phase difference of π, we need **Δx = 633 nm / 4 ≈ 158 nm**.

## Let the optimizer find the minimum

The scene lets M1 move up to 300 nm either way along x. Its target is zero power at the camera port. From the [repository root](index.html#run-a-scene), run the following commands. Use a fresh output filename if you already have a `dark.yaml` you want to keep.

```sh
uv run optomech trace examples/michelson.yaml
uv run optomech optimize examples/michelson.yaml -o dark.yaml
uv run optomech trace dark.yaml
```

In the solution, M1 moves from 200 mm to 200.000158 mm. Under `detectors.cam` you'll find two readings for the same camera, both expressed here as fractions of the input power.

| Reading | Equal arms | After moving M1 |
| --- | ---: | ---: |
| `wave.port_power` | 0.874764 | 0.0000054 |
| `power` | 0.437382 | 0.437382 |

The geometric reading, `power`, adds the powers carried by the arriving rays. It gives the same answer at both ends of the fringe. For interference use **`wave.port_power`**. OptoMech adds the returning fields with their relative phase before calculating this power. As the camera port goes dark, the light leaves through the port facing the source.

Repeating the trace with `uv run optomech trace dark.yaml --rays 3000` gives the same dark reading to the precision shown. On a real bench the depth of the minimum also depends on how well the beams overlap and how steady the path difference is during the exposure.
