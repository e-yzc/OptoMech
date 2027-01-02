# From a parts list to a STEP assembly

The [two-camera beam expander](beam_expander.md) contains 31 catalog units and 35 STEP bodies. Each camera contributes a separate detector and housing. The laser enclosure and its stand add two more bodies without catalog entries.

## Camera geometry and mounting tap

Use the [checkout](index.md#run-a-scene) with its default CAD dependencies. Run these commands from the repository root.

```sh
uv run optomech bom examples/beam_expander.yaml > parts.json
uv run optomech step examples/beam_expander.yaml --no-vendor --no-holes -o bench.step > step.json
```

In `parts.json`, the `CS165MU/M` entry has a `quantity` of two and lists both cameras under `used_by`. In `step.json`, the `bodies` array contains two entries for `cam_reflected` with this part number.

- `cam_reflected CS165MU/M` is the detector. Its sensor plane is at x = 400 mm.
- `cam_reflected camera body CS165MU/M` is the housing. Its mounting tap puts the post axis at x = 396.96 mm.

The section view shows the thread adapter inside the camera tap and the post inside its holder. The adapter fits entirely within the tap, so its 10 mm length does not increase the stack height.

<figure>
<a href="figures/beam_expander-camera.png"><img src="figures/beam_expander-camera.png" alt="Mounting panel listing the thread adapter, post, holder and base for cam_reflected" /></a>
<figcaption><span>Installed supports for the reflected camera</span><a href="figures/beam_expander-camera.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Post insertion depth

```sh
uv run optomech trace examples/beam_expander.yaml --cad > trace.json
```

The sensor centre is 23.62 mm above the bottom of the camera. To put it on the 75 mm beam axis, the top of the post must be **75 − 23.62 = 51.38 mm** above the breadboard. The 10 mm base and 30 mm holder leave 11.38 mm of post exposed. Of the 30 mm post, **18.62 mm** should sit inside the holder.

In `trace.json`, find `cam_reflected` under `mechanics.assemblies`. Check `post_inserted_mm` against that result and `post_position_mm` against the mounting tap. The second coordinate is y = 100 mm.

## Catalog quantities and STEP body counts

Sum `quantity` across the 13 rows in `items` and compare the result with `total_parts`. Count the entries in `bodies` in the STEP report, excluding the parent assembly.

| Component | Catalog units | STEP bodies |
| --- | ---: | ---: |
| Breadboard | 1 | 1 |
| Two lenses, mirror and cube | 4 | 4 |
| Mounts for those four optics | 4 | 4 |
| Cameras | 2 | 4 |
| Thread adapters | 2 | 2 |
| Six posts, six holders and six bases | 18 | 18 |
| Laser box and stand | 0 | 2 |
| **Total** | **31** | **35** |

The two uncatalogued bodies are `HeNe laser box` and `HeNe laser stand`. The scene gives the source a rectangular envelope. OptoMech models the support under it and flags the box in `not_in_catalog`. Choose a laser and a support before ordering. All 13 catalog rows are `unpriced` here, so `total_cost_usd` is unknown.

The solid check returns `collisions: []`. In `mechanics.collision_bodies`, the report lists 26 modelled hardware bodies and no vendor solids. The STEP export uses simplified hardware (`--no-vendor`) and omits breadboard holes (`--no-holes`). Verify the tap, thread engagement, bolt positions and clearances against current vendor drawings and detailed solids before building.
