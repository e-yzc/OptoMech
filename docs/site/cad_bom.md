# From a parts list to a STEP assembly

The [two-camera beam expander](beam_expander.html) has 31 parts on its bill of materials. Open the STEP assembly in a CAD viewer and you'll find 35 bodies. To account for the difference, start with the camera in the reflected arm.

## One camera, two bodies

Save [beam_expander.yaml](beam_expander.yaml) in an empty directory. With [uv](https://docs.astral.sh/uv/) installed, run these commands there. The CAD extra supplies the solid modeller. The first run downloads it.

```sh
uvx --python 3.12 --from "optomech[cad]==0.1.0" optomech bom beam_expander.yaml > parts.json
uvx --python 3.12 --from "optomech[cad]==0.1.0" optomech step beam_expander.yaml --no-vendor --no-holes -o bench.step > step.json
```

Find `CS165MU/M` in `parts.json`. Its `quantity` is two and `used_by` lists both cameras. Now search the `bodies` array in `step.json` for `cam_reflected`. Two entries carry the same camera part number.

- `cam_reflected CS165MU/M` is the detector. Its sensor plane is at x = 400 mm.
- `cam_reflected camera body CS165MU/M` is the housing. Its mounting tap puts the post axis at x = 396.96 mm.

The drawing cuts away the housing and holder to show the thread adapter and the length of post inside the holder. The adapter sits inside the camera tap. Adding its 10 mm length to the height of the stack would put the beam well off the sensor.

## Check the height against the trace

```sh
uvx --python 3.12 --from "optomech[cad]==0.1.0" optomech trace beam_expander.yaml > trace.json
```

The sensor centre is 23.62 mm above the bottom of the camera. To put it on the 75 mm beam axis, the top of the post must be **75 − 23.62 = 51.38 mm** above the breadboard. The 10 mm base and 30 mm holder leave 11.38 mm of post exposed. Of the 30 mm post, **18.62 mm** should sit inside the holder.

In `trace.json`, find `cam_reflected` under `mechanics.assemblies`. Check `post_inserted_mm` against that result and `post_position_mm` against the mounting tap. The second coordinate is y = 100 mm.

## Count the whole bench

Sum `quantity` across the 13 rows of `items` in the bill of materials. Compare the sum with `total_parts`, then count the entries in `step.json` under `bodies`. This avoids counting the parent assembly in a CAD viewer.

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

The two remaining bodies are `HeNe laser box` and `HeNe laser stand`. The scene gives the source a rectangular envelope. OptoMech models the support under it and flags the box in `not_in_catalog`. Choose a laser and a support before ordering. All 13 catalog rows are `unpriced` here, so `total_cost_usd` is unknown.

The trace reports no collisions. Check `mechanics.collision_bodies` to see what it tested. This run used 26 modelled hardware bodies and no vendor solids. The STEP export uses simplified hardware (`--no-vendor`) and omits breadboard holes (`--no-holes`). Verify the tap, thread engagement, bolt positions and clearances against current vendor drawings and detailed solids before building.
