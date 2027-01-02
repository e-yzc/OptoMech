# Bench tracing and optimization from the command line

`optomech trace` reports ray paths, obstructions, detector readings and mounting geometry. `optomech detectors` returns a shorter report for comparing sensor readings. Add `--hits` to include individual detector hits.

Run these commands from the repository root with `optomech` on your path, or substitute `uv run optomech` in a checkout. Use the CAD distribution for solid checks and STEP export. The examples write new files in the current directory. Keep the JSON reports separate from the YAML designs.

## Identify blocked and clipped rays

```sh
optomech trace examples/clipped_beam.yaml > clipped.json
optomech detectors examples/clipped_beam.yaml --hits > hits.json
```

In [clipped_beam.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/clipped_beam.yaml), `detectors.screen.rays` records 276 hits from 600 launches. The `blocked` entries in `clipped.json` identify the two hardware obstructions.

| Where the ray ends | Rays |
| --- | ---: |
| TR75/M post under `high_mirror` | 188 |
| LMR1/M mount on `L1` | 135 |
| Outside the clear aperture of `L1` | 1 |
| Screen | 276 |

`diagnostics` accounts for the single ray clipped at the lens aperture. The [side view](clipped_beam.md) shows where the post intercepts the chief ray. `hits.json` contains only rays that reach the screen.

The screen receives 46% of the launched rays and about 42.2% of the launched power. Use `power` for throughput. Ray weights include interface losses, and a beamsplitter can direct portions of one ray's power to both outputs.

## Minimize the larger of two field radii

[Two bundles of three rays](https://github.com/e-yzc/OptoMech/blob/main/examples/worst_field.yaml) form images 4 mm apart on the sensor. The combined RMS radius of about 2.02 mm is dominated by that separation. Grouping hits by source gives a separate radius about each image centroid at the same sensor position.

```sh
optomech detectors examples/worst_field.yaml
optomech optimize examples/worst_field.yaml -o focus.yaml > fit.json
optomech detectors focus.yaml
```

Read `detectors.camera.by_source` in both detector reports. Each radius is measured around that field's own centroid.

| Camera z (mm) | Near RMS (mm) | Far RMS (mm) |
| ---: | ---: | ---: |
| 10.0000 | 0.163299 | 0.326599 |
| 10.6667 | 0.217734 | 0.217729 |

The `optimize` block sets `group_by: source` and `aggregation: max`. The solver minimizes the larger radius within z = 7 to 13 mm. Both fields must also meet the 0.23 mm limit. In `fit.json`, check `valid` for a usable evaluation, `feasible` for the limits and `converged` for the solver stopping criterion. All three are true here. The reported shift of about +0.667 mm is relative to the initial camera position.

The two bundles focus at z = 8 and 12 mm. The second RMS radius increases twice as fast with defocus. Equating the two radii gives z − 8 = 2(12 − z), or **z = 10.6667 mm**. The YAML defines all six ray directions explicitly, so changing the sampling count has no effect. For other objectives see [Python optimization](python.md) and the [Bench optimizer](bench_optimize.md).

## Mechanical clearances and STEP export

The [beam expander](beam_expander.md) includes mounts, posts and two cameras. Use this scene to compare detector readings and inspect the installed hardware.

```sh
optomech trace examples/beam_expander.yaml --collisions > bench.json
optomech trace examples/beam_expander.yaml --rays 1200 > dense.json
optomech bom examples/beam_expander.yaml > parts.json
```

Each camera receives 300 rays in the first trace. Increasing the launch count to 1,200 leaves the reported power at 0.456064 per camera. For micrometre alignment tolerances, also check the centroid displacement at higher sampling.

1. Inspect `diagnostics` and `mechanics.unmounted`. Both lists are empty here. Check `mechanics.assemblies` for the posts, holders and bases under each optic. Check source supports separately.
2. Read `mechanics.collision_bodies.mode` alongside `collisions`. The first run uses approximate bodies and returns `[]`. The second skips overlap checks and returns `null`. Both runs still trace rays against hardware.
3. In `parts.json` review `not_in_catalog`, `not_orderable`, `unpriced` and `assumptions`. The generic HeNe box needs a real source and a mounting plan. Here `total_cost_usd` is null and `priced_subtotal_usd` is zero. The full cost is unknown.

```sh
optomech trace examples/beam_expander.yaml --cad > solids.json
optomech step examples/beam_expander.yaml --no-vendor --no-holes -o layout.step > bodies.json
```

The solid check also returns no overlaps in this example. The STEP command deliberately uses local models and omits the table hole pattern. Check each body's `source` in `bodies.json` before using the assembly for a fit check. Verify critical dimensions against the current vendor drawings and allow room to adjust the hardware. See [CAD and the parts list](cad_bom.md).

## Coherent port power and fibre coupling

```sh
optomech detectors examples/michelson.yaml
optomech detectors examples/fiber_to_fiber.yaml
```

At `detectors.cam` in the [Michelson](michelson.md), geometric `power` is 0.437382. The two arms interfere at the camera. Use `wave.port_power`, about 0.874764, for the coherent signal.

In the [fibre relay](fiber_to_fiber.md), `detectors.fiber_out.power` is 0.9801 for unit launch power. The field overlap model (`wave.coupling_model` set to `field`) gives `wave.coupling` of about 0.4081. This is the fraction of incident power coupled into the receiving mode. For clipping or mode mismatch, increase the ray count until the coupling estimate stabilizes.

## Check diffraction through a graded filter

The [graded filter](https://github.com/e-yzc/OptoMech/blob/main/examples/soft_aperture.yaml) attenuates the edges of a 633 nm Gaussian beam more strongly than its centre. Use the Tools or CAD package to calculate the beam diameter 50 mm downstream at two grid resolutions with the same physical width.

```sh
optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --samples 512
optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --samples 1024
```

Read `path` to locate the power loss. For a beam radius of 1 mm, filter radius of 1.3 mm and peak transmission of 96%, the expected transmitted fraction is **0.96 × 1.3² / (1² + 1.3²) ≈ 0.6031**. Both grids give 60.31% transmission and `d4sigma_mm` of 1.585 mm in both directions, down from 2 mm at the input. Add `--png spot.png` to inspect the profile.

See [Bench analysis](bench_analysis.md) for the corresponding plots and the [command reference](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/commands.md) for options and output formats.
