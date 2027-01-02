# Check a bench from the command line

Start with a trace when a camera sees less light than you expect. The detector tells you how much arrived. The rest of the report tells you where to look upstream.

Run these commands from the repository root with `optomech` on your path, or substitute `uv run optomech` in a checkout. Use the CAD distribution for solid checks and STEP export. The examples write new files in the current directory. Keep the JSON reports separate from the YAML designs.

## Find the missing light

```sh
optomech trace examples/clipped_beam.yaml > clipped.json
optomech detectors examples/clipped_beam.yaml --hits > hits.json
```

In [clipped_beam.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/clipped_beam.yaml), `detectors.screen.rays` is 276 out of 600 launched. Open `blocked` in `clipped.json` and look for the owners of the hardware.

| Where the ray ends | Rays |
| --- | ---: |
| TR75/M post under `high_mirror` | 188 |
| LMR1/M mount on `L1` | 135 |
| Outside the clear aperture of `L1` | 1 |
| Screen | 276 |

The last lost ray is in the diagnostics. The post intercepts even the chief ray. Check the [side view and repair](clipped_beam.md) before moving the screen. The individual hits describe only the rays that got there.

The screen receives about 0.422 of the launched power. The count ratio is 0.46. Use the power reading for throughput because rays carry weights and lose power at interfaces. At a beamsplitter a single launch can also contribute to both outputs.

## Choose a focus for two fields

[Two fans of three rays](https://github.com/e-yzc/OptoMech/blob/main/examples/worst_field.yaml) arrive at a camera 4 mm apart. Their combined RMS radius is about 2.02 mm, mostly from the separation of the two images. The question is how sharp each image can be at a common camera position.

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

You can check the answer by hand. The fans focus at z = 8 and 12 mm. The second fan opens twice as fast, so the camera should sit twice as far from 8 as from 12. The six launch directions are explicit. Increasing a sampling count won't add rays to this test. For a different choice of merit function, try the [Python comparison](python.md) or use the [Bench optimizer](bench_optimize.md).

## Check a mounted design

The focus example leaves the camera unmounted. For hardware checks, switch to the [beam expander](beam_expander.md). Its two cameras let you check the split as well as the clearances.

```sh
optomech trace examples/beam_expander.yaml --collisions > bench.json
optomech trace examples/beam_expander.yaml --rays 1200 > dense.json
optomech bom examples/beam_expander.yaml > parts.json
```

Both cameras receive 300 rays in the first run. Each reports power 0.456064 at both 300 and 1,200 launches. The centroids still move slightly. Repeat at higher sampling if the alignment tolerance is a few micrometres.

1. Inspect `diagnostics` and `mechanics.unmounted`. Both lists are empty here. Check `mechanics.assemblies` for the posts, holders and bases under each optic. Check source supports separately.
2. Read `mechanics.collision_bodies.mode` alongside `collisions`. The first run uses approximate bodies and returns `[]`. The second skips overlap checks and returns `null`. Both runs still trace rays against hardware.
3. In `parts.json` review `not_in_catalog`, `not_orderable`, `unpriced` and `assumptions`. The generic HeNe box needs a real source and a mounting plan. Here `total_cost_usd` is null and `priced_subtotal_usd` is zero. The full cost is unknown.

```sh
optomech trace examples/beam_expander.yaml --cad > solids.json
optomech step examples/beam_expander.yaml --no-vendor --no-holes -o layout.step > bodies.json
```

The solid check also returns no overlaps in this example. The STEP command deliberately uses local models and omits the table hole pattern. Check each body's `source` in `bodies.json` before using the assembly for a fit check. Verify critical dimensions against the current vendor drawings and allow room to adjust the hardware. See [CAD and the parts list](cad_bom.md).

## Read an interference port or fibre receiver

```sh
optomech detectors examples/michelson.yaml
optomech detectors examples/fiber_to_fiber.yaml
```

At `detectors.cam` in the [Michelson](michelson.md), geometric `power` is 0.437382. The two arms interfere at the camera. Use `wave.port_power`, about 0.874764, for the coherent signal.

At `detectors.fiber_out` in the [fibre relay](fiber_to_fiber.md), about 0.9801 reaches the port. The field overlap calculation gives `wave.coupling` of about 0.4081. Check `wave.coupling_model` for `field`. A ray can hit the ferrule and contribute very little to the receiving mode. For a clipped or mismatched beam, repeat the trace at higher launch counts and compare coupling itself.

## Check diffraction through a graded filter

The [soft aperture](https://github.com/e-yzc/OptoMech/blob/main/examples/soft_aperture.yaml) attenuates the edges of a 633 nm Gaussian beam more than its centre. How much narrower is the beam 50 mm downstream? Use the Tools or CAD package to propagate the field on a grid. Double the sample count while keeping the width fixed.

```sh
optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --samples 512
optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --samples 1024
```

Read `path` to locate the power loss. For a beam radius of 1 mm, filter radius of 1.3 mm and peak transmission of 96%, the expected transmitted fraction is **0.96 × 1.3² / (1² + 1.3²) ≈ 0.6031**. Both grids give 60.31% transmission and `d4sigma_mm` of 1.585 mm in both directions, down from 2 mm at the input. Add `--png spot.png` to inspect the profile.

See [Bench analysis](bench_analysis.md) for the corresponding plots and the [command reference](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md) for options and output formats.
