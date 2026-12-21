# Checking the optical calculations

The simplest check on the clipping example is to divide the area of the opening by the area of the beam. We can test the ray tracer against that calculation by taking the mirror post out of the problem. The same approach works for a Gaussian focus and a pair of interfering beams.

These results are for [8dfc55b](https://github.com/e-yzc/OptoMech/commit/8dfc55b529e4f02b8e22d9524921da08b647c6eb). The tolerances in the tables are the thresholds used by the tests. They tell you how closely the calculation agrees with a reference. They don't tell you how precisely you'll be able to align the experiment.

## Three calculations you can do by hand

**[Lens mount](../tests/physics/test_blocking.py).** A uniform beam 26 mm in diameter illuminates a centred opening 22.9 mm across. The ring intercepts a fraction `1 − (22.9 / 26)²` of the light. With 20,000 rays, the simulation puts 4,485 of them on the ring.

**[Gaussian focus](../tests/physics/test_wave_gaussian.py).** Place a waist of radius w = 1 mm at the front focal plane of an ideal lens with f = 100 mm. At λ = 633 nm the new waist has diameter `2 λ f / (π w)`. The trace gives a separate diameter for each transverse axis.

**[Michelson fringe](../tests/physics/test_interferometers.py).** Divide the power at the output port by the sum of the powers measured with each arm open separately. For equal contributions the ratio is `1 + cos(4 π ΔL / λ)`, where ΔL is the displacement of one mirror. The test samples four positions. The table shows ΔL = 3λ/8, where the cosine vanishes.

| Quantity | Calculated | Simulated | Test tolerance |
| --- | ---: | ---: | ---: |
| Fraction intercepted by the ring | 0.224246 | 0.224250 | 0.003 absolute |
| Waist diameter (µm) | 40.2980 | 40.3039 and 40.2977 | 0.03% relative |
| Normalised Michelson port power | 1 | 0.9999998 | 0.000001 absolute |

## Tracing the same rays in Optiland

For a thick lens with an aspheric surface, it's easier to send the same rays through a second implementation. The [Optiland comparison](../tests/verification/test_raytrace_vs_optiland.py) uses 13 lens systems. Each sees a collimated beam on axis, a tilted beam and rays from a point source, at 486.1, 587.6 and 656.3 nm.

The table gives the largest absolute difference for each quantity across all 117 combinations.

| Quantity | Maximum difference | Test tolerance |
| --- | ---: | ---: |
| Landing coordinate (mm) | 2.31e-14 | 1e-9 |
| Direction component | 1.89e-15 | 1e-11 |
| Optical path (mm) | 1.56e-13 | 1e-9 |

Both programs start from the same lens prescription. If a radius in the catalog is wrong, the two programs can still agree to every digit shown.

## Reproducing the results

Run this from the repository root. The `verify` dependency group supplies Optiland. Leave out `OPTOMECH_VERIFY_REPORT=build-reference.json` if you only need the test results.

```sh
OPTOMECH_VERIFY_REPORT=build-reference.json uv run --group verify pytest -q -rs \
  tests/physics/test_blocking.py::test_mount_passes_only_its_clear_aperture \
  tests/physics/test_wave_gaussian.py::test_lens_focuses_a_gaussian_beam_to_its_closed_form_waist \
  tests/physics/test_interferometers.py::test_michelson_output_port_fringe_is_its_closed_form \
  tests/verification/test_raytrace_vs_optiland.py::test_every_ray_lands_where_optiland_puts_it
```

You should see 120 passes and no skips. The JSON file includes the individual ray comparisons, so you can inspect the case that produced a particular error. For limitations outside these tests, including fibre coupling with remapped pupils and missed mechanical overlaps, see [model limits](known-limits.md) and [known issues](known-issues.md).
