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

## Sequential surface tables

The [cemented doublet comparison](../tests/verification/test_surface_trace_vs_optiland.py)
constructs the reference system independently in Optiland 0.7.1. It traces
73 matched pupil samples at each of two fields and three wavelengths, from
a finite object through a separate stop, a cemented interface and an aspheric
exit face. Across 438 rays the largest absolute differences were below
3 × 10⁻¹⁵ mm in image coordinates, 1.4 × 10⁻¹⁵ in direction cosines and
1.2 × 10⁻¹³ mm in optical path. Transmission uses Fresnel equations at
the reference incidence angles. This test covers one prescription.
Zemax and CODE V file round trips do not test their proprietary ray tracers.

### Aiming, optimization and diffraction

The [surface comparisons](../tests/verification/test_surface_trace_vs_optiland.py)
also exercise Optiland 0.7.1's iterative aimer on a 6° field through a powered
singlet with an internal stop. The two engines solve for their own launches.
For 73 rays each at infinity and at a 200 mm object distance, the largest
coordinate differences were 2.26 × 10⁻¹² mm at the stop and 3.09 × 10⁻¹³ mm
at the image.

With 73 rays per field and wavelength, the
[bounded doublet](../examples/sequential/optimize_doublet.yaml) reached the
35 mm lower bound on the front radius. Its image gap was 81.296337 mm.
Optiland ray positions and slopes independently predict the best gap at
that radius within 3 × 10⁻⁹ mm. Moving the radius to 35.1 mm and refocusing
increased RMS. This checks a local solution. The field-weighted geometric
RMS changed from 983.05 µm to 2.48 µm. Repeating with 1,000 rays per field
and wavelength gave 2.50 µm. Use the diffraction PSF for physical resolution.

The [scalar FFT comparison](../tests/verification/test_surface_imaging_vs_optiland.py)
uses an independently constructed plano-convex lens, a 4 mm pupil, a 550 nm
wavelength and image gaps of 98 and 99 mm. Across those two planes the
maximum absolute Strehl difference was 0.00328. The central 13 × 13 samples
of the peak-normalized PSF differed by at most 0.00192 on the respective
native grids. The two programs use slightly different pixel pitches.
After interpolating the reference profile to matching physical positions,
the maximum peak-normalized difference along the central row was 0.00795
or less.

Run all three comparisons with
`uv run --locked --with optiland==0.7.1 pytest -q tests/verification/test_surface_trace_vs_optiland.py tests/verification/test_surface_imaging_vs_optiland.py`.

## Checking imports and extreme fields

The [objective comparison](../tests/verification/test_objectives_vs_optiland.py)
imports the 15 objective examples shipped with Optiland 0.7.1. It checks
the primary-wavelength entrance pupil diameter, every transmitted index
and the original aperture definition after a surface-table round trip.
Thirteen examples specify image-space F-number.

For the four wide-angle examples, the test samples 257 points from the chief
ray through the pupil rim at each of three fields and three wavelengths.
At the outer fields of 50°, 60°, 80° and 85°, it also compares the image
positions and directions with those from the original Optiland objects.
Optiland can omit the ray aimer when it writes JSON, so the test retains
each live reference object and requests iterative aiming on import.

The two solvers have different stopping tolerances. For the image comparison
the reference pupil extends to 0.99999 of the radius, leaving room for
Optiland's stop error. OptoMech solves for the measured stop hits. The
separate convergence and transmission checks include the full rim.
Additional tests compare oblique rays through a biconic and the individual
ray IDs transmitted by radial and spider apertures.

```sh
uv run --locked --with optiland==0.7.1 pytest -q tests/verification/test_objectives_vs_optiland.py
```

## Tracing the same rays in Optiland

For a thick lens with an aspheric surface, it's easier to send the same rays through a second implementation. The [Optiland comparison](../tests/verification/test_raytrace_vs_optiland.py) uses 13 lens systems. Each sees a collimated beam on axis, a tilted beam and rays from a point source, at 486.1, 587.6 and 656.3 nm.

The table gives the largest absolute difference for each quantity across all 117 combinations. The comparison was repeated with Optiland 0.7.1 and reproduced the values below. The [polarization checks](../tests/verification/test_polarization_vs_optiland.py) use the real part of the Optiland glass index at 633 nm for both lossless interface models.

| Quantity | Maximum difference | Test tolerance |
| --- | ---: | ---: |
| Landing coordinate (mm) | 2.31e-14 | 1e-9 |
| Direction component | 1.89e-15 | 1e-11 |
| Optical path (mm) | 1.56e-13 | 1e-9 |

Both programs start from the same lens prescription. If a radius in the catalog is wrong, the two programs can still agree to every digit shown.

## Reproducing the results

Run this from the repository root. The `--with` option installs Optiland for this comparison only. Leave out `OPTOMECH_VERIFY_REPORT=build-reference.json` if you only need the test results.

```sh
OPTOMECH_VERIFY_REPORT=build-reference.json uv run --with optiland==0.7.1 pytest -q -rs \
  tests/physics/test_blocking.py::test_mount_passes_only_its_clear_aperture \
  tests/physics/test_wave_gaussian.py::test_lens_focuses_a_gaussian_beam_to_its_closed_form_waist \
  tests/physics/test_interferometers.py::test_michelson_output_port_fringe_is_its_closed_form \
  tests/verification/test_raytrace_vs_optiland.py::test_every_ray_lands_where_optiland_puts_it
```

You should see 120 passes and no skips. The JSON file includes the individual ray comparisons, so you can inspect the case that produced a particular error. For assumptions and workarounds see [model limits](known-limits.md) and [known issues](known-issues.md).

## Scalar propagation through a pinhole

The [pinhole test](../tests/physics/test_physical_optics.py) places a 633 nm Gaussian waist
of radius 0.25 mm one focal length before an ideal 100 mm lens. A pinhole of radius 0.06 mm
sits one focal length behind it. Every geometric ray passes.

The Gaussian focus has radius `w = λ f / (π × 0.25 mm)`, about 0.0806 mm. Integrating the
intensity out to the pinhole radius gives `1 − exp(−2 × (0.06 mm / w)²)`, or 66.99%.
On a 3 mm square grid with 512 samples per side and padding 2, the angular spectrum
calculation gives 67.30%. The test allows one percentage point of error.

The circular boundary cuts through the grid cells. At 256 and 1024 samples per side
the results are 65.98% and 66.61%. The error can change sign as the edge moves relative
to the pixel centres. Compare several resolutions and check the [sampling diagnostics](../optomech/scene/guide/diffraction.md).

## Fibre relay

The [relay test](../tests/physics/test_relay.py) uses two mounted AL1225-B aspheres at
780 nm. The receiving mode is displaced by 1 and 2 µm across the beam and 30 µm along it.
For equal Gaussian waists of radius `w = 2.5 µm`, the paraxial estimate is
`exp(−(1² + 2²)/(w² s)) / s`, with `s = 1 + (30/(2 zR))²` and
`zR = π w² / 0.78` in µm. This gives 40.892%. The surface calculation includes
the lens prescriptions, finite pupils and the angular distribution of the waist.

| Samples per side | Detector power / launch | Guided power / detector |
| ---: | ---: | ---: |
| 256 | 97.9938% | 40.8613% |
| 512 | 98.0054% | 40.8631% |
| 1024 | 98.0083% | 40.8636% |

At 512 samples, the pupil and focal projections differ by 0.0022% of launch power.
These checks measure numerical agreement. They do not establish the tolerances of a built relay.

## Tilted and displaced lenses

The [mesh tests](../tests/physics/test_mesh.py) use a plano-convex lens with
a 100 mm focal length, a 9 mm centre thickness and an index of 1.5. Displace
the midpoint by 25 µm in y and tilt the axis by 1 mrad about the midpoint.
The front vertex moves by −4.5 µm and refraction through the glass adds
3 µm. The paraxial focal centroid is 23.5 µm. At 256 samples per side the
calculated centroid is 23.5004 µm.

A second check uses a parallel plate of thickness 10 mm at 15° incidence.
For a refracted angle `r = asin(sin(15°) / 1.5)`, the transverse shift is
`10 sin(15° − r) / cos(r)` mm. At 512 samples the calculated shift is
0.896146 mm. This checks the broad beam away from focus.

## Remapped pupils

Two coherent fields with identical Gaussian profiles and unit power each contribute
`2 + 2 cos(φ)` at a selected output port. The cross term belongs in both the port power
and the power projected into the fibre. At zero relative phase the port carries four
units and a matched mode takes all four. A mode three times as wide takes
`(2 × 3 / (1 + 3²))² = 0.36` of that power. At opposite phase the port is dark.
These are [synthetic fields at one port](../tests/wave/test_path_products.py).
The unit powers describe each path reaching that port in isolation.

For a cut pupil, the solver compares the matrix of detector field overlaps with the
estimate obtained by integrating separate launch regions and restoring edge losses.
Their difference represents unresolved edge power. Its smallest eigenvalue must be
nonnegative within 0.01% of the estimated edge loss, allowing for beamlet integration
error. Otherwise the solver retains the detector overlaps and applies the common-aperture
correction. With zero edge loss it uses the detector overlaps directly. The check is
independent of fibre radius, polarization basis and relative path phase.

The [offset Gaussian test](../tests/physics/test_coupled_port_power.py) gives the two
fields a mutual overlap of 0.5 and a common unresolved power fraction of 0.2.
It checks visibility, fibre coupling and the residual port power at opposite phase.
The [half-pupil phase step](../tests/physics/test_wave_cut_beams.py) checks the other
case, where the overlap comes from smoothing an edge.

## Checking sampling and runtime

A half-wave plate covering half a Gaussian pupil gives a useful phase check. The slow
component changes sign halfway across the beam, so its overlap with a centred Gaussian
mode cancels. With linear input at 45° the fast component carries half the power.
[The split-pupil test](../tests/physics/test_wave_cut_beams.py) checks field coupling
against 0.5 to within 0.0001. [The splitter test](../tests/physics/test_free_power.py)
checks that a 2-unit input with 70% transmission and 10% reflection accounts for
1.4 transmitted, 0.2 pruned and 0.4 lost when the reflected branch is below threshold.

For a local performance comparison run the first command before a change and the second
afterwards on the same machine with the same backend and thread count.

```sh
uv run python benchmarks/convergence.py > /tmp/optomech-times.json
uv run python benchmarks/convergence.py --baseline /tmp/optomech-times.json
```

Each timing covers 500, 1000 and 2000 rays per source for one [convergence check](commands.md#converge).
The script discards the warm-up and reports the median of seven runs in milliseconds.
A ratio above 1.25 fails the comparison. Use `--max-ratio` to change that threshold.
