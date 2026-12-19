## Sequential prescriptions

A `kind: sequential` file (its keys are at the top of this guide) is a lens train on its own: centred spherical
singlets in air, in the order the light meets them, a collimated on-axis beam filling a round entrance pupil, and a
fixed image plane `gap_after` behind the last lens. It has no table, mounts, parts or folds. Use it to choose radii,
thicknesses, glasses and spacings and judge the image they give; use a bench scene to build the result from parts,
fold it, mount it, and trace what else the hardware does (clipping, ghosts, stray paths, off-axis light). A
prescription has one field point, no cemented interfaces, no aspheres and no coatings.

`optomech sequential FILE` (MCP `sequential_design`) analyses it with Optiland, one wavelength at a time with the
bench's own index for each glass. Per wavelength it gives `effective_focal_length_mm` (from the rear principal
plane), `back_focal_length_mm` (from the last vertex; both null for an afocal train), `rms_spot_radius_mm` (the
geometric RMS radius at the image plane as written, not at best focus) and `pupil_fraction` (the share of the pupil
that reaches the image, by geometry only). The spot is geometric: compare it with the Airy radius, 0.61 wavelength /
NA, before reading it as a size. Without the `design` extra (Optiland and SciPy) the command stops with an error
that says how to install it.

`--bench NEW.yaml` (MCP: `bench_yaml` in the result) writes the same train as a bench scene: the first vertex at the
origin, light along +x, each lens at its vertex midpoint, one collimated source per wavelength (`source_1`, ...) of
equal power summing to 1 and the pupil's diameter, and a round detector `image` at the image plane, as wide as the
widest lens or twice the last gap, whichever is larger. It has no mounts (`mechanics.unmounted` lists every
element) and no catalog parts: replace the lenses by parts and add a table to build it. `--export-only` writes it
without the analysis and needs no extra. The export is checked when it is read: every lens must be buildable (its
glass covers the wavelengths, its edge has thickness) and no face may reach the next one or the image plane at its
rim. To check the optics, trace the bench and compare each source's spot under `detectors.image.by_source` with the
analysis: they should agree, while `power` falls below 1 by the Fresnel loss of the uncoated faces.

`--imaging` adds, per wavelength, a radial PSF (`radius_um`, `psf`, relative to an ideal focus at the same power and
NA, so `on_axis_relative_intensity` is the Strehl ratio at the image plane) and the incoherent MTF
(`frequency_lp_mm`, `mtf`, up to `cutoff_lp_mm` = 2 NA / wavelength). It is scalar and on axis, at the image plane
as written (defocus counts), for a uniformly filled pupil that passes whole. It refuses an NA above 0.30, a pupil
that loses any sample, and a wavefront too steep to sample: move the image plane nearer focus or reduce
`entrance_pupil_mm`. `--png FILE` draws the profiles. A prescription's `optimize` block and `--optimize` are
described with the format at the top of this guide; the search also needs PyTorch.

Example (the shipped `examples/sequential/singlet.yaml`: an N-BK7 biconvex lens, R = 50 mm, 6 mm pupil, image
47.54 mm behind it):

```bash
uv run --extra design optomech sequential examples/sequential/singlet.yaml --bench singlet_bench.yaml
uv run optomech trace singlet_bench.yaml --ghosts 0 --rays 20000
uv run --extra design optomech sequential examples/sequential/singlet.yaml --imaging
```

| nm | EFL (mm) | BFL (mm) | RMS spot, analysis (mm) | RMS spot, bench `by_source` (mm) | Strehl | NA |
|---|---|---|---|---|---|---|
| 486.1 | 48.693 | 47.023 | 0.031004 | 0.031004 | 0.015 | 0.0618 |
| 587.6 | 49.213 | 47.536 | 0.008796 | 0.008796 | 0.455 | 0.0612 |
| 656.3 | 49.447 | 47.768 | 0.003338 | 0.003338 | 0.792 | 0.0609 |

The bench agrees with the analysis to the digit, and its detector `power` is 0.917 (two uncoated faces). The image
plane sits near the green paraxial focus, yet green's `best_focus_shift_mm` on the bench is -0.19: spherical
aberration moves the smallest spot towards the lens. At 587.6 nm the Airy radius is 5.9 um, so the 8.8 um RMS spot
is aberration, not diffraction, and the MTF at 52 lp/mm is 0.39 (cutoff 208 lp/mm). Blue focuses 0.52 mm short of
the image plane (its BFL) and reads a Strehl of 0.015: a lens for more than one colour needs an achromat.
