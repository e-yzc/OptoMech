## Sequential prescriptions

Use `sequential` to compare wavelengths at a fixed image plane. The rays pass through
the lens faces in prescription order. The trace includes Fresnel transmission at each face.

```sh
uv run optomech sequential examples/sequential/singlet.yaml
uv run optomech irradiance examples/sequential/singlet.yaml image --sequential --size-mm 0.5 0.5 --bins 64 64
```

In the singlet example, all 200 rays at 486.1 nm reach the image plane. Look under
`by_source.source_1` for the geometric RMS radius of about 0.031 mm. Check `clipped`,
`missed` and `tir` before comparing spots. Total internal reflection ends an ordered path.
Use a bench trace for reflected branches and hardware obstructions.

Set `--rays` per wavelength and `--batch-size` to limit the number of pupil samples
in flight. To reuse a prescription in Python, prepare it once.

```python
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

lens = PreparedPrescription(load_prescription("examples/sequential/singlet.yaml"), rays=10000)
report = lens.trace(batch_size=2048)
image = lens.irradiance(bins=(64, 64), size_mm=(0.5, 0.5))
```

Use `trace(detailed=True)` to retain individual rays. This takes memory proportional
to the ray count. The geometric image excludes diffraction.

### Choose the focus and check the image

The pair example lets the first radius and the air gap to the sensor vary.
To see how well the three colours share a focus, solve for the smallest RMS
spots, then compare the modulation transfer at the sensor and 0.05 mm either side.

```sh
uv run optomech sequential examples/sequential/pair.yaml --optimize solved.yaml --imaging --samples 256 --defocus-mm -0.05 0 0.05 --png pair.png
```

Check `optimization.converged`, the final variables and each objective. The command
writes the chosen prescription even if the iteration limit stops the search.
In Python, prepare the pair with its bounded variables. The optimizer leaves
the input unchanged. To inspect the complex field and optical path difference
across the exit pupil, select a wavelength from the prescription.

```python
pair = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"))
solved, report = pair.optimize()
chosen = PreparedPrescription(solved)
pupil = chosen.exit_pupil(587.6)
image = chosen.imaging(samples=256, defocus_mm=[-0.05, 0, 0.05])
```

With MCP, set `optimize=true` and `imaging=true` in `sequential_design`
and read `prescription_yaml` and `imaging`.

Each entry in `optimize.variables` names a lens with `of`, a dimension with `vary`
(`r1`, `r2`, `thickness` or `gap_after`) and two finite `bounds` in mm. Keep each
radius on one side of zero. The solver rejects intersecting lenses. By default
it targets zero geometric RMS spot radius at every wavelength. To specify
`optimize.objectives`, give each entry a `measure`, a `target` in mm and a positive
`weight`. Add `wavelength_nm` to select one colour. Choose `rms_radius_mm`,
`opd_rms_mm`, `focal_position_mm` (paraxial back focal distance from the last
vertex) or `effective_focal_length_mm`.

The scalar on-axis image uses the transmitted exit pupil and a reference sphere.
The focal transform assumes small angles. `--weights` sets relative incident powers
in wavelength order for imaging. The calculation adds intensities on a common
grid after accounting for clipping and Fresnel transmission. Integrating
`psf_per_mm2` over the pixels gives the transmitted power. Read the MTF against
`frequency_lp_mm`. Compare the Strehl ratio and encircled energy as you increase
`--samples` and check that the PSF fits in the grid. Increasing `--rays` changes
the geometric sampling only.

### Convert to a bench

Choose a new filename. Omit `--export-only` to also trace the prescription.

```sh
uv run optomech sequential examples/sequential/singlet.yaml --export-only --bench singlet_bench.yaml
uv run optomech trace singlet_bench.yaml
```

With MCP, `sequential_design` returns the ordered report and `bench_yaml` for `trace_scene`.
Set `export_only=true` to skip the ordered trace.

A `kind: sequential` file describes centred, air-spaced spherical singlets. Each lens has
`name`, `r1`, `r2`, `thickness`, `diameter`, `material` and `gap_after`. The last gap runs
from the rear vertex to the image plane. Conversion respects `flip` and uses the specified
dimensions unless you also request `--optimize`.

The first vertex is at the origin and the optical axis runs along +x. Each lens position
is the midpoint between its vertices. The converter creates one collimated source per entry
in `wavelengths_nm`, each with diameter `entrance_pupil_mm` and an equal share of the power.
Compare geometric spots at the fixed image plane under `detectors.image.by_source`.
The lenses have no mounts or catalog part numbers.
