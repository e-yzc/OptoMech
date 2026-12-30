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
to the ray count. The geometric image excludes diffraction. Sequential optimization,
PSF and MTF calculations are unavailable.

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
dimensions without solving an `optimize` block.

The first vertex is at the origin and the optical axis runs along +x. Each lens position
is the midpoint between its vertices. The converter creates one collimated source per entry
in `wavelengths_nm`, each with diameter `entrance_pupil_mm` and an equal share of the power.
Compare geometric spots at the fixed image plane under `detectors.image.by_source`.
The lenses have no mounts or catalog part numbers.
