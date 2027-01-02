# Importing supplier tables

Start with [family discovery and lens verification](../discovery/README.md) for automatic inventory,
prescription drafts and the current review queue.

Run one supplier per batch. The importer reads local CSV tables and individual
[catalog YAML records](catalog-schema.md). Directories are scanned recursively.
Use a fresh output directory outside both the input tree and the live catalog.

```sh
uv run python scripts/catalog/shared/ingest_catalog.py --vendor "Edmund Optics" optomech/parts/catalog/edmund -o build/eo-replay
uv run python scripts/catalog/shared/ingest_catalog.py --vendor Thorlabs optomech/parts/catalog/thorlabs -o build/tl-replay
```

These offline checks use recorded measurements where available. An unchanged row
means the supplied fields match the installed record. Only a measured run checks
the current CAD file. The ingestion command never downloads data.

## Preparing a batch

Use a UTF-8 CSV with one header and one row per part. Use `Stock Number` for Edmund
or `Item #` for Thorlabs. Include the description, vendor drawing or product URL,
date checked, STEP URL and the frame you verified in the drawing and CAD model.
The origin is in mm and X and Z are orthogonal unit vectors in vendor coordinates.
For example, save this as `build/posts.csv` to try the measurement on an existing post.

```csv
Stock Number,Kind,Description,Drawing URL,Checked,STEP URL,STEP Origin (mm),STEP X,STEP Z,Diameter (mm),Length (mm),Stud thread,Length between shoulders
58-952,post,"Steel post, 12.7 mm diameter, 50.8 mm long, M4 stud",https://www.edmundoptics.com/ViewDocument/prnt_58952.pdf,2026-12-31,https://www.edmundoptics.eu/document/download/451048,0 0 0,0 1 0,-1 0 0,12.7,50.8,M4,true
```

Use explicit length units in the header or value. The adapter converts inches to mm
and takes the nominal value from supported tolerance expressions. Preserve tolerances
in the drawing review. Unrecognized columns are ignored. Inspect staged YAML for
missing details, especially mounting interfaces, coatings and application limits.

| CSV kind | Main fields |
| --- | --- |
| lens | Diameter, Thickness, R1, R2, Material, Wavelength Range (nm). Use plano for a flat face. Include BFL and Design Wavelength (nm) for the focal check. |
| objective | Diameter, Working Distance, Parfocal Length and Tube Lens Focal Length in mm, Magnification, NA, Immersion (air), Conjugate (infinity). Optional Focal Length in mm must agree with tube focal length divided by magnification. For a barrel with STEP include External Thread, Thread Diameter, Mounting Projection and Shoulder to Nose. The last three take length units. Total Length (column `Length`) includes the projection and may be calculated from the two axial dimensions. See [objectives](objectives.md). |
| mirror | Diameter, Thickness, Reflectance (%), Wavelength Range (nm) |
| mount | Optic diameter, Axis height, Width, Thickness, Shoulder X, Shoulder aperture, Post thread if tapped. Include Ring thickness and Ring aperture or Screw tip diameter and Screw from shoulder when applicable. |
| post | Diameter, Length, Stud thread. Set Length between shoulders to true when studs project beyond the specified length. |
| post_holder | Diameter, Height, Bore depth, Post diameter or Bore diameter, Base thread |
| base | Length, Width, Thickness, Hole from end, Reach min, Reach max, Holder thread, Table thread |

See [the column definitions](../../scripts/catalog/shared/vendor_tables.py) for aliases. Use YAML for
compound lenses, breadboards, adapters and additional geometry. Specialized parts
and nonstandard mount styles need individual review.

## Measuring and installing

Keep vendor files outside Git. Use only files needed for the setup under review.
The cache defaults to `~/.cache/optomech` and honors `OPTOMECH_CACHE`. Example paths
are `step/edmund optics/58-952.step` and `step/thorlabs/TR30_M.step` under that root.
Use the CAD environment for measurement.

```sh
uv run python scripts/catalog/shared/ingest_catalog.py --vendor "Edmund Optics" build/posts.csv --measure -o build/post-check
```

Inspect `manifest.json` and the staged YAML. The manifest records source hashes,
line numbers, issues, candidate hashes and, where available, STEP hashes, compared
dimensions and unchecked fields. The example can show as changed because CSV
provenance differs from the existing note. A new lens with nominal focal data
must agree within the larger of 0.06 mm or 1% of the absolute published BFL in the paraxial check. The dimension
audit uses a 0.05 mm default tolerance. Those tolerances are separate from the
[assembled contact tests](edmund-catalog.md).

Review the drawing, interfaces, glass and unchecked fields before publication.
The importer checks the source address and date but cannot establish that the
drawing has been read. Run the approved inputs again with a fresh output path.

```sh
uv run python scripts/catalog/shared/ingest_catalog.py --vendor Thorlabs build/approved-tl --measure --install -o build/tl-published
```

By default only freshly measured, agreeing records can be installed. The explicit
`--minimum-tier prescription` and `--minimum-tier drawing` options also admit
new lenses without STEP data at or above the selected evidence level.
Publication is per part. Existing files are never overwritten. Changed records
need a manual diff. Review rows include missing evidence, uncertain measurements,
specialized parts and new quotes. Rejected rows include invalid identifiers,
duplicate targets and malformed records. The command exits 1 for any rejection
or an empty batch and 2 for setup errors. Check the status counts even on exit 0.
Rerun catalog tests and the relevant assembled contact checks before committing.

## Uncoated double-convex lenses

These seven N-BK7 singlets have two spherical surfaces. The STEP checks compare both
radii, outside diameter and centre and edge thickness. Thorlabs drawings round
radii and thickness to tenths of a millimetre, so those prescriptions use STEP
precision. The Edmund prescriptions retain the drawing radii. The table gives
the signed difference between traced and published back focal length at 587.6 nm.
All pass the 0.06 mm limit. See [mount fit and retention](edmund-catalog.md)
for the separate assembly checks.

| Record | Outside diameter (mm) | Published BFL (mm) | Difference (mm) |
| --- | ---: | ---: | ---: |
| [LB1014](../../optomech/parts/catalog/thorlabs/LB1014.yaml) | 12.7 | 23.8 | −0.046283 |
| [LB1844](../../optomech/parts/catalog/thorlabs/LB1844.yaml) | 12.7 | 49.0 | −0.030305 |
| [LB1187](../../optomech/parts/catalog/thorlabs/LB1187.yaml) | 12.7 | 98.9 | +0.041430 |
| [LB1630](../../optomech/parts/catalog/thorlabs/LB1630.yaml) | 50.8 | 96.5 | −0.001433 |
| [LB1199](../../optomech/parts/catalog/thorlabs/LB1199.yaml) | 50.8 | 197.3 | −0.003359 |
| [33-388](../../optomech/parts/catalog/edmund/33-388.yaml) | 12 | 22.65 | −0.002154 |
| [33-406](../../optomech/parts/catalog/edmund/33-406.yaml) | 40 | 97.33 | −0.001269 |

## Thorlabs evidence

The [STEP report](reports/thorlabs-step.csv) records the inspected file and part digests.
With the reviewed files cached, regenerate it with
`uv run python scripts/catalog/thorlabs/check_thorlabs_step.py > build/thorlabs-step.csv`.
The full batch has 577 agreeing measurements, 20 fibres with no solid model, 15
excluded STEP bodies, three legacy V21 prescriptions and 139 inferred prescriptions. Another 193 [mounted singlets](../discovery/mounted-lenses.md) have a separate assembly audit. Two of the
577 are [FC adapter plates](fc-adapter-step.md) and two are
[FC patch cords](fc-cable-step.md) added after the original review. An earlier
batch added 22 Thorlabs singlets, four Mitutoyo [objectives](objectives.md)
and two [objective adapters](objective-hardware.md). See the
[singlet checks](reports/uncoated-singlets.csv) for the associated 24 Edmund lenses.
Objective STEP audits measure exterior size. Separate tests check shoulder contact.

The original 211 review rows break down as follows.

| Records | Decision |
|---:|---|
| 175 | Specialized optical components and clamp or platform mounts passed functional checks and dimensional comparisons. |
| 1 | LMR18/M uses the 0.75 inch post height, 19.05 mm, confirmed by STEP. Rounding to 19.1 mm had put it on the comparison boundary. |
| 20 | Fibres passed cladding, coating, band and mode fit checks. A bare fibre record represents a mode with no assembly solid. |
| 8 | [Lens edge thickness discrepancies](thorlabs-lens-edges.md) exclude these vendor bodies from placement. |
| 7 | [Two prisms, one iris and four detectors](thorlabs-exclusions.md) have conflicting dimensions or lack a verified sensor plane. |

The YAML path accepts the supported specialist kinds through
[functional checks](../../scripts/catalog/shared/specialized_parts.py). New fibre specifications require
independent review. The 15 excluded bodies appear as `quarantined`. The three V21
lenses appear as `prescription_only`. Neither status is eligible for installation.
These decisions apply only to the existing records and the exact reviewed contents
in the [exclusion register](../../scripts/catalog/shared/thorlabs-exclusions.csv). In measured runs the
importer verifies the file hashes of excluded bodies. The independent checks in the
linked reports establish why those files cannot supply placement geometry.
