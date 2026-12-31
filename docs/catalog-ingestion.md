# Importing supplier tables

Run one supplier per batch. The importer reads local CSV tables and individual
[catalog YAML records](catalog-schema.md). Directories are scanned recursively.
Use a fresh output directory outside both the input tree and the live catalog.

```sh
uv run python scripts/ingest_catalog.py --vendor "Edmund Optics" optomech/parts/catalog/edmund -o build/eo-replay
uv run python scripts/ingest_catalog.py --vendor Thorlabs optomech/parts/catalog/thorlabs -o build/tl-replay
```

These offline checks use recorded measurements where available. An unchanged row
means the supplied fields match the installed record. Only a measured run checks
the current CAD file. No command in this workflow downloads data.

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
| mirror | Diameter, Thickness, Reflectance (%), Wavelength Range (nm) |
| mount | Optic diameter, Axis height, Width, Thickness, Shoulder X, Shoulder aperture, Post thread if tapped. Include Ring thickness and Ring aperture or Screw tip diameter and Screw from shoulder when applicable. |
| post | Diameter, Length, Stud thread. Set Length between shoulders to true when studs project beyond the specified length. |
| post_holder | Diameter, Height, Bore depth, Post diameter or Bore diameter, Base thread |
| base | Length, Width, Thickness, Hole from end, Reach min, Reach max, Holder thread, Table thread |

See [the column definitions](../scripts/vendor_tables.py) for aliases. Use YAML for
compound lenses, breadboards, adapters and additional geometry. Specialized parts
and nonstandard mount styles need individual review.

## Measuring and installing

Keep vendor files outside Git. Use only files needed for the setup under review.
The cache defaults to `~/.cache/optomech` and honors `OPTOMECH_CACHE`. Example paths
are `step/edmund optics/58-952.step` and `step/thorlabs/TR30_M.step` under that root.
Use the CAD environment for measurement.

```sh
uv run python scripts/ingest_catalog.py --vendor "Edmund Optics" build/posts.csv --measure -o build/post-check
```

Inspect `manifest.json` and the staged YAML. The manifest records source hashes,
line numbers, issues, candidate hashes and, where available, STEP hashes, compared
dimensions and unchecked fields. The example can show as changed because CSV
provenance differs from the existing note. A new lens with nominal focal data
must agree within 0.06 mm in the paraxial back focal length check. The dimension
audit uses a 0.05 mm default tolerance. Those tolerances are separate from the
[assembled contact tests](edmund-catalog.md).

Review the drawing, interfaces, glass and unchecked fields before publication.
The importer checks the source address and date but cannot establish that the
drawing has been read. Run the approved inputs again with a fresh output path.

```sh
uv run python scripts/ingest_catalog.py --vendor Thorlabs build/approved-tl --measure --install -o build/tl-published
```

Only new, freshly measured, agreeing records marked ready can be installed.
Publication is per part. Existing files are never overwritten. Changed records
need a manual diff. Review rows include missing evidence, uncertain measurements,
specialized parts and new quotes. Rejected rows include invalid identifiers,
duplicate targets and malformed records. The command exits 1 for any rejection
or an empty batch and 2 for setup errors. Check the status counts even on exit 0.
Rerun catalog tests and the relevant assembled contact checks before committing.
