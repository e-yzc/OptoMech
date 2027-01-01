# Lens discovery and verification

The original 191 gaps (local `initial.csv`) are fixed at commit `f1cc0d9`. The
status by SKU (local `initial-status.csv`) tracks them through subsequent imports.
All 55 Edmund and 136 Thorlabs gaps now have traceable glass models.

| Supplier | Discovered | New prescriptions without STEP | New with STEP and assembly checks | Installed in snapshot |
| --- | ---: | ---: | ---: | ---: |
| Edmund Optics | 1,930 | 1,196 | 3 | 1,247 |
| Thorlabs | 6,475 | 332 | 0 | 614 |

The family counts (local `summary.json`) cover 21 Edmund product grids and the
lens categories selected from the paginated Thorlabs Lens search. Coverage
can change with the suppliers' listings. One existing Edmund lens, 38-290-INK,
falls outside this snapshot, bringing the commercial lens catalog to 1,862.
The expansion adds 1,076 plano-convex, 113 plano-concave, 318 double-convex
and 24 double-concave lenses. More complex families such as achromats and
aspheres are searchable in the inventory even when their surface data is missing.

## Reproduce the inventory

Keep supplier inventories and intermediate extracts out of Git. Only Markdown
is tracked here. Use ignored paths under `build/` for caches and drafts.
A clean checkout needs either authorized local snapshots of both suppliers
or a refresh. The historical gap list, review queue and assembly receipts
are optional local inputs. Without them, replay starts with no historical
gaps, issues or verified pairs.

Use a new output directory for each run. The first command works offline with
the Edmund (local `edmund.csv`) and Thorlabs (local `thorlabs.csv`) tables.
The second refreshes supplier metadata and saves new snapshots for replay.

```sh
uv run python scripts/lens_inventory.py -o build/lens-report
uv run python scripts/lens_inventory.py --refresh --cache build/lens-discovery -o build/lens-live
uv run python scripts/lens_inventory.py --snapshots build/lens-live -o build/lens-replay
```

Read `inventory.csv` for the evidence and next check for each SKU. Pass
`--manifest PATH` for each ingestion report to update
`review.csv` with unresolved candidates and measured errors. Later manifests
take precedence for the same SKU. The inventory also flags installed records
with older unresolved audits separately.
To extend Edmund coverage, use `scripts/discover_edmund.py` with repeated
`--category` or `--family` paths and a separate `--output`. Custom selections
replace the default list. Keep downloaded tables, drawings and CAD outside Git.

## Stage new lenses

Use a fresh cache when checking for changed spreadsheets. The Edmund adapter
fetches missing family spreadsheets and joins them to the saved product grids.
For offline use, pass the cached XLSX paths with their corresponding grids
beside them. Inspect skipped rows and rejected drafts.

```sh
uv run python scripts/discovery_prescriptions.py --fetch-edmund build/lens-discovery/edmund/*-grid.html --out build/eo-drafts
uv run python scripts/discovery_prescriptions.py build/lens-live/thorlabs.csv --out build/tl-drafts
uv run python scripts/ingest_catalog.py --vendor "Edmund Optics" build/eo-drafts -o build/eo-preview --minimum-tier prescription
```

Follow the [ingestion workflow](../catalog-ingestion.md) to inspect and install
approved drafts. Run the same preview with vendor Thorlabs and the Thorlabs
draft directory. After installing bare lenses, stage mounted variants with
`uv run python scripts/discovery_prescriptions.py build/lens-live/thorlabs.csv --mounted --out build/cell-drafts`.
Existing records require a separate diff.

## Interpret the evidence

- **Discovered** means the vendor lists the SKU. A listing alone supplies no traceable prescription.
- **Prescription** checks the glass model and traced paraxial back focal length
  at the design wavelength. Compare signed BFL values using an absolute error
  limit of `max(0.06 mm, 0.01 × |published BFL|)`. This allows 0.30 mm at
  ±30 mm and 3 mm at ±300 mm. Mechanical limits stay independent.
  The review queue (local `review.csv`) holds 13 focal discrepancies and one invalid
  aperture. In 108 installed Edmund prescriptions the reported edge differs
  from the modeled rim by more than 0.05 mm. Those edge values are nominal
  only and cannot establish retention.
- **Drawing** adds a reviewed drawing. Supply `--minimum-tier drawing --drawings PATH`
  with a local `SKU.pdf` and the matching `source.drawing_sha256`. The check
  verifies file identity. The reviewer must read and compare the dimensions.
- **STEP** checks measured part geometry. Use `--measure` with the required
  cached models. This remains the default minimum for installation.
- **Assembly** applies to a particular lens and mount. Recheck an example with
  `uv run python scripts/lens_inventory.py --pair 32-626 13-787 -o build/lens-contact`.
  The receipts (local `assemblies.json`) tie the checks to both records and STEP files.
  All 18 checks passed for 32-626, 32-865, 32-877, LA1131-A, LA1509-A
  and LA1608 in 13-787, 13-788 and KS1T. Nine pairings cross vendor lines.
  Three of the lenses are existing Thorlabs references. These checks cover
  seat and ring contact, solid overlap and protrusion in the tested orientation.
  Check the [retention report](../edmund-retention.csv) before relying on other combinations.

All 332 new Thorlabs models inherit geometry from the SKUs listed in
`source.geometry_from`. The 139 bare variants use matching reference lenses.
The 193 mounted variants, including 91 original gaps, model the glass only.
Cell clipping, seating and clearance remain unknown. Mechanical mounting and
CAD export are blocked for those variants. Coating wavelength checks do not
establish transmission or reflectance.
