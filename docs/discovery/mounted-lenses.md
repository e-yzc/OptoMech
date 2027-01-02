# Thorlabs mounted singlets

The [seating report](../catalog/reports/mounted-lenses.csv) covers 49 SM05, 87 SM1 and 57 SM2 assemblies.
Each row identifies a vendor drawing and a STEP revision by SHA-256. The corresponding
catalog YAML supplies both URLs. Check the six drawing exceptions below before ordering.

## Placement

The YAML position stays at the midpoint between the two glass vertices.
The unflipped local axis runs from the curved surface toward the plano surface.
Axial positions in `mechanical.cell` are signed offsets in mm from that midpoint,
except for `male_first` and `male_last`, which measure from the mounting shoulder.
The flat glass face rests on the internal shoulder at `seat`. The external mounting
shoulder is at `thread_start`, and the male thread ends at `back`. For a desired
external shoulder position, subtract `thread_start` times the axis from that position.
Reverse the sign for `flip: true`. Flipping turns the entire assembly.

```yaml
sources:
  - {name: beam, type: collimated, wavelength_nm: 532, rays: 32, diameter: 6, axis: [1, 0, 0], position: [-20, 0, 75]}
elements:
  - {name: L, part: LA1074-A-ML, position: [0, 0, 75], axis: [1, 0, 0]}
  - {name: D, type: monitor, diameter: 30, position: [20, 0, 75], axis: [1, 0, 0]}
```

The cell is part of the optical assembly. The tracer uses five coaxial annular
sections with stepped bores. The minimum ring bore extends over the bevel in
the clipping approximation. Primitive collision checks use the assembly envelope.
The CAD model includes glass, a turned housing and a separate beveled ring.
Thread diameters are nominal and the model omits thread helices, reliefs, engraving
and spanner slots. CAD with a matching cached vendor file can use all three original
solids, with the ring translated axially by `ring_shift`. A stale file cannot be
used as a verified assembly. See [threaded carriers and adapters](../catalog/cell-mounts.md)
for the external shoulder fit, including two STEP diameter exceptions.
The bare-lens holder and cage paths reject these SKUs.

## Verification

Measure the sphere and plano face, reconstruct the vertex datum, and identify
the ring and housing by their axial extents. The contact calculation minimizes
clearance over the inner bevel and annular land. A convex surface can touch
inside the chamfer. Concave lenses normally seat at the outer rim. LC1060-ML
has a 0.2 mm bevel at 45 degrees, placing the contact at radius 6.208579 mm.
The analytic glass model flattens the rim outside this radius.

The report records the signed translation from the STEP ring position. Positive
values move toward the shoulder. A shift below 0.000001 mm is treated as extraction
roundoff. Of 193 assemblies, 21 required a shift above 0.001 mm in magnitude and
one a smaller adjustment. The range was −0.309225 to +0.297169 mm.
The independent solid check measures distances to the housing shoulder and ring
and the common volume of glass and ring after adjustment. Maximum gaps were
0 and 0.0000005 mm respectively. Maximum overlap was 0.00000074 mm³.
The screens allow 0.001 mm and 0.001 mm³. Numerical precision of CAD contact
does not establish manufacturing tolerances, thread engagement or preload.

## Drawing exceptions

Use the mounted STEP envelope for placement. Drawing sizes are compared at the
printed precision, with 0.061 mm allowed for rounded metric dimensions.
The following exceptions remain visible in the report and scene diagnostics.

| SKU | Finding |
| --- | --- |
| LA1050-ML | Drawing omits the exit bore. STEP measures 48.26 mm. |
| LA1134-AB-ML | Drawing length 11.4 mm, STEP 12.2682 mm. |
| LC1315-C-ML | Drawing length 19.8 mm, STEP 22.86 mm. |
| LA1256-AB-ML, LA1301-AB-ML | The drawing parts lists name the A variant. Check coating with the supplier. |
| LA1401-AB-ML | The drawing title block says LA1401-A-ML and the parts list names the AB lens. Check coating and SKU. |

## Repeat the checks

Use locally cached files for the assemblies being reviewed. The following full
replay expects the 193 STEP files under `$OPTOMECH_CACHE/step/thorlabs` and
matching `SKU.pdf` files in a local drawing directory. The scripts never download
CAD or drawings. Use an isolated input directory containing these mounted lenses.

```sh
mkdir -p build/cell-review
steps="$OPTOMECH_CACHE/step/thorlabs"
uv run python scripts/catalog/shared/check_mounted_lenses.py "$steps" > build/cell-review/geometry.jsonl
uv run python scripts/catalog/shared/verify_cell_seating.py "$steps" optomech/parts/catalog/thorlabs > build/cell-review/contact.csv
uv run --with pymupdf python scripts/catalog/shared/cell_report.py build/cell-review/geometry.jsonl build/cell-review/contact.csv "$drawings" build/cell-review/report.csv
diff docs/catalog/reports/mounted-lenses.csv build/cell-review/report.csv
```
