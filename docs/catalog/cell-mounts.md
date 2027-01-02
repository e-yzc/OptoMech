# Threaded carriers for mounted Thorlabs singlets

The [fit matrix](reports/cell-mounts.csv) covers all 193 [mounted singlets](../discovery/mounted-lenses.md)
in 522 direct and 321 adapted combinations. Of these, 514 use Edmund carriers.
There are 833 nominal fits, including 508 with Edmund carriers. The remaining
ten require supplier confirmation.

| Cell thread | Lenses | Direct Thorlabs | Direct Edmund (M4 / 8-32) | Adapter and destination |
| --- | ---: | --- | --- | --- |
| SM05 | 49 | LMR05/M | 13-789 / 13-790 | SM1A6FW into any SM1 carrier below |
| SM1 | 87 | LMR1/M | 13-787 / 13-788 | SM2A6 into either SM2 carrier below |
| SM2 | 57 | LMR2/M | 17-716 (M4 only) | None checked |

**Hold LA1951-A-ML and LA1951-B-ML for review.** The SM1 drawing designation
implies a 26.289 mm major diameter. Both STEP files show 27.0002 mm. The shared
profile interferes with all three SM1 carriers and the SM2A6 bore. Automatic
selection skips these lenses. An explicit assembly can still be modeled for
review. Confirm the physical thread with Thorlabs before ordering. Also check
the [six drawing exceptions](../discovery/mounted-lenses.md) for the glass and cell.

## Installation and placement

Remove the loose carrier ring. Keep the cell's own retaining ring in place.
Match the post stud to the carrier tap. The test layouts use TR30/M for M4
and Edmund 58-960 for 8-32, both in a PH30/M holder on a BA1S/M base.
The 17-716 model uses the M4 tap on the bottom. For a horizontal beam, use the
[worked example](../../examples/mounted_cell.yaml) and inspect the assembly's
`cell_fit` in the trace report.

```sh
uv run optomech trace examples/mounted_cell.yaml --cad
uv run optomech step examples/mounted_cell.yaml -o build/mounted-cell.step
```

The lens position stays at the vertex midpoint. The carrier's local +x points
toward the cell. The offset along the unflipped optical axis from the midpoint
to the post is the sum of `thread_start`, `shoulder_to_seat_mm` and
`carrier_seat_mm`. A flip reverses the entire stack along that axis.

* Direct cells seat on the front face.
* The SM1A6FW flange rests on the front face. The SM05 cell shoulder seats at
  the bottom of the 21.844 mm diameter recess, coplanar with the flange seat.
* The SM2A6 seats against the internal stop. Its opposite face carries the
  SM1 cell 5.08 mm toward the opening. Install the sleeve before the cell.

## What the checks establish

The drawing threads are 0.535-40, 1.035-40 and 2.035-40. We use 0.635 mm pitch
and intersect the usable axial spans after lead-ins and reliefs. The shortest
overlap is 0.830059 mm (1.307 turns) on 40 SM05 cells. The longest is 4 turns.
Adapter engagement ranges from 2.8 to 6.907 turns. Minimum tip margin is
0.508 mm, minimum radial cell seating width is 0.9779 mm and minimum radial
clearance in an adapter or carrier recess is 2.032 mm. Check the short
engagements with the supplier for the intended load. These estimates omit
thread phase, tolerance class, tightening torque and preload.

Every row uses the individual lens STEP measurements and the [fixture lands
and revision hashes](reports/cell-mounts.json). The [29 solid checks](reports/cell-solids.csv)
compare one representative of each male thread profile per mating part, plus
each adapter and carrier pair. Profiles group by STEP diameter, cylindrical
start and end (end rounded to 0.0001 mm). Shoulder gaps are at most
0.0000004 mm. Some vendor solids represent a tapped hole by its minor diameter.
We report the raw common volume and the residual after cutting only the nominal
thread cylinder between shoulder and tip with 0.001 mm numerical allowance.
Only the four LA1951 profile checks have residual volume. These interface checks
do not cover surrounding bench hardware or guarantee unvignetted illumination.

## Replay with local vendor files

Use the cache layout in the [lens seating check](../discovery/mounted-lenses.md)
with the eight carriers and two adapters also cached under their vendor names.
Put their drawings in `$drawings` as part numbers with slashes replaced by
underscores and a .pdf suffix. Each catalog record supplies vendor references.
Run from the repository root with CAD dependencies installed.

```sh
mkdir -p build/cell-review
uv run python scripts/catalog/shared/check_cell_mounts.py "$OPTOMECH_CACHE/step/thorlabs" > build/cell-review/males.jsonl
uv run --with pymupdf python scripts/catalog/shared/check_cell_mounts.py "$drawings" build/cell-review/males.jsonl build/cell-review/cell-mounts.csv
diff docs/catalog/reports/cell-mounts.csv build/cell-review/cell-mounts.csv
diff docs/catalog/reports/cell-mounts.json build/cell-review/cell-mounts.json
uv run python scripts/catalog/shared/check_cell_solids.py > build/cell-review/cell-solids.csv
diff docs/catalog/reports/cell-solids.csv build/cell-review/cell-solids.csv
```

Both engines agreed on placement and engagement for all 1,686 orientations.
The 26 representative vendor STEP assemblies (13 mounting paths in both
orientations) had shoulder contact and no unintended stack collisions. To
check 26 representative assembled stacks, also cache TR30/M, 58-960, PH30/M
and BA1S/M and run
`uv run pytest -q tests/physics/mechanics/test_cell_mounts.py -k vendor_stacks`.
This checks for unintended collisions from the base up. The separate solid
checks above measure intended contacts that the scene collision check exempts.
