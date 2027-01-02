# Thorlabs lenses with disputed edge thicknesses

Keep these eight lenses on prescription geometry for assembly. All eight local STEP
files matched the SHA-256 values in the [catalog](../../optomech/parts/catalog/thorlabs/).
Measuring each file in its stored `audit.measurement_frame` reproduced the edge
discrepancy. All other compared fields passed the 0.05 mm dimension check. The
measurement frames remain separate from the assembly frames, so caching these
files cannot silently change a mounted lens.

All dimensions are in mm. Excess is the STEP edge minus the vendor's nominal
edge. The last column gives the axial distance between the outer ends of the
straight sides after the bevels. On doublets it spans both elements, including
the gap between their cylindrical sides at the cemented interface.

| Part | Nominal edge | STEP edge | Excess | Straight side span |
| --- | ---: | ---: | ---: | ---: |
| AC254-050-C | 7.3 | 7.378743 | 0.078743 | 7.179965 |
| AC254-080-B | 6.4 | 6.680195 | 0.280195 | 6.441441 |
| AC254-125-A | 5.0 | 5.285350 | 0.285350 | 5.036965 |
| AC254-125-B | 10.0 | 10.233875 | 0.233875 | 9.991018 |
| LK1069L1-A | 4.0 | 4.073577 | 0.073577 | 3.790735 |
| LK1662L1-A | 3.8 | 3.954565 | 0.154565 | 3.671722 |
| LK1743L1-A | 5.1 | 5.182070 | 0.082070 | 4.899228 |
| LK1982L1-A | 5.3 | 5.539297 | 0.239297 | 5.256454 |

For the AC254 doublets, extend both outer spherical surfaces to the nominal
12.7 mm radius using the unrounded vertex coordinates. The general cemented-lens
audit groups vertices at 0.001 mm resolution and can give an edge value up to
0.000549 mm away from the table in this batch. Both methods give the same
verdict for each lens. For the LK singlets, measure from the end of the curved
face beside the bevel to the back plane. The displayed digits allow repeat
checks of the model and do not imply manufacturing precision.

Four straight side spans fall within 0.05 mm of nominal. Confirm which surfaces
the vendor dimensions refer to before changing the catalog or relying on the
available rim under a screw. A side span alone cannot establish screw contact.

Run `uv run pytest -q tests/parts/test_thorlabs_edges.py` with the CAD dependencies
and the local STEP cache selected by `OPTOMECH_CACHE`. The eight offline checks
always run. Each additional geometry check needs the corresponding cached file.
