# Thorlabs STEP exclusions for prisms, an iris and detectors

The seven files below match the SHA-256 hashes in their [part records](../../optomech/parts/catalog/thorlabs/).
The measurements use the original STEP axes. Each record deliberately omits its placement frame.
Keep these vendor bodies out of collision and assembly checks until the discrepancies are resolved.
The optical model can still use the specified prism profile, iris opening or active detector area.

See also [lens edge discrepancies](thorlabs-lens-edges.md) and the [exclusion list](../../scripts/catalog/shared/thorlabs-exclusions.csv).

## Dimensions that disagree

| Part | Catalog dimension | STEP measurement | Difference (STEP minus catalog) |
| --- | ---: | ---: | ---: |
| [PS991](../../optomech/parts/catalog/thorlabs/PS991.yaml) | 42.2 mm | 42.4 mm | +0.2 mm |
| [PS992](../../optomech/parts/catalog/thorlabs/PS992.yaml) | 63.4 mm | 63.6 mm | +0.2 mm |
| [ID50/M](../../optomech/parts/catalog/thorlabs/ID50_M.yaml) | 8.9 mm | 8.509 mm | −0.391 mm |

The Dove prism length is specified before beveling. Extend the two angled face planes
to the longest polished face. At Y = −5 mm on PS991 the intersections are Z = ±21.2 mm.
At Y = −7.5 mm on PS992 they are Z = ±31.8 mm. Both deviations exceed the ±0.15 mm
tolerance recorded from the vendor. A bounding box includes the effect of bevels and
would hide the difference. Confirm the unbeveled profile before accepting a replacement.

The iris file has 23 solids. Exclude the post, screw and adjuster lever, the three solids
narrower than 20 mm along X. The remaining rings and leaves span Z = 60.876549 to
69.385549 mm. The outer ring diameter is 79.375 mm, consistent with the rounded
79.4 mm specification. The thickness discrepancy remains. Confirm which faces define
the specified housing thickness before registering the file.

## Detector housings with no confirmed active plane

| Part | STEP SHA-256 prefix | Evidence in file coordinates |
| --- | --- | --- |
| [CS135MU](../../optomech/parts/catalog/thorlabs/CS135MU.yaml) | `20b9d0cc1727f1f5` | 69 shells, no solids |
| [CS235MU](../../optomech/parts/catalog/thorlabs/CS235MU.yaml) | `73af1e4518d696ae` | 69 shells, no solids |
| [CS505MU](../../optomech/parts/catalog/thorlabs/CS505MU.yaml) | `07655634b8bebfbb` | 69 shells, no solids |
| [PDP90A](../../optomech/parts/catalog/thorlabs/PDP90A.yaml) | `9e980587c380bb71` | Seven solids, including the cable |

Each Kiralux file spans 60.325 × 47.625 × 76.7342 mm along XYZ including projections.
The PDP90A housing spans 30.48 × 50.8 × 16.51 mm. Its cable is the largest solid by
volume and spans 200 mm along X. Using that solid would place the detector incorrectly.
These extents leave the sensing plane depth unknown. Confirm a mechanical drawing
dimension from the active plane to a modeled reference surface before placing the housing.

## Rechecking

With the local CAD environment and matching cached STEP files, run
`uv run pytest -q -rs tests/parts/test_thorlabs_exclusions.py`.
Missing files produce skips. The tests never download models. A passing exclusion
test reproduces the evidence for withholding a file from assembly use.

The same tests check the resolved LMR18/M rounding case. Its 0.75 inch optical height
converts to 19.05 mm and matches the measured bore axis. The file supports placement
at this height. The shoulder and ring bores both measure 15.748 mm. Keep the published
15.5 mm clear aperture for ray tracing.
