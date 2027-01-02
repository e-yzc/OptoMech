# Microscope objective barrel datums

Use the flat mounting shoulder as the axial reference. In the objective part frame,
+Z points toward the specimen. The STEP origin is halfway between the rear projection
and the nose. All distances here are in mm.

- The shoulder is at `-mechanical.length / 2 + mechanical.thread_length`.
  The thread length covers the whole projection behind the shoulder, including relief
  and lead-in. Usable thread engagement can be shorter.
- `mechanical.shoulder_to_nose` reaches the frontmost physical surface.
  `mechanical.barrel_profile` gives pairs of distance from the shoulder and outside
  diameter. A repeated distance represents a radial step. The revolved outline
  simplifies knurls, grooves, lettering and small chamfers.
- The specimen plane at nominal focus is `optical.parfocal_length` from the shoulder.
  The difference between this distance and the barrel length gives the space from
  the mechanical nose to the specimen plane. Use the supplier's
  `optical.working_distance` separately when allowing for a cover glass or a sample.
  A solid model alone cannot establish optical focus.

## Drawing and solid checks

Each Thorlabs record links its drawing and STEP file and records their SHA-256 digests.
The table uses the actual bearing face and front rim from each solid, rounded to the
precision of the catalog. WD and parfocal distances come from the drawings.

| Drawing | Rear projection | Shoulder to nose | Parfocal | Nose to specimen | WD |
|---|---:|---:|---:|---:|---:|
| [RMS4X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms4x/rms4x-e0w.pdf) | 4.5 | 26.3838 | 45.06 | 18.6762 | 18.5 |
| [RMS10X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms10x/rms10x-e0w.pdf) | 4.4958 | 34.27476 | 45.06 | 10.78524 | 10.6 |
| [RMS20X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms20x/rms20x-e0w.pdf) | 4.8 | 43.69 | 45.06 | 1.37 | 1.2 |
| [RMS40X](https://media.thorlabs.com/globalassets/items/r/rm/rms/rms40x/rms40x-e0w.pdf) | 4.5 | 44.268 | 45.06 | 0.792 | 0.6 |
| [MY5X-822](https://media.thorlabs.com/globalassets/items/m/my/my5/my5x-822/ttn189221-e0w.pdf) | 5 | 57.5 | 95 | 37.5 | 37.5 |
| [MY10X-823](https://media.thorlabs.com/globalassets/items/m/my/my1/my10x-823/ttn189222-e0w.pdf) | 5 | 64 | 95 | 31 | 31 |
| [MY20X-824](https://media.thorlabs.com/globalassets/items/m/my/my2/my20x-824/ttn189223-e0w.pdf) | 5 | 75 | 95 | 20 | 20 |
| [MY50X-825B](https://media.thorlabs.com/globalassets/items/m/my/my5/my50x-825b/my50x-825b-e0w.pdf) | 5 | 78 | 95 | 17 | 17 |

The RMS revision D drawings round barrel lengths to 0.1 mm. The solid dimensions
differ by at most 0.032 mm. Their nose clearance exceeds WD by 0.17–0.192 mm.
The 20X and 40X drawings call out a 0.17 mm cover glass. Leave that offset explicit
for all four, without assuming a particular cover glass for 4X or 10X.

## Edmund Optics and Mitutoyo

The [Mitutoyo M Plan Apo NIR drawing, E14020 p. 30](https://www2.mitutoyo.co.jp/eng/support/service/catalog/04/E14020.pdf#page=16)
gives the 5 mm mounting projection and 95 mm parfocal length. The catalog uses M26 ×
36 TPI for this family. The Thorlabs drawings mark W26 × 0.706. Confirm the thread
form on third-party adapters. Equal outside diameters alone cannot establish a match.

| Edmund part | Manufacturer number | Shoulder to nose | WD | STEP evidence |
|---|---|---:|---:|---|
| 46-402 | 378-822-5 | 57.5 | 37.5 | MY5X-822 solid identifies the same manufacturer number. |
| 46-403 | 378-823-15 | 64.5 | 30.5 | MY10X-823 has a different barrel length. |
| 46-404 | 378-824-16 | 75 | 20 | MY20X-824 identifies an earlier 378-824-5. |
| 46-405 | 378-825-17 | 78 | 17 | MY50X-825B solid identifies the same manufacturer number. |

Only 46-402 and 46-405 reference a Thorlabs solid through `mechanical.step_equivalent`.
The other two use a 34 mm outer envelope. For [46-403](https://www.edmundoptics.eu/p/10x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6833/)
the Edmund listing gives 0.5 mm less clearance than the Mitutoyo drawing (64 mm
barrel, 31 mm WD). The catalog keeps the Edmund dimensions. Confirm the delivered
revision before setting a sample stop.

Run `uv run pytest -q tests/parts/test_objective_barrels.py` to check the recorded
dimensions and equivalences. With CAD support and the corresponding files in the
local vendor cache, the same tests check the solids' digests, shoulder planes,
thread diameters and front rims. Missing solids skip only the CAD checks.
