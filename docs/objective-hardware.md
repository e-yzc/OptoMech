# Seating objectives in LMR1/M

Remove the retaining ring supplied with the [LMR1/M](https://media.thorlabs.com/globalassets/items/l/lm/lmr/lmr1_m/0002-e0w.pdf).
Face the open SM1 end toward the specimen. Positive distances below run along the
optical axis toward the specimen, in mm from the carrier origin. The internal
shoulder and open face lie 9.144 mm apart in the carrier STEP.

| Adapter drawing | Objective interface | Carrier contact | Adapter rear | Objective shoulder | Depth to stop or exit |
| --- | --- | ---: | ---: | ---: | ---: |
| [Thorlabs SM1A3](https://media.thorlabs.com/globalassets/items/s/sm/sm1/sm1a3/0165-e0w.pdf) | RMS | −4.064 | −4.064 | 1.016 | 5.080 |
| [Edmund 19-398](https://www.edmundoptics.eu/document/download/519773) | RMS | 5.080 | −2.920 | 13.080 | 9.000 |
| [Thorlabs SM1A27](https://media.thorlabs.com/globalassets/items/s/sm/sm1/sm1a27/21771-e0w.pdf) | Mitutoyo W26 | 5.080 | 2.032 | 11.049 | 5.334 |

Install SM1A3 plain side first until it reaches the internal shoulder. Its spanner
slots face the objective. The flanges on 19-398 and SM1A27 seat against the open
face. Substituting 19-398 for SM1A3 moves the objective shoulder 12.064 mm
toward the specimen for a stationary carrier. To keep the focus fixed, move the
carrier the same distance away from the specimen. The 19-398 rear bore is only
15 mm across. Check pupil clearance separately.

Add the barrel's `shoulder_to_nose` to the objective shoulder position for the
mechanical tip. Add the optical parfocal length to the same shoulder position
for the nominal focus. Their difference is the axial clearance to the focus.
Keep the manufacturer's working distance as a separate specification.

## Checks against solid models

With the CAD extra and the vendor files already in the local cache, run
`uv run pytest -q tests/parts/test_objective_hardware.py`. The contact tests skip
missing files. They check opposing planar faces at the tabulated stations within
0.001 mm. Matching nominal thread labels alone cannot establish contact.

For the following twelve assemblies we also intersected the two pairs of mating
STEP solids and measured the shortest distance between the objective and the
carrier body. All three adapters seated without carrier overlap. All twelve
objective shoulders reached their seats.

| Adapter | Thorlabs objective STEP files | Minimum carrier clearance, mm | Objective and adapter intersection |
| --- | --- | ---: | --- |
| SM1A3 | RMS4X, RMS10X, RMS20X, RMS40X | 1.143 | none |
| 19-398 | RMS4X, RMS10X, RMS20X, RMS40X | 4.553 | within the threaded section |
| SM1A27 | MY5X-822, MY10X-823, MY20X-824, MY50X-825B | 1.321 | none |

The [19-398 STEP](https://www.edmundoptics.eu/document/download/519774) uses
a 19.615 mm cylindrical tap envelope. The RMS male thread envelope is 20.32 mm.
The resulting intersections measure 92.37, 92.28, 99.00 and 48.96 mm³ in
ascending magnification order. Each lies within the inserted thread length. The
simplified CAD body uses a nominal 20.32 mm mating bore. Verify engagement,
thread fit and tolerances on the hardware before relying on this combination.

The [Mitutoyo drawing](https://www2.mitutoyo.co.jp/eng/support/service/catalog/04/E14020.pdf#page=16)
gives a 5 mm rear projection, leaving 0.334 mm before the SM1A27 stop. For this
series the catalog maps Edmund's `M26 x 36 TPI` to the W26 × 0.706 BSW interface
shown on the adapter and [objective drawing](https://media.thorlabs.com/globalassets/items/m/my/my5/my5x-822/ttn189221-e0w.pdf).
M26 × 0.75 is incompatible. Edmund 46-402 and 46-405 share manufacturer part
numbers with the MY5X-822 and MY50X-825B STEP models. The seating estimates
for 46-403 and 46-404 rely on drawings. In particular,
[46-403](https://www.edmundoptics.eu/p/10x-mitutoyo-plan-apo-nir-infinity-corrected-objective/6833/)
lists 64.5 mm and 30.5 mm for barrel length and working distance where the
manufacturer gives 64 mm and 31 mm. Check the supplied revision.

## Edmund SM1 carriers

[13-787](https://www.edmundoptics.com/ViewDocument/prnt_13787.pdf) and
[13-788](https://www.edmundoptics.com/ViewDocument/prnt_13788.pdf) share the
1.035-40 UNS bore in section A-A. The former has an M4 post tap and the latter
an 8-32 tap. Remove the 3 mm retaining ring. In each carrier frame the stop
is at −5 mm and the front face at +6 mm. These give objective shoulders at
+0.080 mm for SM1A3, +11.969 mm for SM1A27 and +14 mm for 19-398.

All six adapter and carrier pairs reached their intended seating planes in
STEP. Both carriers represent the tapped bore at 26.035 mm diameter over
−4 to +6 mm. The 26.289 mm external SM1 model overlaps this region by
40.49 mm³ for SM1A3, 22.71 mm³ for SM1A27 and 68.51 mm³ for 19-398.
These overlaps are confined to the threaded interface. Confirm the physical
fit, especially on SM1A3 where the barrel must enter the carrier recess.
