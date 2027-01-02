# Mounting an FC receiver in LMR1/M

Use an [SM1FC](https://www.thorlabs.com/terminated-fiber-adapters?pn=SM1FC) for a wide-key
FC/PC connector or an [SM1FCA2](https://www.thorlabs.com/terminated-fiber-adapters?pn=SM1FCA2)
for a narrow-key FC/APC connector. Each plate threads into the [LMR1/M](https://www.thorlabs.com/fixed-lens-mounts?pn=LMR1/M).
The carrier supplies the M4 × 0.7 post tap. The M8 × 0.75 thread on each connector barrel holds the FC plug.
Confirm the cable's key and polish independently of the glass fibre designation.

## Position and orientation

The catalog places the receiver at the centre of the annular ferrule stop. Local +X is the nominal
incoming beam direction, normal to the plate. The mounted connector extends toward +X.
The APC ferrule tilts toward +Z in the stored frame. The key faces −Y on SM1FCA2 and +Y on SM1FC.
Verify clocking after tightening. The adapter's mechanical tilt and the connector's polished facet angle
are separate inputs to the [fibre end model](../reference/fiber-end.md).

All lengths below are in mm. X positions are measured from the ferrule stop except for the last row.

| Measurement | [SM1FC drawing, rev I](https://media.thorlabs.com/globalassets/items/s/sm/sm1/sm1fc/0911-e0w.pdf) | [SM1FCA2 drawing, rev A](https://media.thorlabs.com/globalassets/items/s/sm/sm1/sm1fca2/ttn214353-e0w.pdf) |
| --- | ---: | ---: |
| Key class from drawing | 2.2 | 2.0 |
| STEP slot width | 2.159 | 2.030 |
| Ferrule axis relative to +X | 0° | 4.05° |
| STEP opening at stop | 1.270 | 1.270 |
| Overall axial span | 8.255 | 9.108921 |
| Connector envelope diameter | 10.795 | 10.668 |
| First surface X | −0.8382 | −1.464013 |
| Plate contact face X | −0.2032 | −1.464013 |
| Stop X relative to the LMR1/M centre | −3.8608 | −2.599987 |

The PC drawing gives the barrel end to stop distance as 7.4 mm. STEP gives 7.4168 mm.
The APC drawing gives about 1.5 mm from the stop to the emission face. STEP gives
1.464013 mm along the plate axis. A real plug can place the core end differently.
The through bore measures 1.27 mm in both files, rounded to 1.3 mm on the drawings.

## Thread seat and locking ring

The [LMR1/M drawing, rev C](https://media.thorlabs.com/globalassets/items/l/lm/lmr/lmr1_m/0002-e0w.pdf)
calls out the SM1 internal thread, the included SM1RR and the post tap.
Both adapter drawings specify the mating external SM1 thread (1.035 inch, 40 threads per inch).
All three STEP files represent the thread envelope as a 26.289 mm cylinder.

In the carrier frame the shoulder is at X = −4.064 mm. Seat the beam-facing plate surface against
it. Each plate is 2.54 mm thick. Remove the supplied ring before fitting the plate.
To check a possible locking position, the separate STEP test translates the 2.032 mm ring to
span X = −1.524 to +0.508 mm, against the back of the plate. The receiver scene omits the loose
ring. Both plate models meet the shoulder and the repositioned ring within 0.001 mm and
intersect each by less than 0.001 mm³. These checks do not establish thread engagement,
tightening torque, connector clearance with a cable attached or final clocking.

See the [patch cord checks](fc-cable-step.md) for first contact, shoulder gaps,
key interference and the [mounted relay](../../examples/fiber_ports.yaml).

## Reproduction

With the three files cached, run
`uv run pytest -q -rs tests/parts/test_fc_adapter_step.py`.
The test checks STEP SHA-256 hashes against the [records](../../optomech/parts/catalog/thorlabs/),
measures the ferrule stops and plate faces and intersects the solids at nominal placement.
It skips uncached files. Drawing SHA-256 values checked on 2026-12-31 are below.

| Drawing | SHA-256 |
| --- | --- |
| 0911-E0W | `f62104f70b43a5937cd1b801a22fa176f860e04e8c1ab1f6efcc42aac313e1c9` |
| TTN214353-E0W | `d130cce0b2f17db03b958d7915126362c265940696301c41ccdeb9cda9305c2f` |
| 0002-E0W | `799f5f4dd9d7a6c5e0b60c652f7e0486bbb3de8fe5f6afda2f72541ce88c924c` |
