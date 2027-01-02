# FC patch cables at first ferrule contact

Both Thorlabs cables below use 780HP fibre over 780–970 nm. Their drawings specify
two ceramic ferrules, 2.0 mm narrow keys, a yellow 3 mm PVC jacket and an overall length
of 1000 to 1075 mm. The jacket cylinder in each STEP has radius 1.5 mm. Use the drawing
for length. The path and the remote connector in a CAD file illustrate a particular
layout. They do not define the route on a bench.

| Cable and drawing | Adapter | Boot | STEP polish | Key faces | Tip offset | Free shoulder gap |
| --- | --- | --- | ---: | --- | ---: | ---: |
| [P1-780A-FC-1, rev E](https://media.thorlabs.com/globalassets/items/p/p1/p1-/p1-780a-fc-1/22555-e0w.pdf) | SM1FC | Yellow | 0° | +Y | 0 mm | 0.4572 mm |
| [P3-780A-FC-1, rev B](https://media.thorlabs.com/globalassets/items/p/p3/p3-/p3-780a-fc-1/ttn172568-e0w.pdf) | SM1FCA2 | Green | 8° | −Y | −0.078416 mm | 0.3102 mm |

## Datum and seating

Start with the [adapter stop](fc-adapter-step.md). For these measurements +X follows
the **ferrule** from the exposed tip into the plug. The APC ferrule axis tilts toward
+Z by 4.05° from the adapter axis. The plug origin is the intersection of the polished
plane with the ferrule axis. The vendor files model a centre hole, so locating the core
requires extending the plane. Both records use the plug at maximum Z in the original
STEP. The [P1](../../optomech/parts/catalog/thorlabs/P1-780A-FC-1.yaml) and
[P3](../../optomech/parts/catalog/thorlabs/P3-780A-FC-1.yaml) records store the file
hashes and the transforms. Clock the key as shown before seating the tip.

The flat PC face meets the stop directly. The APC facet is tilted, with outward
normal (−cos 8°, 0, −sin 8°) in the keyed plug frame. The leading point extends
0.068584 mm beyond the core. The 45° conical bevel meets
the stop at its 0.635 mm inner radius. At ferrule radius 1.25 mm the cone starts
0.693416 mm behind the core. Moving the core toward the incoming light by
0.693416 − (1.25 − 0.635) = 0.078416 mm brings the cone into contact.
This displacement follows the tilted ferrule axis. It is distinct from the 4.05°
mechanical compensation and the optical refraction angle.

Both stops are within 0.000001 mm of the seated ferrules in the nominal CAD models.
The next connector shoulder sits at X = 3.6068 mm in both adapters. The corresponding
plug shoulders sit at X = 4.064 mm and 3.917 mm at first contact. Their differences
give the free gaps above. Neither drawing specifies spring travel or force.
These gaps cannot establish compression, preload, nut engagement or the final
optical position after locking. Check those values on the actual assembly.

## Key and cable clearance

The P1 key measures 2.032 mm in a 2.159 mm slot. The resulting 0.127 mm total play
permits rotation. The P3 key also measures 2.032 mm but its slot measures 2.030 mm.
The centered geometry overlaps **1 µm per flank**. Both patches lie on the key,
with a combined intersection of about 0.000236 mm³. Keep this fit flagged and
confirm insertion and clocking before use. Neither coupling nut intersects its
adapter in the unloaded model. The vendor solids omit helical thread contact.

The first plug extends 56.891 mm for P1 and 56.822416 mm for P3 from the core to
the boot exit. The knurled nuts span 9.992059 mm across Y in the keyed frame.
The boot spans 40 mm along the axis with a maximum diameter of 6.096 mm.
Reserve clearance for bending and for turning the nut. Neither drawing gives
a minimum installed bend radius.

Run `uv run pytest -q -rs tests/parts/test_fc_cable_step.py` with the two cable
and two adapter STEP files cached. The tests verify file hashes and measure
actual contact, angle, key interference and shoulder gaps. Missing CAD files
cause skips. The offline tests still check the stored plug audits and fibre band.
