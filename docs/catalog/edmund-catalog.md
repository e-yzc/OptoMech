# Edmund Optics catalog checks

Use `uv run optomech parts --vendor "Edmund Optics"` for the current inventory. Each STEP-verified [record](../../optomech/parts/catalog/edmund/)
links the drawing under `source.url` and the STEP download under `mechanical.step.url`.
The stored audit includes the vendor file hash, part frame, measured dimensions and a digest of the model.
For [Mitutoyo NIR objectives](objectives.md), 46-402 and 46-405 use Thorlabs STEP models
of the same manufacturer part numbers. The 46-403 and 46-404 barrels use drawing dimensions.
The audit table covers direct Edmund STEP downloads.
Recheck the current vendor specifications before ordering. Drawing and CAD versions can change independently.

The [audit table](reports/edmund-audit.csv) lists the drawing and STEP hashes, checked dimensions and remaining checks.
The [lens and mount table](reports/edmund-mounts.csv) lists nominal candidates for the mechanical review batch of commercial round lenses
and mounts where at least one part is from Edmund. It flags aperture restrictions and hardware to inspect.
Regenerate it with `uv run python scripts/catalog/edmund/check_edmund_mounts.py > docs/catalog/reports/edmund-mounts.csv`.
Add `--include-prescriptions` to screen newer prescription-only lenses separately. These additional pairings have no assembly verdict.
The screen uses the unflipped catalog orientation and does not test the lens against a specific beam,
post height or assembled CAD model. A counterbore requires a through screw and may require removing a stud.

Of 1,380 candidates, 1,191 pair a Thorlabs lens with an Edmund mount and 72 pair an Edmund lens
with a Thorlabs mount. The other 117 use Edmund parts throughout. Of the 1,263 mixed pairs,
710 mounts reduce the lens clear aperture. For example, the 22 mm ring in 13-787 limits
the 24 mm clear aperture of 32-477. Trace the intended beam to check clipping.

## Uncoated singlets

The [singlet table](reports/uncoated-singlets.csv) compares traced and published back focal lengths
at 587.6 nm. The 24 Edmund double-convex lenses use the drawing prescriptions. None of
the 5, 6, 9, 35 or 40 mm diameters has a matching holder in this screen. For the 16 Thorlabs
plano-convex and six plano-concave lenses, the STEP sphere resolves rounded drawing
radii. For both vendors, STEP checks cover the diameter, centre and edge thickness,
both surfaces and the axial extent of the cylindrical rim. Clear aperture comes from
the drawing. The largest absolute back focal length difference is 0.051014 mm.

All 76 pairs of these Thorlabs singlets with Edmund mounts passed the contact check.
Of the 46 screw mounts, 32 cover the full tip and 12 cover only part of it with the
centre still on the rim. For LA1401 in 17-712 or 17-713, the centre misses the rim by
0.066 mm. The ring mount 17-716 seats LA1401 with no projecting ring.

## STEP contact checks

The [contact table](reports/edmund-step.csv) covers the same pairs. Every mount uses the audited vendor STEP.
Both parts use vendor STEP in 1,350 of 1,380 pairs, including 1,233 of the 1,263 mixed pairs.
The remaining 30 pairings use prescriptions for four doublets with disputed edge dimensions
and three V21 singlets without STEP files. See [Thorlabs evidence](catalog-ingestion.md#thorlabs-evidence).

To repeat a check with local files, run `uv run python scripts/catalog/edmund/check_edmund_step.py 13-787`.
Omit mount numbers for the full table. Verify the lens geometry column before comparing
runs. Missing lenses fall back to the prescription, and a different STEP hash stops the check.

The first pass intersects each unflipped lens with individual mount solids at the runtime
prescription position. Each shoulder and each of 513 movable rings has its own check.
At the 0.001 mm gap and 0.001 mm³ overlap limits, 1,197 were clear, 108 showed overlap,
73 had gaps and two had projecting rings. A catalog radius or thickness rounded to
0.1 mm can shift a contact by several micrometres.

The [second pass](reports/edmund-step-reseated.csv) uses the STEP glass to locate the shoulder and
ring contacts on all 183 flagged pairs. Run `uv run python scripts/catalog/edmund/check_edmund_step.py --reseat`
with the same cache and the first pass saved in `docs/catalog/reports/edmund-step.csv`. For spherical and
plane faces, this pass compares the measured profile at each contact opening with the
outer edges, including bevels. It keeps the optical midpoint fixed and shifts the carrier,
post and movable ring. All 181 gaps and overlaps cleared. The largest changes were 0.020988 mm at the
carrier and 0.035988 mm at the ring. The two projecting rings remain.
The second pass is a CAD check only. Scene placement continues to use the optical prescription.

The [screw table](reports/edmund-retention.csv) reports the separate retention screen at the
prescription position. Run `uv run python scripts/catalog/edmund/check_retention.py > docs/catalog/reports/edmund-retention.csv`
with the same cache. Of 858 pairs, 838 use lens STEP and 20 use prescriptions.
The screw covers separate cylindrical lands on a doublet without counting a bevel gap
as usable glass. The first and last X columns bound the full span. Tip overlap sums the
actual contact intervals. Of the 858, 390 have full tip coverage, 406 partial coverage
and 52 some overlap with the centre outside the rim. Ten have zero overlap.
Avoid LA1951 and its A, B and C variants and LA4021 in 58-851 and 58-854.
Check screw travel, preload and alignment even with full coverage.
The opposite gap estimates play at a centred position. It does not predict centring under load.

- The 12 mm Edmund 33-388 passes the solid contact screen in KS05/M, KS05K/M and
  KS05T/M. In the first two the tip centre sits 1.778 mm ahead of the shoulder.
  Only 1.904 mm of the 2.381 mm tip overlaps the rim. Check centring and preload.
  KS05T/M uses the rear ring as its shoulder and seats the front ring against the lens.
  The 40 mm 33-406 has no compatible catalog holder in this screen.
- On KS1 and KS1D, the screw tip is 2.38125 mm wide and centred 2.667 mm ahead of the seat.
  Of 44 pairs, 24 miss the rim at the screw centre and six more cover only part of the tip.
  The lens and mount table flags these cases. Check bevels and avoid loading a polished surface.
- AC127-025-A in 13-789 or 13-790 leaves the ring projecting about 0.068 mm. Check thread engagement.
- In 58-851 and 58-854 the STEP screw and tip retract together to the nominal lens radius.
  The opposite pins leave 0.1 to 0.3 mm of radial play. Verify centring when tightening the screw.
  Other set screws retain their downloaded positions. The CAD check does not simulate clamping.
- The two lower arcs in 13-590 and 13-591 lift a 25.4 mm optic by 0.035 mm. The effective centred
  opening is 22.83 mm. The 18-701 and 18-702 pages specify 76.2 mm while the drawings show 75 mm.
  The catalog uses 76.2 mm. No current cross-vendor lens pair exercises those two carriers.

## Selecting a support

| Joint | Selection rule |
|---|---|
| Optic to mount | For a continuous range, accept the endpoints and up to 0.001 mm of rounding. For discrete nominal sizes the existing allowance is 0.1 mm per listed size. |
| Optic edge to clamp | Check the stated minimum against lens edge thickness or flat optic thickness, allowing 0.001 mm of rounding. Unknown contact thickness needs verification. The existing maximum check uses the lens profile in the retaining annulus and allows 0.05 mm. |
| Mount to post | Match the tap to the stud. M4 and 8-32 are distinct. Check any required adapter and engagement depth. |
| Post to holder | Match a stated post diameter within 0.001 mm. For a measured bore the post can exceed it by at most 0.001 mm in screening. Zero or negative clearance produces a warning. The existing upper clearance limit is 0.5 mm. |
| Holder to base to board | Match each attachment independently. Use 58-995 or 58-996 with M6 hardware, and 53-355, 58-997 or 58-998 for 1/4-20. |

These are selection limits, not manufacturing tolerances. Check tolerances, thread engagement, lens bevels and
clamp travel before installation. The selector uses explicit interface fields when available and recognizes
legacy metric descriptions and Thorlabs metric support parts. It keeps Generic hardware separate.

## Examples checked with vendor bodies

The following arrangements use an optical axis parallel to +x, a lens at x = 75 mm and y = 50 mm,
and the first board hole at the world origin. All seven pass the non-mating collision check. The optic
solid is built from its prescription. All support hardware in that check uses vendor STEP geometry.

| Lens | Mount | Post | Holder | Base | Board | Beam height (mm) |
|---|---|---|---|---|---|---:|
| 32-477 | 13-787 | TR30/M | PH30/M | BA1S/M | MB4560/M | 75 |
| 32-477 | 13-787 | 58-952 | 58-978 | 53-355 | 56-933 | 100 |
| 32-477 | 13-787 | 58-952 | 58-978 | 58-997 | 56-933 | 100 |
| 32-477 | 13-787 | 58-952 | 58-978 | 58-998 | 56-933 | 100 |
| 32-477 | 13-787 | 58-952 | 58-972 | 58-995 | 54-638 | 95 |
| 32-477 | 13-787 | 58-952 | 58-972 | 58-996 | 54-638 | 95 |
| LA1509-A | 13-787 | 58-952 | 58-972 | 58-996 | 54-638 | 95 |

The collision checker skips mating parts. Separate glass and mount intersections returned zero
shared volume in all seven examples. The downloaded TR30/M post intersects the PH30/M locking hardware,
and the stud overlaps the modeled tapped hole. Check screw positions and thread engagement before assembly.
The four centre-tapped bases use one centreline slot and a screw head up to 10 mm in diameter.
The extra slots on the larger bases are outside the placement search.

### Axial seating of 32-477 in 13-787

With both vendor STEP files cached, run `uv run python scripts/catalog/edmund/check_edmund_seat.py`.
The convex surface touches the 23 mm shoulder. The post and mount centre are 5.25009 mm
downstream of the lens midpoint. Moving the original ring 0.28165 mm upstream brings its
contact face to −2.80009 mm in mount coordinates. This removes the original 15.65 mm³
intersection. Both contacts have zero gap and zero shared volume to six decimal places.

For a lens midpoint at x = 75 mm the model now puts the post at x = 80.25 mm. On the metric
board, direct mounting misses the hole by 5.25 mm. Base 58-995 reaches the hole at (100, 50) mm
and 58-996 reaches (75, 25) mm at the same 95 mm beam height. The exact offset changes with
the lens prescription and orientation. Inspect the assembly fields `mount_offset_mm` and
`ring_face_x_mm` for each installation.

### Reproduce the first optical check

Save this as `edmund.yaml` and run `uv run optomech trace edmund.yaml`. All 20 rays reach D.
The detector is a sampling plane. The 3 mm beam only tests the central region of the lens.

```yaml
table: {part: MB4560/M, corner: [-12.5, -12.5]}
elements:
  - name: L
    part: 32-477
    position: [75, 50, 75]
    axis: [1, 0, 0]
    mount: {optic_mount: 13-787, post: TR30/M, post_holder: PH30/M, base: BA1S/M}
  - name: D
    type: detector
    diameter: 10
    position: [125, 50, 75]
    axis: [1, 0, 0]
sources:
  - name: s
    type: collimated
    wavelength_nm: 532
    position: [0, 50, 75]
    axis: [1, 0, 0]
    diameter: 3
    rays: 20
```

## Drawing and model differences

- The limiting aperture of 13-787 is the 22 mm retaining ring. Its shoulder opening is 23 mm.
  The 38-290-INK lens has a 1.49 mm edge. It can use 13-789 but falls below the 1.9 mm minimum of 34-720 and 34-721.
- The 17-712 seat depth is 9.0 mm in STEP and 8.7 mm in the drawing. Verify it before relying on the face position.
- Post length excludes projecting screws. Remove the lower screw when full insertion requires it.
  The modeled bore depth of the Edmund holders excludes the 6.35 mm floor.
- The usable slot interval of 53-355 reserves clearance for a screw head up to 11.3 mm and a 25.4 mm holder.
  The STEP thickness is 9.5 mm. The drawing rounds to 0.37 inches.
- All 288 hole axes in the three board models match the drawing grids. The cylindrical surfaces do not verify thread pitch.
- The initial review withheld 32-626, 32-865 and 32-877. The traced back focal lengths differed from their
  published values by 0.253, 0.099 and 0.067 mm, above the former 0.06 mm check.
  They now pass the [adaptive BFL screen](../discovery/README.md), fresh STEP measurements and the
  shoulder and retaining-ring contact checks in 13-787. The 21 additional mount pairs all passed
  the solid contact screen. Check screw coverage separately.

## Rechecking a part

```sh
uv run optomech audit-dimensions 32-477 13-787
uv run optomech fetch 13-787
uv run optomech audit 13-787
```

The first command checks recorded dimensions offline. The last two require a vendor file and the CAD runtime.
Compare the returned file hash with the stored audit before accepting a new measurement.
