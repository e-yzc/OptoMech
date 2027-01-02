# Checking a sequential export

The field grid in a solved singlet prescription now follows the same angle and weight conventions as a surface table. A saved grid needs an updated reader. Existing singlet files without a grid still default to the axis. No historical fields can be recovered from the lens geometry. Python and the CAD CLI retain a tolerancing study when optimizing within the original schema. The core CLI rejects this combined save. Vendor export warns about omitted optimization plans, saved import warnings and tolerancing studies. Optiland JSON retains the aiming mode and reference as OptoMech metadata. Verify the actual aiming settings in Optiland. Strict export rejects those losses.

**Zemax OpticStudio and CODE V imports remain untested.** A successful conversion checks the file writer. The following procedure separates file inspection, local reimport, independent reading and a destination trace.

## Reference packet

From the repository root, give the generator a saved candidate and a new directory. No optimizer run is required.

```sh
uv run python scripts/validation/exchange_reference.py solved.yaml reference --rays 4096
uv run python scripts/validation/exchange_reference.py solved.yaml repeat --rays 4096
uv run python scripts/validation/exchange_reference.py --compare reference repeat
```

The packet contains both vendor files, a JSON manifest and CSV rays. The manifest records the checkout revision, source and output SHA-256 digests, vendor diagnostics and the source model. The source hash identifies the actual input even on a dirty checkout. Review the diagnostics before opening the candidate. Keep the original YAML with the packet.

- Surface IDs are zero-based source rows including object and image. Distances belong to the preceding row. The first vertex sets the longitudinal origin. The object thickness is the object distance and the last optical thickness is the image gap in a centered system. Infinite distances and radii are strings. Each frame maps local columns to world axes. Coordinate breaks have no ray encounter. The comparator skips coordinate breaks and numbers the remaining physical encounters in order. It maps stop, terminal, index and last-surface IDs accordingly. It compares absolute vertex positions and axes because a coordinate break can split a single physical gap into several rows.
- Glass indices describe the medium after each traced surface. Wavelength keys are in nm, even for ZMX. Primary wavelength is a physical value. Field keys give horizontal and vertical angles in degrees. Weight lists in SEQ diagnostics follow descending wavelength order. The comparator matches each angle pair and wavelength to the reference within 1e−10 degrees or nm. It normalizes signed zero and rejects ambiguous matches. It calculates EFL after collapsing coordinate breaks to physical interfaces.
- Each distinct field and wavelength gets the same equal-area disk. For zero-based sample j of N, use radius sqrt((j+0.5)/N) and azimuth jπ(3−√5). CSV u and v are the normalized Cartesian coordinates. Paraxial aiming uses the entrance pupil. Iterative aiming targets the physical stop or the primary marginal radius according to the recorded reference.
- Match rays by wavelength, field pair and j. CSV terminal IDs use source numbering. Image and last-surface XY are in their respective local vertex frames in mm. For detected rays the last intercept is back-projected from the image ray to the last sag. This diagnostic assumes a unique nearby intersection and rejects failed convergence. Clipped, missed, total internal reflection and aiming failures have separate counts and blank intercepts. Incident power sums to one per field and wavelength before losses. RMS is the power-weighted radial spread about the detected power centroid of that group. EFL uses the centered paraxial model and is null for transformed or afocal systems.
- The comparator accepts reordered fields, wavelengths and CSV rows. Each packet must match its own manifest hashes for both vendor files and the ray CSV. Hashes can differ between independently generated packets. A hash mismatch identifies stale or edited data. Regenerate the packet from the edited file to compare the new optical model. A missing field, changed weight, material or vertex has its own location in the output. A nonzero exit means a difference or invalid input. For external measurements map the rows into this schema and keep the original destination report separately. Do not substitute a local reimport for measured data.

Use these absolute thresholds for a numerical transfer check before any adjustment. They are intended to reveal changes in the model, not assess fabrication quality.

| Observable | Allowance | Basis |
| --- | --- | --- |
| Ray identity, terminal surface, status and counts | exact | Discrete path decisions |
| Local XY and RMS radius | 1e−7 mm | Above numerical aiming and projection noise, well below a micron |
| EFL | 1e−6 mm | Allows accumulated first-order rounding across interfaces |
| Refractive index, geometry, weights and frame entries | 1e−10 in recorded units | Roundoff allowance for double precision text. Investigate catalog differences separately |
| Pupil coordinates and per-ray power | 1e−7 absolute | Allows final ray table rounding |

## Evidence and destination checks

On revision 13809aa with the compatibility changes, raw XFLN/YFLN/FWGN and XAN/YAN/WTF preserved the solved nine-field grid and an asymmetric pair with unequal weights. For the supplied cemented objective, OptoMech reimport of each format matched status and image XY exactly for 24,576 sampled rays. The packet comparison flagged the change from iterative to paraxial aiming. The front stop on that example makes it a weak aiming check. All 13,824 pair rays per format matched within the thresholds above. The regression suite also moves the stop inside the train and decenters a later surface.

Optiland 0.7.1 loaded all nine pair fields in each format and opened both objective files. ZMX reordered the fields with their correct weights. For SEQ, CodeVDataParser.parse returned field weights [1, 0.5] and wavelength weights [1, 2, 1]. The object returned by load_codev_file already had all unit weights before JSON serialization. The reader's field and wavelength setup calls omit the parsed weights. Check the original WTF and WTW lines directly.

In each commercial program, record version, glass catalogs, import messages and edits before refocusing. Check six rows including object and image, a 200 mm object distance, 4 mm pupil, stop S1, final gap 81.2952942544314 mm, N-BK7 and N-SF5, and S4 radius −80 mm, conic −0.5, A4 1e−7 mm⁻³ and A6 −2e−10 mm⁻⁵. Check (0°, 0°) and (1°, −2°) with weights 1 and 0.5, then 486.1, 587.6 and 656.3 nm with weights 1, 2 and 1 and primary 587.6 nm. Record default aiming before enabling iterative aiming. Compare the same rays and record pass, discrepancy or untested for each observable. MTF needs separate diffraction and sampling conventions.

## Fluorescence relay feasibility

Run `uv run python scripts/validation/check_fluorescence_branch.py /path/to/kit/fixtures/assembly.yaml`. The [reduced bench](../../examples/fluorescence_branch.yaml) keeps the point source and seven components, with the original IDs. The full and reduced benches each gave one camera branch, one hit per launch and no clipping for all 300 samples at 637 nm. The maximum absolute world-coordinate difference across 15 encounters was 0 mm. The check also compares incident directions. This establishes geometric agreement for these launches only. The script rejects multiple detected branches before comparison.

| Order in propagation | World vertex coordinates along travel (mm) | Medium after each encounter | Clear radius (mm) |
| --- | --- | --- | --- |
| objective s3, s2, s1 | x = 748, 746.5, 742 | N-SF6HT, N-BAF10, air | 5.715 |
| relay_2 s3, s2, s1 | x = 573.868, 568.168, 565.968 | N-BK7, SF5, air | 11.43 |
| relay_1 s3, s2, s1 | x = 273.95, 271.75, 266.05 | SF5, N-BK7, air | 11.43 |
| dichroic reflection | x = 110, y = 0 | air | 12.7 |
| longpass transmission | y = −58 | air | 10.55 |
| camera_lens s1, s2, s3 | y = −121.75, −125.75, −128.25 | N-BK7, SF5, air | 11.43 |
| camera sensor | y = −225.4713 | detector plane | 3.105 bounding radius |

All vertices are at z = 90 mm. Before the fold, y = 0 and the lens frames are (+Y, +Z, +X), traversed in reverse. The dichroic normal is (+X−Y)/√2 with local horizontal (+X+Y)/√2 and vertical +Z. After reflection x = 110 and the frames are (+X, +Z, −Y). The source at x = 763.706 emits toward −X with an 8° half-angle.

The first obstruction to a faithful sequential conversion is **dichroic**. A mirror proxy would discard the transmitted branch and wavelength-dependent split. A geometry-only proxy would also need explicit choices for the filter and coatings, polarization, finite cone and power distribution, hardware blocking and detector area and response. The reduced fixture remains a bench. No sequential prescription or buildability claim follows from this check.
