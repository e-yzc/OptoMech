# The parts catalog

See [Importing supplier tables](catalog-ingestion.md) for CSV and YAML batches.

How a part record is written, what each key means, and how the engine reads it. The scene format that uses these
parts is in [SCENE.md](../../optomech/scene/SCENE.md).

## Where records are

- One YAML file per part: `optomech/parts/catalog/<vendor>/<file>.yaml`, with `<vendor>` in lower case
  (`thorlabs`, `edmund`, `generic`).
- The file name is the part number with `/` replaced by `_` (`CS165MU/M` is `CS165MU_M.yaml`).
- A scene names a part by its `part_number`. The lookup ignores case. A part number may be used by one vendor only.
- Catalog sources include
  - **Thorlabs**: real parts, read from the vendor's product pages, drawings, spec sheets and lens files.
  - **Edmund Optics** uses the stock number without its leading #. Quote it in YAML.
    The [Edmund catalog checks](edmund-catalog.md) cover optics, mounts, posts, holders, bases and breadboards.
  - **Generic**: a generic set of parts for free exploration. No one sells them. They trace and mount like any
    other part. Do not mix them with commercial parts in a setup someone will build.
- The records are not guaranteed to be accurate. Check a number a result depends on against the vendor's current
  specification.

## Units

- Lengths in mm, including diameters, radii and thicknesses.
- Wavelengths in nm (`wavelength_range_nm`, `design_wavelength_nm`). A fibre's mode field and core diameters are in
  um, as their keys say (`mode_field_diameter_um`, `core_diameter_um`).
- Angles in degrees. Reflectance, transmittance and efficiency are power fractions from 0 to 1.
- `.inf` is an infinite radius (a flat face). JSON output writes it as the string `"inf"`.

## A record

```yaml
part_number: LA1509-A
vendor: Thorlabs
description: N-BK7 plano-convex lens, 1 inch diameter, f = 100 mm, AR coated 350-700 nm
kind: lens
optical:                      # what the tracer needs
  wavelength_range_nm: [350, 700]
  coating: "A: broadband AR 350-700 nm"
  ar_reflectance: 0.005
  r1: 51.5
  r2: .inf
  thickness: 3.59
  material: N-BK7
  clear_aperture: 22.86
mechanical:                   # what layout and collision checks need
  diameter: 25.4
  edge_thickness: 2.0
  step:                       # the vendor body, and where the part frame sits in it
    url: https://media.thorlabs.com/globalassets/items/l/la/la1/la1509-a/4435-e0w.step
    origin: [0, 0, 0]
    x: [1, 0, 0]
    z: [0, 0, -1]
    audit: {checked: 2026-12-08, status: agrees, ...}   # written by `optomech audit --record`
nominal:                      # vendor-quoted figures that tests compare with the record
  wavelength_nm: 587.6
  efl: 99.7
  bfl: 97.3
commercial:
  checked: 2026-12-07
  url: https://www.thorlabs.com/item/LA1509-A
source:                       # where the numbers come from
  checked: 2026-12-07
  url: https://www.thorlabs.com/n-bk7-plano-convex-lenses-ar-coating-350---700-nm?pn=LA1509-A
  note: ...
```

## Top-level keys

| Key | Required | Meaning |
|---|---|---|
| `part_number` | yes | The vendor's part number, as a scene writes it |
| `vendor` | yes | `Thorlabs`, `Edmund Optics` or `Generic` |
| `description` | yes | One line, as a person would say it |
| `kind` | yes | One of the kinds below |
| `optical` | optics | What the tracer needs. Its keys depend on the kind (below) |
| `mechanical` | yes | Outer dimensions, and for hardware how it holds an optic and stacks. `step` points at the vendor body |
| `nominal` | no | Vendor-quoted figures, such as a lens's `efl` and `bfl` (mm) at `wavelength_nm`, that tests compare with the record |
| `commercial` | no | Only `url` (the item page), `checked` (a date) and `price_usd` (a positive number). Commercial parts carry no price. A generated part's price is suggestive only |
| `source` | yes | Where the numbers come from: `url`, `checked` (a date) and a `note` |

Kinds:

- Optics: `lens`, `mirror`, `beamsplitter`, `filter`, `grating`, `polarizer`, `waveplate`, `faraday_rotator`,
  `prism`, `phase_plate`, `aom`, `detector`, `block`.
- Hardware: `mount`, `adapter`, `post`, `post_holder`, `base`, `breadboard`.
- A single-mode fibre: `fiber`.

The loader refuses a record with a missing or unknown top-level key, an unknown kind, or a hardware kind without its
required `mechanical` keys, and names the file and the key. The keys inside `optical` are checked against the scene
format when a scene uses the part.

## How the tools show a record

`optomech parts` and the MCP tool `list_parts` give each part's `part_number`, `vendor`, `kind`, `description`,
`body_audit` (below) and `orderable` (false for a generated part). `list_parts` and `get_part` add `specs`: the keys
of `nominal`, `optical` and `mechanical` in one flat mapping, without `step`. `get_part` also gives `source` and
`vendor_body_cached` (whether the vendor STEP file is in the local cache).

## Optical keys by kind

Every optic may have `wavelength_range_nm: [min, max]` (the band its coating or glass is specified for) and
`coating` (the vendor's name for it). The report names each source outside an optic's band in
`wavelength_mismatches`. `clear_aperture` (mm) is where light passes: the tracer stops light between it and
`mechanical.diameter` (the bezel). Every optic except a prism needs `mechanical.diameter`, or `optical.size` for a
rectangular one.

- **lens:** `r1`, `r2` (signed radii), `thickness` (the centre thickness), `material`.
  - An asphere adds `conic1`, `conic2` and `asphere1`, `asphere2` (`[A4, A6, ...]`, the sag convention of SCENE.md).
  - A coated lens adds `ar_reflectance`: the vendor's bound on the average reflectance per face, used inside
    `wavelength_range_nm`. Outside that band the tracer uses bare-glass Fresnel reflection.
  - A cemented lens has `radii` (every face in order), `thicknesses` (one per glass) and `materials` (one per glass)
    in place of `r1`, `r2`, `thickness` and `material`. Its faces are spheres or planes.
  - A cylindrical lens adds `cylinder_deg` (the curved direction, turned about the axis, as in SCENE.md). A
    rectangular one has `optical.size: [width, height]` (width along the curve) in place of `mechanical.diameter`
    and no `clear_aperture`.
  - A toroidal face is `[radius_x, radius_y]`.
- **mirror:** `reflectance`, optional `radius` (positive is concave toward the side the axis points to). A conic
  mirror adds `conic` (and optional `asphere`) to its vertex `radius`: an on-axis parabola of focal length f is
  `conic: -1`, `radius: 2f`.
- **beamsplitter:** `reflectance` and optional `transmittance` (default `1 - reflectance`; give both for a lossy
  coating), optional `phase_deg` (the reflected amplitude's phase against the transmitted one, default 90). A cube
  has `mechanical.cube_side`; a plate has `mechanical.thickness`. A polarizing cube has `polarizing: true`,
  `extinction_ratio` (Tp / Ts) and optional `reflected_extinction_ratio` (Rs / Rp) instead of `reflectance`.
  `nominal.substrate` (the glass) and, for a plate, `nominal.wedge_arcmin` let a scene trace the glass with
  `trace_substrate: true`. Without that the splitter is an ideal plane.
- **filter:** `transmittance`, optional `reflects: true` (what it does not pass is reflected; default absorbed),
  `mechanical.thickness`. A graded filter adds `transmission_profile` (the scene's form, SCENE.md).
- **grating:** `lines_per_mm`, `reflects` (true for a reflection grating), and `efficiency` (absolute, of orders 1
  and -1 alike) or `blaze` (efficiencies from scalar blaze theory), optional `clear_aperture`;
  `mechanical.diameter` or `optical.size`, and `mechanical.thickness`. The scene chooses the order.
- **phase_plate:** `phase` (the scene's form), `design_wavelength_nm`, `dispersion`, `reflects`, optional
  `clear_aperture`; `mechanical.diameter` and `mechanical.thickness`. An axicon is `phase: {axicon: {cone_deg,
  material}}` with `dispersion: refractive`.
- **polarizer:** `extinction_ratio` (Tmax / Tmin), `transmittance` (of light along the transmission axis),
  `clear_aperture`. The scene sets `transmission_axis_deg`.
- **waveplate:** `retardance` (`quarter`, `half`, or a number of waves), `design_wavelength_nm` (where the
  retardance holds), `order` (0 for a zero-order plate), `clear_aperture`. The scene sets `fast_axis_deg`.
- **faraday_rotator:** `rotation_deg` (at `nominal.wavelength_nm`; the engine keeps it at every wavelength),
  `transmittance`, `clear_aperture`. Its `mechanical.diameter` and `thickness` are the housing's, centred on the
  element's position.
- **prism:** `profile` (its convex outline: corners `[a, b]`, a along the element axis, b along its local x),
  `height` (centred on the position), `material`, optional `ground_faces` (1 is the side from corner 1 to corner 2)
  and `ar_reflectance`. It has no `mechanical.diameter` and stands on a platform mount.
- **aom:** `rf_mhz` (centre frequency), `rf_band_mhz: [low, high]`, `acoustic_velocity_m_s`, `crystal_index`,
  `interaction_length` (mm), `efficiency` (first order at the Bragg angle, full RF power), `clear_aperture`;
  `mechanical.diameter` and `thickness` are the housing's.
- **detector:** a camera sensor has `size: [width, height]` (width in the table plane) and `pixel_um`. A round
  detector has `mechanical.diameter` instead. A housed sensor held by an optic mount (a photodiode) has
  `mechanical.diameter`, `mechanical.thickness` (the housing behind the sensitive face) and `clear_aperture` (the
  sensitive area: it counts only what lands within it).
- **block:** a beam dump has `mechanical.diameter`, `mechanical.thickness` and `clear_aperture` (the absorbing
  opening). A pinhole has `hole_diameter`, and an iris `hole_range: [min, max]` (the openings a scene may set with
  `opening`), in place of `clear_aperture`. The part stops everything outside the hole.

**Spectra.** A `reflectance`, `transmittance` or grating `efficiency` may be a spectrum in place of a number, in
the scene's forms: a table `{wavelengths_nm, values}`, an edge `{edge_nm, below, above, width_nm}`, or a band
`{band_nm, inside, outside, width_nm}`. A table is never extrapolated: a source outside it is refused. A mirror's,
beamsplitter's or filter's spectrum may add `aoi_deg` (the angle of incidence the vendor's curve is given at) and
`n_eff` (the coating's effective index, default 2.0, which sets how far the curve shifts with angle). Where the
vendor gives s and p apart, the value is `{s: ..., p: ...}`, and a mirror or beamsplitter may add `sp_phase_deg`;
such a part turns polarization on for the scene.

## Single-mode fibres

A fibre is not an element on the table. It is the mode a detector's face couples into (`fiber: PART` on a
detector, SCENE.md). It is a line of a scene's parts list of its own (`kind: fiber`, `used_by` its detectors), with
`unit: m`: a scene gives no fibre length, so the line counts 1 m per detector, says so in its `note`, and the
list's `assumptions` name that length for the totals.

- `optical.wavelength_range_nm`: the band where the fibre is single-mode. A source outside it is refused.
- `optical.mode_field_diameter_um`: the vendor's mode field diameters (1/e²), each `{wavelength_nm, value,
  tolerance}` or `{wavelength_nm, min, max}`.
- The cutoff, given once: `cutoff_nm` (optional `cutoff_tolerance_nm`), `cutoff_range_nm: [min, max]`, or
  `cutoff_max_nm`. A step-index model fitted to these gives the mode field diameter at any wavelength in the band.
- `optical.na` and `optical.core_diameter_um`: recorded as stated, not used by the model.
- `mechanical.cladding_diameter` and `mechanical.coating_diameter` (mm). No `mechanical.step`: a fibre has no body.
- A generated fibre's `price_usd` is per metre. The Thorlabs fibre records carry no list price: the parts list names
  them under `unpriced`, as any part without one.

## Mechanical keys by hardware kind

- **mount:** `optic_diameter` (the optic it holds), `axis_height` (bottom of the mount to the optical axis),
  `width`, `thickness`. Optional:
  - `also_holds`: other optic diameters the vendor says it secures.
  - `clear_aperture`: the opening light can pass (default `optic_diameter`).
  - `adjust_range_deg`: how far the axis may tilt out of the table plane (plus or minus). Absent means no tilt.
  - `seat_depth` (front face to the optic's seat) and `post_offset` (front face to the post hole), for a
    front-loading mount. Without `seat_depth` the optic sits mid-body over the post.
  - `front_plate_thickness`: a kinematic mount's front plate, which tilts with the optic while the body stays
    upright.
  - `max_optic_thickness`: the thickest optic the bore takes. A scene with a thicker optic is refused. Absent means
    no bound is known, not that any thickness fits.
  - `rotates: true`: a rotation mount. Informational: any mount may hold an optic at any angle.
  - `style: platform`: carries a cube or a prism on top; `axis_height` is then to the centre of the optic and
    `height` is the body's height.
  - `style: clamp`: holds a rectangular lens between two arms. It has no `optic_diameter` or `axis_height`; its keys
    are `max_optic_height`, `base_height`, `top_height`, `seat_x`, `seat_y`, `body_x`, `body_y`, `rods`, `width`
    and `thickness`, in its part frame.
- **detector with its own tap (a camera):** `width`, `thickness` (along the optical axis), `height`, `axis_height`
  (tapped face to the sensor centre), `tap_offset` and `body_offset` (the tap axis and the housing centre from the
  sensor plane, along the direction the light travels: negative is toward the light). It needs no optic mount.
- **adapter:** `length`, `diameter`. A thread adapter that sits in a tap and adds no height.
- **post:** `length`, `diameter`.
- **post_holder:** `height`, `bore_depth` (how far a post can drop in), `diameter`, optional `bore_diameter`.
- **base:** `thickness`, `width`, `length`, `reach_min` and `reach_max` (from the holder axis to where the slot can
  take a table bolt), optional `hole_from_end`.
- **breadboard:** `size: [x, y]`, `thickness`, `pitch` (between tapped holes), `hole_inset` (edge to the first hole).

### Lens seating

For a measured seat, `shoulder_x` is the signed axial position of the fixed contact face in
the mount frame. `shoulder_aperture` and `ring_aperture` give the opening diameters at their
respective contact planes. `clear_aperture` is the optical limit, which can be smaller.
`ring_thickness` identifies the movable ring. On two-ring carriers the rear ring stays fixed.
A lens with `flat_rim_width` has a planar annulus of that radial width beyond its figured surface.

The model finds the minimum axial coordinate on the first face over the shoulder annulus and
the maximum on the last face over the ring annulus. Subtracting `shoulder_x` from the first
coordinate gives the mount centre relative to the lens midpoint. Subtracting that offset from
the last coordinate gives the ring face in the mount frame. Flipping the lens exchanges and
reverses the surface profiles. Mounts without a measured shoulder retain their previous placement.

For radial set screws, `screw_tip_diameter` gives the flat tip width in mm and
`screw_from_shoulder` gives its centre distance in mm along +X from the shoulder.
The placement check compares the tip span with the cylindrical rim of the oriented lens.
Partial coverage, a centre outside the rim, no overlap and a projecting ring trigger
warnings and lower the ranking of a candidate. Inspect bevels and available travel before use.

For a two-piece radial screw, `radial_screw` records the initial tip radius and angle from
+y towards +z around the local x axis. The STEP solid indices and volumes identify the pieces
to move together. Recheck those values whenever the vendor file changes.

### Fit fields

- A mount may specify `optic_diameter_range: [minimum, maximum]` for a continuous range.
  Set `optic_diameter` to the upper limit. The range takes precedence over the list of discrete sizes.
  `min_optic_thickness` applies at the contact edge and `max_optic_thickness` limits the glass within the bore.
- `post_thread` on a mount mates with `stud_thread` on a post. `length_between_shoulders: true` measures
  the post from seating face to seating face, including a full-width collar and excluding threaded projections.
- `post_diameter` on a holder names the supported post size. Use `bore_diameter` for a measured round bore.
  A holder's `base_thread` mates with the base's `holder_thread`, or directly with the board's `table_thread`.
  The base and board must agree on `table_thread`. Use `M4`, `M6`, `8-32` and `1/4-20` for these families.

## The vendor body and the part frame

Vendor STEP files are never shipped. `mechanical.step.url` says where the vendor publishes one, and `optomech
fetch` downloads it on request into a local cache. Without the file the engine uses its own model of the part,
built from the record.

`mechanical.step` also says where the engine's part frame sits in the file's own coordinates: `origin`, and the
directions of the frame's `x` and `z` axes. y completes a right-handed frame.

| Kind | Part frame |
|---|---|
| lens | Origin midway between the two vertices (of a cemented lens: its first and last). z is the optical axis, from the r1 face to the r2 face. A rectangular cylindrical lens has y along the curve and x along the cylinder axis. |
| mirror | Origin at the centre of the reflecting face. z is the normal, pointing out of the face. |
| beamsplitter (cube) | Origin at the cube centre. z is the normal of the splitting plane, y is up. |
| beamsplitter (plate) | Origin at the centre of the coated face. z is its normal, pointing out of the face. |
| filter | Origin at the centre of the coated face. z is its normal, the way the light passes. |
| polarizer, waveplate | Origin at the centre of the front face. z is its normal, the way the light passes. |
| faraday_rotator | Origin at the centre of the housing. z is its axis: light along +z is turned by `rotation_deg` from x toward y. |
| prism | Origin at the profile's [0, 0] at mid height. z is the element axis (the profile's first coordinate), x the profile's second, y the height (up at roll 0). |
| phase_plate | Origin at the centre of the face the light enters (the flat face of an axicon). z is its normal, the way the light passes. |
| aom | Origin at the centre of the housing. z is its axis, the way the light passes; the sound travels along +x. |
| grating | Origin at the centre of the ruled face. z is its normal (out of the face of a reflection grating, the way the light passes through a transmission one); the grooves run along y. |
| mount | Origin on the optical axis at mid thickness. x is the optical axis, pointing out of the front; z is up. A platform mount: the centre of the optic it carries. A clamp holder: on the post axis, at the height where the lens rests on the bottom arm, with y from the post toward the lens. |
| detector (camera) | Origin at the centre of the sensor. x is the direction the light travels, into the camera; z is up. |
| adapter | Origin at the centre of the lower end. z runs up the sleeve. |
| post | Origin at the centre of the bottom end. z runs up the post. |
| post_holder | Origin at the centre of the bottom face. z is up; x points along the thumbscrew. |
| base | Origin under the post holder hole, on the bottom face. x points along the slot; z is up. |
| breadboard | Origin at the corner with the smallest x and y, on the top face. z is up. |
| fiber | None: a fibre is the mode of a detector's face, not a solid. |

## The body audit

`optomech audit PART` measures the cached vendor body and compares its outer dimensions with the record.
`optomech audit PART --record` stores the outcome in the record as `mechanical.step.audit`: `checked` (date),
`status`, `measured` (the values read off the body; for an aspheric face its largest sag error and the number of
points compared, `{error, samples}`), `sha256` and `bytes` of the file, and `record` (a digest of the record's
numbers and frame at that time). `decimals` gives the number of saved decimal places in mm. A record
without that key uses three for dimensions and four for sag errors. Storage precision does not establish
physical accuracy. Only that command writes the audit. `status` is:

- `agrees`: at least one field was measured and every field measured is within tolerance (0.05 mm; 0.002 mm of sag
  for an aspheric face).
- `differs: FIELDS`: the fields out of tolerance.
- `not measured`: the body is on file and placed by its datum, but nothing of the record was compared: the audit has
  no rule for the kind (polarizer, phase plate and AOM so far), or none of the fields it reads is in the record.
- A field the rule reads but could not find on the body (an aspheric face with no point to sample) is named after
  the verdict: `agrees; not measured: asphere1 sag`.

What is measured, by kind: a lens's diameter, centre and edge thickness, radii (or each aspheric face's sag at
sampled points); a mirror's diameter, thickness and radius; a filter's, waveplate's and Faraday rotator's diameter
and thickness (the whole housing); a beam block's diameter, and its thickness where the body is round (an iris's
body also holds its lever and post); a grating's size (or diameter) and thickness; a prism's height only (vendors
bevel the corners, so the outline's extent is not the profile's); a cube's side; and the outer dimensions of the
hardware kinds.

`body_audit`, as `parts`, `list_parts` and `get_part` show it, is one of:

- `agrees (DATE)`, `differs: FIELDS (DATE)` or `not measured (DATE)`: the stored outcome. `, stale` is added when
  the record's numbers or frame changed since, and the stored verdict then no longer holds.
- `none`: the body was never compared.
- `synthetic`: a generated part. No vendor body exists.
- `no body (fiber)`: a fibre.

The audit bounds a part's outer shape. It says nothing about a prescription or a coating, and it does not measure
bore depths, slots or thread positions.

## Generated parts

`optomech/parts/catalog/generic/` is written by `optomech/parts/generic.py`, never by hand. Change the
generator and run `uv run optomech generic --write`; `uv run optomech generic` names any record that differs.
A generated record differs from a vendor one in three ways: `source` has `synthetic: true`, the `generator`
version and its `seed`; there is no `mechanical.step`, because the engine's model is the part; and `commercial` has
only a suggestive `price_usd`. The parts list names a generated part under `not_orderable`.

## Adding a part

1. Write the record from the vendor's page, drawing or lens file. For a lens, `optomech lens-import FILE` drafts
   one from a Zemax or CODE V file, and `optomech lens-audit PART FILE` compares a record with one.
2. Give it its `mechanical.step` url and part frame. Run `optomech fetch PART` and check the frame on the catalog
   page (`optomech catalog`), where the vendor body, the engine's model and the frame axes are drawn on top of
   each other.
3. Run `optomech audit PART --record` and commit the record once it agrees. Run it again after any change to the
   record's numbers or frame. Never commit the vendor's file.
4. A fibre has no body: cite the vendor's spec sheet in `source.url` and skip steps 2 and 3.

## Refreshing the materials index

The [materials index](../../optomech/scene/guide/materials.md) and generated section of `materials.yaml`
use the [CC0 refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database)
packaged in Optiland 0.6.0. Supply that version's unpacked data directory.

```bash
uv run python scripts/catalog/shared/import_glass.py /path/to/optiland/database/data-nk
uv run pytest -q tests/parts/test_material_data.py
```

The importer preserves curated names and aliases and excludes ambiguous normalized names.
It checks glass indices at the d, F and C lines and tests dispersion across each published interval.
These records describe the real refractive index only. Verify current glass availability separately.

## Objective barrels, connector plates and measured lens rims

An [infinity objective](objectives.md) stores its air NA, magnification, tube lens
focal length, effective focal length, estimated pupil diameter, working distance
and parfocal length under `optical`. The physical outside diameter belongs under
`mechanical.diameter`. A catalog objective traces as `ideal_lens`.
Its mechanical frame has +Z toward the specimen. Supply `external_thread`,
`thread_diameter`, `thread_length`, `shoulder_to_nose` and the total `length`.
See [barrel profiles and exact OEM matches](objective-barrels.md).

A separate `objective_adapter` provides `internal_thread`, `external_thread`,
`thread_depth`, `thread_diameter`, `shank_diameter`, `diameter`, `length` and
`clear_aperture`. Its positive Z axis points toward the specimen. Relative to
the seating face, `body_front_z` is the rear limit and `shoulder_to_seat` is
the objective bearing face. Set `carrier_seat` to `internal` for a stop at
`thread_seat_x` or `front` for a flange at `thread_front_x`. See the
[carrier measurements](objective-hardware.md).

A `fiber_mount` takes the part slot of a detector or Gaussian source with a separate `fiber` field.
A `fiber_cable` names a matching optical fibre, operating band and polish angle.
Mechanical dimensions include the connector, nominal key width, tip-to-tip length,
jacket diameter, plug front and boot exit relative to the core, plug diameter and
`tip_from_stop` along the inward ferrule axis at first contact. The latter has the
opposite sign to YAML `tip_offset_mm`. See [patch cord measurements](fc-cable-step.md).
Use the [mounted receiver example](../../examples/fiber_mount.yaml). The active datum
is the ferrule stop. The plate front sits at `plate_front_x` along the incoming axis.
A threaded carrier needs a matching `internal_thread` and measured `thread_seat_x`.
The offset of the carrier centre is the plate front coordinate minus the thread seat
coordinate. See [FC mounting](fc-adapter-step.md) for the physical installation.

On round lenses `rim_lands` lists the measured, disjoint cylindrical contact intervals
in mm relative to the vertex midpoint, in order along the unflipped lens axis.
Flip reverses and negates the intervals. The screw centre margin is the maximum of
the signed margins to each interval, so a bevel between cemented elements remains
a gap. The measured interval endpoints are compared to STEP within 0.001 mm.

## Lens verification and line coatings

The [discovery workflow](../discovery/README.md) records a `lens_check` for lenses admitted
through an optical prescription check. Its `tier`, `bfl_error_mm`, `bfl_tolerance_mm` and `digest` describe
the admission check. The digest covers the SKU, supplier, source, nominal data and
optical and mechanical parameters. `source.geometry_from` identifies related SKUs used
for an inferred prescription. On a lens with `mechanical.cell_thread`, the diameter and
profile describe only the glass. For a [measured assembly](../discovery/mounted-lenses.md),
`mechanical.cell` supplies the housing, thread shoulder and ring offsets for blocking and CAD.
A cell without measured geometry is limited to optical simulation. Neither accepts a bare holder.

`optical.coating_lines_nm` lists individual wavelengths in strictly increasing order,
for example `[532, 1064]`. A laser-line model has no continuous `wavelength_range_nm`
or scalar `ar_reflectance`. The wavelength diagnostic flags other wavelengths, including
those between two specified lines.
