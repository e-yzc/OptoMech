# Scene format

A scene is one YAML file: a table, light sources, and optical elements built from catalog parts.
The engine traces it and reports what the light does and whether the hardware fits.

For two fields with different best foci, start with [the native and custom optimization examples](guide/design.md)
or request `scene_guide(topic="design")`. It includes the complete YAML and Python, a missing-ray check and
the expected results. Files named `examples/...` live in the source repository.
For one placement across several source positions or tolerances, see [folded imaging](guide/folded.md)
or request `scene_guide(topic="folded")`. The Python example scores all configurations together.

For manufacturing and placement errors, refocus and yield, see [bench and sequential tolerancing](../../docs/reference/tolerancing.md).
Use [optimize](guide/optimize.md) for alignment targets, worst-field objectives and feasibility limits.
Use [aiming](guide/aiming.md) to keep a pupil grid fixed while moving mirrors or to place a backing
behind an optical face. These bench calculations use the standard installation.

## Sequential prescriptions

Use `optomech sequential FILE` to trace a `kind: sequential` prescription in surface order.
See [sequential tracing](guide/sequential.md) for pupil sampling, bounded optimization,
PSF and MTF calculations and conversion to a bench scene.

## Conventions

- Lengths are in mm, wavelengths in nm, angles in degrees.
- The table is the xy plane and z is up. The table top is z = 0, so the z of a position is the beam height.
- An element's `axis` is its optical axis. For a mirror or a beamsplitter it is the surface normal (a filter's is too: the way the light passes).
  For a detector it is the direction the light travels: `position` is the sensor plane and the body lies behind it.
  Light reaching a detector from behind (against its axis) is taken by the body and not counted; the report says how much.
- Give a direction either as `axis: [x, y, z]` or as `yaw_deg` (angle from +x about z) with an optional
  `pitch_deg` (tilt up out of the table plane). Not both.
- A lens `position` is the midpoint between its two vertices. `flip: true` turns it around.
- A prism's `position` is its `profile`'s [0, 0] at mid height; its axis is the profile's first coordinate (see Prisms).
- Names must be unique across sources and elements, and are text.
- Every number is finite and at most 1e9 in magnitude (`.nan` and `.inf` are refused, except `.inf` for a flat
  radius or an ideal extinction ratio); `true` and `false` are not numbers.

## Top level

```yaml
name: 2x beam expander            # optional
table:                            # optional; needed for mounts
  part: MB4560/M                  # a breadboard from the catalog
  corner: [-112.5, -137.5]        # x, y of its corner; tapped holes start 12.5 mm in, on a 25 mm pitch
mount_defaults:                   # optional; merged into every element's `mount`
  post: TR30/M
  post_holder: PH30/M
  base: BA1S/M
sources: [...]
elements: [...]
optimize: {...}                   # optional, variables with targets or an objective and optional constraints
cages:                            # optional, with a table
  lift: [lift_lower, lift_upper]  # mirrors sharing a vertical four-rod frame
  readout: {center: [75, 0], members: [lens, sensor]}
obstacles:                        # optional keep-out boxes or convex solids
  - {name: wall, center: [150, 40, 60], size: [20, 80, 120], yaw_deg: 0}
fresnel:                          # optional
  ghost_order: 2                  # follow up to two Fresnel reflections (0 to 8, default 0)
children:                         # optional
  min_power: 0.001                # a new ray (a split's reflection, a ghost, a second order) must carry more than
                                  # this share of its parent's power to be traced (default 0: drop only rays of no power)
coupling:                         # optional
  model: paraxial                 # how a coupling into a single-mode fibre is computed: paraxial (default) or field
field:                            # optional scalar propagation to one port in a full trace report
  model: physical
  source: laser
  detector: camera
  solver: auto                    # auto, angular_spectrum, scaled, surface or mesh
  width_mm: 8                     # optional input or pupil width in mm
  # output_width_mm: 0.5          # detector width in mm for scaled, surface or focal mesh
  samples: 512
  padding: 2
materials: {...}                  # optional; glasses of the scene's own (see Materials)
```

Read `physical.power` for the diffracted power inside the selected detector aperture.
For a receiving fibre, read `physical.coupled_power` and `physical.coupling`.
Check [the path and grid limits](guide/diffraction.md) before using them. The
`coupling` setting above selects the optimizer objective independently.

For a convex support give `name`, world `vertices` and indexed `faces` under `obstacles`.
See [the tetrahedron example](guide/aiming.md#trace-a-convex-support-and-export-it-to-step).

Each `cages` entry names one custom fixture. List round 25.4 mm plane mirrors or lenses and inline
rectangular detectors with the same x,y and no individual `mount`. An explicit `center` allows
horizontal axes at different offsets within the plates. Lenses and sensors require a horizontal
axis. Centre the frame within 10 mm of a table hole. The nearest hole anchors a
44 × 44 × 6 mm base. Four 4 mm rods on a 36 mm square run from the base to z = 150 mm.
With a horizontal mirror normal, two 4 mm plates grip the top and bottom edges (z = 22.7–133.3 mm).
For a normal pitched ±45° in xz or yz, 8 mm tall side jaws leave the vertical beam clear
(z = 10–146 mm). Check collisions between levels and with the table. These are fixed geometric
supports, with no adjustment, compliance or catalog price. See `examples/cage_stack.yaml`.

`coupling: {model}` selects the optimizer's fibre coupling objective. The default, `paraxial`,
propagates each Gaussian beam along its chief ray and four neighbours. It computes the uncut
overlap with the fibre mode in closed form, including size, focus, offset, tilt and astigmatism.
The estimate multiplies that overlap by the share of the beam that passed the cuts and by
|<exp(i 2 pi W)>|^2 for the higher-order wavefront error W in waves. These two factors depend
on ray sampling. Increase the ray count to check convergence. Paths add without interference.

The detector's `fiber` block marks a paraxial estimate `rough` above 0.25 wave RMS of aberration.
When field coupling is available the report then shows it instead, retaining the estimate in
`paraxial_coupling`. The optimizer keeps the selected objective. Paths with fewer than eight
illuminated rays receive no aberration correction (`insufficient_fit_rays`). See `guide/report.md`.

`field` uses the traced field's overlap (`wave.coupling`). It models aberration, edge diffraction
and interfering paths with five traces per ray. Check convergence
by increasing the ray count. When `fiber.clipped_mismatch` is set, the paraxial estimate can be far off even
with no aberration. A small pinhole at a focus may pass every geometric ray while attenuating the physical
beam. For a supported path, check its transmission in `physical.path` using the
[angular spectrum calculation](guide/diffraction.md). A flat-top `diffraction` source uses field coupling.

`children: {min_power}` holds wherever the scene is traced (trace, view, the optimizer); `--min-child-power`
on `trace` (and `min_child_power` in the `trace_scene` tool) overrides it. The light a dropped child would have carried
is lost: it is in no detector's power. At the default, only children of no power at all are dropped (the reflection of
a dichroic at a wavelength it does not reflect), and every number is as if they were traced.

An obstacle is a box with `center` and full `size` in mm. Use `yaw_deg` to turn it about world z, or `axes` to
give its three right-handed orthonormal local axes as rows in world coordinates. `size` follows local x, y, z.
Rays that meet the box stop there, and every body that reaches into it is a collision. Its name must differ
from every source and element name.

## Sources

```yaml
- name: HeNe
  type: collimated                # or: point, gaussian, rays (below)
  position: [0, 0, 75]
  axis: [1, 0, 0]
  wavelength_nm: 633
  diameter: 1.5                   # collimated: beam diameter. A point source takes half_angle_deg instead
  rays: 300                       # optional, default 200
  power: 1.0                      # optional, default 1
  body: {size: [100, 40, 40]}     # optional generic laser box behind the beam exit: length, width, height
```

For several independent spectral lines on one source use `wavelength_nm: [488, 532, 640]`.
Each wavelength gets the same ray count and an equal share of the total power. For example,
300 rays at each of three wavelengths launches 900 rays. The first line keeps the source name
in reports and later lines add the wavelength in brackets, e.g. `lamp [532 nm]`. Use distinct,
positive wavelengths. The lines share one body and position.

A source is not a catalog part. Its `body` claims space for collisions but is not in the parts list. The box turns
with the source's axis (yaw and pitch), so its front face is where the rays start; its stand stays upright.

A trace whose rays would take more than about 4 GB of memory is refused, with the estimate, and nothing is traced:
about 10 kB a ray, 55 kB a ray of a source whose field is traced, over all sources after any `--rays` (some 400 000
rays, or 73 000 of a `gaussian` source), and up to twice that where the scene has more than 32 optical surfaces. To trace it anyway, pass `--allow-large` to the command (`trace`, `beam`,
`irradiance`, `diffraction`, `fiber-scan`, `optimize`, `view`) or `allow_large: true` to the tool, for that call only.

A laser or a single-mode fibre is a `gaussian` source, a TEM00 beam (M^2 = 1). The engine then traces its
field, not only its rays, so the report gives its real beam size, waist and M^2 and its coupling into a fibre:

```yaml
- name: fiber_in                  # a 780HP fibre tip
  type: gaussian
  polarization_basis: lp01        # reciprocal to the single-mode receiver
  waist_diameter: 0.005           # 1/e^2 intensity diameter at the waist; for a fibre, its mode field diameter
  waist_position: 0               # optional: where the waist is along the axis from `position` (negative: behind)
  position: [0, 0, 75]
  axis: [1, 0, 0]
  wavelength_nm: 780
  rays: 1000                      # optional, default 1000; at least 200
```

A collimated source with `diffraction: true` is a coherent flat-top beam whose field is traced too, so its focus
is an Airy pattern rather than a point.

A `point` source has no field. It spreads equal-power rays uniformly over a disk on a plane perpendicular
to the axis. For an unobstructed coaxial collection cone of half-angle α within the emission half-angle
β (`half_angle_deg`), the collected power fraction approaches `(tan(α) / tan(β))²`. At α = 30° and β = 57°
this gives 14.1%. Isotropic emission within the same cone would give 29.4%. For isotropic fluorescence
or a measured angular distribution, supply a `rays` source with the appropriate directions and weights.

A `rays` source launches exactly the rays it lists, each in the source's frame (z along its `axis`, x and y across
it as for polarization below), the first being its chief ray. It has no field and no sampling error (its rays are
the light, not a sample of it), takes no `rays` count, and `--rays` leaves it as it is:

```yaml
- name: tip
  type: rays
  position: [0, 0, 75]
  axis: [1, 0, 0]
  wavelength_nm: 780
  launch:                         # offset: mm from position (default [0, 0, 0]); power: a weight (default 1)
    - {direction: [0, 0, 1]}
    - {offset: [0.01, 0, 0], direction: [0.2, 0, 1], power: 0.5}
```

A `rays` source can aim each launch at an explicit point on a named plane. Give `aim.target`, `aim.via` in
travel order and a `target_xy` pair in the target surface's local coordinates for each launch. Omit `via` for
a direct path. The source's `offset` still uses its own frame.

```yaml
- name: object
  type: rays
  position: [0, 0, 75]
  axis: [1, 0, 0]
  wavelength_nm: 530
  aim: {target: stop_monitor, via: [fold]}
  launch:
    - {target_xy: [0, 0]}
    - {target_xy: [0.6, -0.2], offset: [0, 0.2, 0]}
```

Automatic aiming supports any number of planar mirrors. Each trace recomputes the directions from the current
source and surface poses, including optimization and tolerance trials. Fixed `direction` launches remain fixed
in their source frame. The trace still checks the actual encounters and apertures. Put a `monitor` at an explicit
entrance-pupil plane to audit an entrance pupil, or at the physical stop plane if it represents the stop itself.
For a separate finite stop surface, target that surface or put a monitor just upstream and validate both
encounters. Coincident distinct surfaces can make a monitor crossing ambiguous. See [Python aiming and frames](guide/aiming.md).

A source without a traced field may sit inside glass: `medium: N-BK7` (a material, one of the scene's own, or a
number) starts its rays with that index, so a point at a lens's apex or inside a polymer traces from there. A
medium that is not the glass around the source shows as rays met in the wrong medium at its first face.

A source whose field is traced may have a finite linewidth, its line's FWHM given once: `linewidth_mhz` (in
frequency) or `linewidth_nm` (in wavelength, dnu = c dlambda / lambda^2), at most 5% of the optical frequency, with
`line_shape: gaussian` (the default) or `lorentzian`; 0 or no key is fully coherent. Its coherence length is
L = c / dnu (lambda^2 / dlambda), given in the report's `sources` block. Two paths of the source to one detector
whose optical paths differ by D interfere times the degree of coherence |gamma| = exp(-(pi D / L)^2 / (4 ln 2))
(Gaussian) or exp(-pi D / L) (Lorentzian): a Michelson's visibility falls with twice its arm difference. Within one
path the light stays coherent. The linewidth affects `port_power`, `visibility`, a dark port's optimizer
residuals, field Stokes values and the field's `coupled_power`. Beam sizes, images and fibre `coupling`
(field or paraxial), including source weights and coupling targets, assume a coherent source.

Any source may say how it is polarized (see Polarization). Directions across the beam are the source's local x,
horizontal (in the table plane: +y for a beam along +x) and local y (up, for a level beam); angles go from x toward
y, counterclockwise as seen facing the oncoming light.

```yaml
polarization: unpolarized              # the default when the key is absent
polarization: {linear_deg: 0}          # linear, at this angle from local x (horizontal) toward local y (up)
polarization: {circular: right}        # or left; right turns clockwise as seen facing the oncoming light
polarization: {jones: ["0.6", "0.8j"]} # a Jones vector [Ex, Ey] along local x and y (complex numbers as text)
```

A Jones vector is normalized to unit length (the source's `power` is its power); its phases are for a field
exp(i (k z - omega t)), so right circular is [1, -i] / sqrt(2).

For a Gaussian source, `polarization_basis` sets how a transverse Jones vector
follows diverging rays. The default `projected_x` projects local x perpendicular
to each ray. Use `lp01` for the Gaussian approximation to a single-mode fibre.
It rotates both axes by the shortest rotation from the source axis to the ray,
the inverse of the receiver convention. The two choices coincide on axis and
can give different cross-polarized fields away from it. This is a transverse
mode convention, not a vector waveguide solution. The basis does not specify
an incident state. Set `polarization` separately.

## FC launch and reception

Use `part: SM1FC` for PC or `part: SM1FCA2` for APC on a Gaussian source or
receiver element. Give `fiber: 780HP` and `fiber_end: {fiber_index: 1.45}`
for PC or `fiber_end: {fiber_index: 1.45, angle_deg: 8, clock_deg: -90}` for
APC. The index here is illustrative. FC sources use `lp01` automatically. Omit the Gaussian waist and basis. Position the
adapter stop and point the plate axis along nominal propagation. Add
`cable: {part: P1-780A-FC-1, length_mm: 100}` for the PC plug or use P3-780A-FC-1
for APC. The jacket starts at the boot exit. A world-space `route_mm` list
can replace `length_mm`. The cable sets first contact unless overridden by
`fiber_end.tip_offset_mm` (positive outward). Source power precedes the facet.
Read receiver `wave.guided_power` for coupled power after transmission.
See [seating and routing](../../docs/reference/fiber-end.md) and the
[complete relay](../../examples/fiber_ports.yaml).

## Elements

For a mounted singlet such as `LA1074-A-ML`, place the glass vertex midpoint.
Use a horizontal axis and a matching threaded carrier. Add `cell_adapter` only
when stepping up one thread size. For example, use
`mount: {optic_mount: 13-787, cell_adapter: SM1A6FW, post: TR30/M, post_holder: PH30/M, base: BA1S/M}`.
Remove the carrier ring and leave the lens ring installed. Check `cell_fit`
under the assembly for thread engagement and seating. See the
[fit matrix and exceptions](../../docs/catalog/cell-mounts.md).

A catalog `objective` part uses an ideal thin lens at the specified position.
The axis points toward the specimen. The focus is one focal length along that
axis. The shoulder sits one parfocal length behind the focus. Read the report's
`objectives` entry for world coordinates, working distance and nose clearance.
Use `mount: {optic_mount: LMR1/M, objective_adapter: SM1A3, post: TR30/M, post_holder: PH30/M, base: BA1S/M}`
for RMS with a table. Use 19-398 for a front flange or SM1A27 for W26.
The pupil diameter is twice focal length times NA. Cover glass and aberrations
are omitted. See the [mounted example](../../examples/mounted_objective.yaml)
and [scope](../../docs/catalog/objectives.md).

Use a catalog part wherever one exists: the part supplies the optical prescription and its size.
Thorlabs and Edmund Optics records describe commercial parts. Check availability and fit before ordering. Generic parts (numbers starting with G,
such as GPX25-099 or GKM-25) are generated: they trace, mount and cost like any other, but no
one sells them, and the parts list names them under `not_orderable`. Use them for free exploration, or where the
person asks; keep generated parts out of builds. Compatible Edmund and Thorlabs parts may share a stack.

```yaml
- name: L1
  part: LA1131                    # f = 50 mm plano-convex lens
  position: [50, 0, 75]
  axis: [1, 0, 0]
  flip: true                      # lenses only
  mount: {optic_mount: LMR1/M}    # optional; needs a table
```

With `part`, only `name`, `position`, the direction, `flip` and `mount` may be given (and `type` only if it is the
part's own kind: a mirror part cannot be typed as a beamsplitter). A catalog iris (a block part with a range of
openings, such as GID25) also takes `opening` (required): the hole's diameter in mm, within the part's range. A
catalog pinhole (GPH25-050: a 50 um hole) has its hole fixed. Either passes the light through its hole and stops the
rest out to its diameter; the report gives `rays_through_opening` and `power_through_opening`. Both sit in a ring
mount of their diameter (GLM-25, GLM-12). A grating part also takes its `order`,
`groove_deg` and `second_order` (or `orders`), a polarizer part its `transmission_axis_deg` and a waveplate part its
`fast_axis_deg` (both required): the way it is turned in its (rotation) mount.

A lens surface can be aspheric: `conic1`/`conic2` (conic constant k) and `asphere1`/`asphere2` (even
coefficients `[A4, A6, ...]`) give the sag z = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + A4 r^4 + A6 r^6 + ...
for the r1 and r2 surfaces, in the lens's own direction (before any `flip`).

A curved mirror's `radius` is its vertex radius, and `conic` and `asphere` shape it the same way: `conic: -1` is a
paraboloid, which focuses light along its axis at f = radius / 2 with no spherical aberration (an on-axis parabolic
mirror; the off-axis kind, whose vertex lies off the part, is not modelled); `-1 < conic < 0` a prolate ellipsoid,
imaging one focus onto the other (vertex to focus R / (1 + e), e = sqrt(-conic)); below -1 a hyperboloid (a
Cassegrain secondary). The mirror's opening must lie within where the sag is defined, (1 + conic) c^2 r^2 < 1.

An inline plane mirror can give `footprint: [width, height]` for the full rectangular substrate, `aperture:
{rectangle: [width, height]}` for the clear area, and `thickness` for the solid backing along local −z. The
aperture defaults to the footprint. Width and height are full dimensions in local x and y. The clear area
reflects through its boundary. The remaining footprint absorbs through its outer edge. Rays beyond the
footprint pass the plane unless they meet another solid. The backing stops rays arriving through the rear or a side.

A cylindrical lens (a light sheet, a one-axis expander, anamorphic shaping) is a lens with `cylinder_deg`: each
curved face is curved along one direction only and flat along the other (the cylinder axis). `cylinder_deg` is that
curved direction, in degrees about the lens axis from the lens's horizontal (its local x, in the table plane) toward
up: 0 focuses sideways (a vertical line), 90 up and down (a horizontal line). `r1`, `r2`, `conic1`/`conic2` and
`asphere1`/`asphere2` then describe the profile along the curve (an acylinder), and a cemented cylindrical lens takes
`radii`, `thicknesses`, `materials`. A lens is round (`diameter`) or rectangular (`size: [width, height]`); a
rectangle turns with `cylinder_deg`, so its width lies along the curve. A rectangular lens stands in a clamp holder
(`optic_mount: CH1A`, or the generated GCH-25), which holds it by its top and bottom edges, level (`cylinder_deg` 0 or
90) and no taller than the holder opens; the axis height follows from the lens's height, and the post stands to the
right of the beam. Without a `mount` it stops nothing outside its glass.

A toroidal face (a lens curved differently across and along, e.g. to correct astigmatism or make two line foci) is
written `r1: [radius_x, radius_y]` (or `r2`) on a lens of one glass: `radius_x` is its radius along the lens's local x
(turned by `cylinder_deg` as above; 0 if it is left out), `radius_y` along local y, each signed as `r1` is and `.inf`
for flat. It is a true torus: the profile along x (with `conic1`/`asphere1` on it, if given) swept on a circle of
`radius_y` about an axis parallel to x, so `[R, R]` is the sphere of R and `[R, .inf]` the cylinder of R; a thin
plano-toroidal lens focuses at R / (n - 1) along each axis for that axis's radius. Beside a toroidal face a face given
as one number is a sphere, or with `cylinder_deg` a cylinder; give a sphere there as `[R, R]` when `cylinder_deg` is
set. Every face must reach the whole outline (no radius smaller than the lens there) and the glass be thicker than
zero across it. A cemented lens takes no toroidal face.

```yaml
- name: CYL
  type: lens
  r1: 25.84                 # f = 50 mm at 588 nm, N-BK7, curved side first
  r2: .inf
  thickness: 5.0
  material: N-BK7
  size: [20, 22]            # 20 mm along the curve, 22 along the cylinder axis
  cylinder_deg: 0           # curved across the table: a vertical line focus
  position: [100, 0, 75]
  axis: [1, 0, 0]
```

`examples/light_sheet.yaml` focuses a Gaussian beam to a sheet; its `wave` block gives the waist on each axis. The
beam's moments are taken along the detector's x and y: with `cylinder_deg` other than 0 or 90 (a multiple of 90
relative to the detector) the beam's own axes are turned from them, and its M^2 along x and y reads above 1.

Without a part, give a `type` and its parameters:

| type | parameters |
|---|---|
| `lens` | `r1`, `r2` (signed radii, `.inf` for flat, or the string `".inf"` in JSON; positive when the centre of curvature lies along the axis), `thickness`, `diameter` (round) or `size: [width, height]` (rectangular, see Cylindrical lenses below), `material` (a glass or crystal by name, see Materials below, or a number for a constant index), optional `clear_aperture` (light passes within it; the rim out to `diameter` is an opaque bezel that stops it), optional `ar_reflectance` (an anti-reflection coating: the power fraction each face reflects, e.g. 0.005) with optional `ar_band_nm: [min, max]` (where it holds; bare glass outside). A cemented lens (an achromatic doublet) is written instead with `radii: [r1, r2, r3]` (every face in order; the inner ones are cemented), `thicknesses: [t1, t2]` (the centre thickness of each glass) and `materials: [glass1, glass2]`: its faces are spheres or planes, a coating is on the two faces that meet air, and its `position` is the midpoint between the first and the last vertex |
| `ideal_lens` | `focal_length`, `diameter`, optional `housing_diameter` (an opaque barrel around the aperture that stops light overfilling it). A perfect thin lens for a part you do not want to model, such as an objective: parallel rays meet in its focal plane and rays from a focal point leave parallel, in either direction. Its optical path is that of a perfect lens working between its focal point and infinity, so a wavefront measured behind it is right for an objective used that way and approximate at other conjugates. It does not follow the sine condition, so its steepest ray is atan(radius / f) |
| `mirror` | `diameter` or `aperture`, optional `clear_aperture` with `diameter` (as for a lens), optional `reflectance` (default 1; a number or a spectrum, see below), optional `radius` (positive is concave seen from the side the axis points to), optional `conic` and `asphere` (the vertex `radius` made a conic, `[A4, A6, ...]`, as for a lens face: below), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts) |
| `beamsplitter` | `diameter` or `aperture`, optional `clear_aperture` with `diameter`, optional `reflectance` (default 0.5), optional `transmittance` (default 1 - reflectance, at each wavelength); each a number or a spectrum (a dichroic, see below); optional `cube_side` (a cube: its splitting plane is the diagonal); optional `phase_deg` (the phase of its reflected amplitude against its transmitted one, default 90: r = sqrt(R) e^(i phase), t = sqrt(T); see the interference paragraph under the report's `wave` block). With `polarizing: true` it is a polarizing beamsplitter: it passes p (polarized in its plane of incidence) and reflects s, losing nothing, with `extinction_ratio` Tp / Ts (default 1000) and `reflected_extinction_ratio` Rs / Rp (default `.inf`) in place of `reflectance` and `transmittance` (see Polarization). A plate (not a cube) takes optional `thickness` (mm: its substrate behind the coated face, for mounts and collisions; a cube is its `cube_side`) |
| `filter` | `diameter` or `aperture`, optional `clear_aperture` with `diameter`, `transmittance` (a number, e.g. 0.01 for an ND 2 filter, or a spectrum: long-pass, short-pass, band-pass, notch), optional `reflects: true` (it reflects what it does not pass, as a beamsplitter of reflectance 1 - transmittance; default: absorbs it), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts), optional `transmission_profile` (a graded filter, a soft aperture: see below). Its axis is the way the light passes; an ideal plane by default, see below |
| `grating` | `diameter`, `size` or `aperture` (optional `clear_aperture` with `diameter`), `lines_per_mm` or `period_um`, `order` (a whole number: the order the light goes on in, see Gratings and phase plates below), `reflects` (true: a reflection grating, its axis the normal out of the ruled face; false: a transmission grating, its axis the way the light passes), optional `efficiency` (the power fraction into that order, a number or a spectrum; default 1), optional `second_order: {order: 0, efficiency: 0.2}` (a second order traced as a ray of its own), or `orders` in place of these three (up to 8 orders, each a ray of its own), optional `blaze` (efficiencies from the facet, by angle, wavelength and polarization, in place of `efficiency`), optional `groove_deg` (the grooves turned about the axis from local y: 0 disperses in the table plane, 90 up and down), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts) |
| `phase_plate` | `diameter`, `size` or `aperture`, `phase` (the phase it adds across the beam, see below), `reflects` (true: an SLM or a deformable mirror; false: a transmissive phase plate or diffractive optic), optional `dispersion` (`diffractive`, the default, or `refractive`), `design_wavelength_nm` (needed by a `lens` or `zernike` term and by `refractive`), optional `order` (default 1), `efficiency`, `second_order` or `orders` as for a grating, optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts) |
| `detector` | `diameter` for a round one, `size: [width, height]` for a rectangular sensor, or `aperture`; optional `pixel_um`; optional `clear_aperture` with `diameter` (a housed sensor, such as a photodiode part: it counts only what lands within the clear aperture, its sensitive area, and the housing's face out to `diameter` stops the rest). Absorbs what it measures. With `fiber: PART` (a catalog fibre: `list_parts` kind `fiber`) it is the face of that single-mode fibre: its mode field diameter follows each source's wavelength (a step-index model fitted to the vendor's MFD), and a source outside the fibre's single-mode band is refused. Or `mode_field_diameter`: a number (mm, the same at every wavelength) or a table `{wavelengths_nm: [...], values: [...]}` (mm, linear between its points, never extrapolated: a source outside it is refused). The report gives the coupling into the mode, and `diameter` is the ferrule that catches the rays (2.5) |
| `monitor` | `diameter`, `size` or `aperture`. A plane that measures the beam and lets it pass, reported like a detector. It has no body, part or mount: use it to look at a beam on its way |
| `block` | `diameter` or `aperture`, optional `clear_aperture` with `diameter` (a beam dump's opening; its housing's face out to `diameter` stops light too); absorbs what hits it. A hole that passes light is `aperture: {annulus: [hole_diameter, outer_diameter]}`; a catalog pinhole gives its hole, and a catalog iris takes `opening` (below) |
| `polarizer` | `diameter`, `size` or `aperture` (optional `clear_aperture` with `diameter`), `transmission_axis_deg` (required; 0 is horizontal; in its local x, y as for a source), optional `extinction_ratio` (Tmax / Tmin, default `.inf`: ideal), optional `transmittance` (Tmax, the share of light polarized along the axis that passes; default 1; a number or a spectrum), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts). A linear polarizer: what it does not pass is absorbed. Its axis is the way the light passes; an ideal plane |
| `waveplate` | `diameter`, `size` or `aperture` (optional `clear_aperture` with `diameter`), `retardance` (`quarter`, `half`, or the slow axis's delay in waves), `fast_axis_deg` (required; 0 is horizontal), optional `design_wavelength_nm` (where the retardance holds; default the scene's wavelength, required where the sources have more than one; a part's record gives it), optional `order` (whole waves beyond `retardance`: 0, the default, for a zero-order plate), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts). Loses no light; an ideal plane |
| `prism` | `profile` (its outline, a convex polygon of corners `[a, b]` in mm: a along the axis, b along local x), `height` (the outline drawn up local y that far, centred on the position), `material`, optional `ground_faces` (the sides that are ground, by number: side k runs from corner k to corner k + 1, the last from the last corner to the first), optional `roll_deg` (the prism turned about its axis from local x toward local y; a catalog prism takes it too), optional `ar_reflectance` with optional `ar_band_nm` (its polished faces' coating, as a lens's). One piece of glass closed on every side: see Prisms below |
| `faraday_rotator` | `diameter` (its housing), optional `clear_aperture`, `rotation_deg` (the turn of the polarization from local x toward local y for light travelling along the axis; light going back is turned the same way in the lab, so a double pass turns it twice), optional `transmittance` (default 1; a number or a spectrum), optional `thickness` (mm: its body along the axis, for mounts and collisions; see Mounts). An ideal plane; its body is its housing, centred on its position |
| `aom` | An acousto-optic modulator or deflector. `diameter` (its housing), `size` or `aperture`, optional `clear_aperture`, `rf_mhz` (the drive frequency), `acoustic_velocity_m_s` (the sound in the crystal: TeO2 4200 longitudinal, 650 slow shear; fused silica 5960), `interaction_length` (mm of sound the light crosses), `crystal_index`, optional `efficiency` (the diffracted share at the Bragg angle, default 1), optional `order` (1, the default, or -1), optional `rf_band_mhz: [low, high]` (refuses an `rf_mhz` outside it), optional `sound_deg` (the sound's direction turned about the axis from local x: 0 deflects in the table plane, 90 up). Its axis is the way the light passes; see Acousto-optic cells below |

For a detector with `pixel_um`, run `optomech trace scene.yaml --irradiance cam cam.png` with the detector's
name in place of `cam`. The PNG has one square per pixel, local x right and y up, black at zero and white at the
peak. The detector's `irradiance` block gives that peak in source power units per mm², total power and pixel count
as [width, height]. The centred grid rounds up to cover the sensitive aperture (at most 16,777,216 pixels).
Each pixel sums the incoming ray powers divided by its full area, even at the rim. Increase `--rays` if sparse.
This geometric image omits ghosts, diffraction and interference. In Python,
`optomech.analysis.irradiance.sensor_irradiance(scene, result, "cam", source=None).values` gives the float64 array
indexed [row, column] from bottom left. Name a source to isolate it.

An opening that is not round is given as `aperture`, in mm, in the element's local x (in the table plane) and
y (up, for a level axis):

```yaml
aperture: {rectangle: [12, 8]}           # width, height
aperture: {ellipse: [12, 8]}
aperture: {annulus: [4, 25]}             # hole diameter, outer diameter: light passes through the hole
aperture: {polygon: [[0, -12.7], [12.7, -12.7], [12.7, 12.7], [0, 12.7]]}   # corners in order, here a D-shaped pickoff
```

A `reflectance` or `transmittance` (of a mirror, beamsplitter or filter) is a number, the same at every
wavelength, or a spectrum, a power fraction that changes with the wavelength:

```yaml
reflectance: {edge_nm: 567, below: 0.95, above: 0.03, width_nm: 10}    # an edge: a long-pass dichroic reflects below it
transmittance: {edge_nm: 567, below: 0.04, above: 0.95, width_nm: 10}  # (short-pass: below the larger of the two)
transmittance: {band_nm: [510, 550], inside: 0.9, outside: 1.0e-6, width_nm: 4}   # a band-pass filter
transmittance: {band_nm: [522, 542], inside: 1.0e-6, outside: 0.95}               # a notch
reflectance: {wavelengths_nm: [450, 500, 550, 600], values: [0.98, 0.97, 0.6, 0.04]}  # a table, from a vendor curve
transmittance: {edge_nm: 600, below: 1.0e-6, above: 0.93, n_eff: 1.8, aoi_deg: 0}    # its coating's angle (below)
```

An edge is the 50% point between its two plateaus (`below` and `above` it), with a straight ramp over `width_nm`
centred on it (no `width_nm`: a step, the mean of the two at the edge); a band has its edges at `band_nm` and is
`inside` between them, `outside` beyond. Edges and bands hold at every wavelength. A table is interpolated linearly
between its wavelengths and is never extrapolated: a scene with a source outside a table is refused, as for a
glass outside its data. Reflectance plus transmittance must be at most 1 at every wavelength (the rest is lost in
the coating).

A spectrum of a mirror, beamsplitter or filter is an interference coating's curve: it is given at its design angle of
incidence `aoi_deg` (default 0 for a filter, 45 for a beamsplitter or mirror) and moves with the angle each ray meets
it at, theta: the ray sees the curve at lambda / s(theta), with
s(theta) = sqrt(1 - sin^2(theta) / n_eff^2) / sqrt(1 - sin^2(aoi_deg) / n_eff^2), so its edges move to shorter
wavelengths as the light meets it more steeply. `n_eff` is the coating's effective index (default 2.0, a hard oxide
coating; a vendor quotes it per filter, often 1.6 to 2.1); `n_eff: null` keeps the curve the same at every angle (a
metal coating, or a curve measured at the angle it is used at). A long-pass edge at 600 nm with n_eff 2 lies at
591.2 nm at 20 deg. Give a beamsplitter's reflectance and transmittance the same `n_eff` and `aoi_deg` (one
coating). Only the source's own wavelength must lie inside a table; a ray whose shifted wavelength falls beyond it
takes the table's end value. Such a coating's reflectance plus transmittance must therefore be at most 1 on both
curves held at their end values, at every wavelength of either (give both tables the same ends, or end values that
sum to at most 1): the error names the wavelength and the sum. A curve is the same for both polarizations unless
it is given for each (s and p edges split at large angles in a real coating: `{s: ..., p: ...}`, Coatings for s
and p light under Polarization), and a grating's `efficiency` does not move with the angle (a `blaze`d grating's does:
Gratings and phase plates below). By default a `filter` is an ideal plane like a beamsplitter cube's splitting plane: its glass has no thickness,
index or Fresnel reflection in the trace (its body, for mounts and collisions, is its `thickness`, its record's, or 2 mm).
The excitation that leaks through a dichroic and a filter is in the report as the detector's `power` per source
(`by_source`), see `examples/dichroic_confocal.yaml`.

For an inline round `filter` or `beamsplitter`, add `substrate` (a glass name or constant index)
and `thickness` in mm to trace a plane-parallel plate. Thickness alone keeps the ideal plane.
The coated face stays at `position`. Glass extends along the axis for a filter and against the
axis for a splitter. Reverse incidence meets the rear face first. Both faces refract the beam
and the cylinder rim stops it. The given reflection and transmission fractions apply once at
the coated face, including any loss there. The rear face has a perfect AR coating by default.
Give `rear_ar_reflectance` from 0 up to but excluding 1 for a nonzero residual. Reflections
from that face count as ghosts. Total internal reflection takes precedence over a specified
front power split. Polarizing plates and graded filters are outside this plate model.
See `examples/plates/splitter.yaml` for dispersion and lateral displacement at 45 degrees.

A round plate with `substrate` and `thickness` can add a signed `wedge_deg` and optional
`wedge_azimuth_deg` (default 0). The front stays fixed. Thickness is measured at the centre.
For a positive wedge the thick edge points toward local x, turned by the azimuth from local x
toward local y. A negative wedge reverses the thick edge. At distance u along this direction
the local thickness is `thickness + u * tan(wedge_deg)` with the tangent taken in degrees.
Keep the thinnest rim positive. The aperture and bezel are measured across the round barrel.
The STEP solid and 3D mesh follow the rear plane. Mount fit and primitive collision checks use
the thickest point. See `examples/plates/wedge.yaml`.

For an inline beamsplitter cube, give `cube_side` in mm, `diameter` for the mount and
`substrate` for both halves. The diagonal still passes through `position` with its normal along
the given axis. Light meets four square refracting port faces, turned 45 degrees from the
diagonal. The two ground ends absorb light. The port faces are perfectly AR coated unless
`face_ar_reflectance` specifies a residual power fraction from 0 up to but excluding 1 per
face. Reflections there count as ghosts. The diagonal can be polarizing or use the usual
splitter fractions and phase. No cement layer or extra index jump is added at the split.
For normal entry each central arm accumulates an extra `(n - 1) * cube_side` mm compared with
air. See `examples/plates/cube.yaml`. Without `substrate` the cube keeps its ideal diagonal.

On a catalog beamsplitter with a recorded nominal substrate use `trace_substrate: true`.
BS013 and BS014 use N-BK7 cubes. DMLP505, DMLP567, DMLP650, DMLP805 and DMLP900 use
parallel fused silica plates. BSN11 uses fused silica with a 30 arcmin wedge. Give
`wedge_azimuth_deg` on BSN11 to specify the thick edge in the mounted orientation.
The model uses the catalog thickness as the centre thickness. Recorded R and T already
describe the whole part, so the added port or rear faces have no extra loss. These are
nominal models and do not add a measured coating phase or rear-face ghost. The default
remains an ideal splitting plane. See `examples/plates/catalog.yaml`.

An inline round beamsplitter plate can take `tmm`, a coating table computed by a thin-film solver,
instead of front power and phase settings. This two-sided coherent table needs incident air,
a matching lossless substrate with index above one, and samples at every source wavelength.
The tracer uses the local angle on each side and complex s and p coefficients.

A graded filter (an apodizer, a soft aperture) has a `transmission_profile`, a power transmission T(r) at r from its
axis in its own plane that multiplies its `transmittance` (a number or a spectrum) ray by ray; one form of
`{gaussian: {radius}}` (T = exp(-2 r^2 / radius^2): `radius` is T's 1/e^2 radius; a Gaussian beam of radius w passes
radius^2 / (w^2 + radius^2) and leaves Gaussian, 1 / w'^2 = 1 / w^2 + 1 / radius^2),
`{super_gaussian: {radius, order}}` (T = exp(-2 (r / radius)^order), order 2 is the gaussian),
`{inverse_gaussian: {radius, floor}}` (T = min(1, floor exp(2 r^2 / radius^2)): a Gaussian beam of 1/e^2 radius
`radius` leaves flat at `floor` of its peak out to radius sqrt(ln(1 / floor) / 2), Gaussian beyond) or
`{table: {r_mm: [...], t: [...]}}` (2 to 64 samples, r from 0 or more and rising, linear between them, the end values
beyond them). Not with `reflects: true`. The power is exact per ray; a traced field takes each ray's transmission on
its whole beamlet, so a profile that changes across a beamlet blurs the field after it (the report says so and how
many rays resolve it), and the default paraxial fibre coupling sees only the power it passes, not the narrower beam
(`coupling: {model: field}` does). See `examples/soft_aperture.yaml`.

A lens has a ground edge between its two faces: a ray that reaches it, from outside or from inside the glass,
is stopped there and the report says how many. A ray that misses the glass entirely still passes by.

Each lens face reflects part of the light (Fresnel reflection), and the light that goes on loses that part: bare
glass reflects as the Fresnel equations give for unpolarized light at the ray's angle (4% per face for an index of
1.5 at normal incidence, so a bare singlet passes about 92%); a coated face (`ar_reflectance`, set by a catalog
part's coating) reflects its residual at any angle, inside its band. The default trace accounts for that loss
and stops following the reflected light. To see where the first forward ghosts land after two reflections,
set `fresnel: {ghost_order: 2}` in the scene, pass `--ghosts 2` to `trace` or set `ghosts=2` in `trace_scene`.
Each detector reports ghosts separately. They do not contribute to signal power, spot size or optimizer targets.

## Materials

A lens `material` is a name from the engine's glass data, or a number for a constant index. Names match without
case, spaces, hyphens or underscores (`N-BK7`, `nbk7`, `n_bk7`), and common names work: `BK7` is N-BK7,
`UVFS`, `fused quartz`, `HPFS` and `Suprasil` are `fused silica`, `K9` is H-K9L, `silicon` is Si.

See the [complete materials index](guide/materials.md) for all names and valid wavelength ranges.
Common choices include the following.

- SCHOTT: N-BK7, N-BK7HT, N-BK10, N-K5, N-ZK7, N-FK5, N-FK51A, N-PK51, N-PSK53A, N-BAK1, N-BAK2, N-BAK4, N-BALF4,
  N-BAF4, N-BAF10, N-BAF52, N-BASF64, N-SK2, N-SK11, N-SK14, N-SK16, N-SSK2, N-SSK5, N-SSK8, N-KF9, N-F2, N-KZFS4, N-KZFS8,
  N-LAK8, N-LAK9, N-LAK10, N-LAK12, N-LAK14, N-LAK21, N-LAK22, N-LAK34, N-LAF2, N-LAF34, LAFN7, N-LASF9, N-LASF40, N-LASF41,
  N-LASF44, N-LASF45, N-SF1, N-SF2, N-SF4, N-SF5, N-SF6, N-SF6HT, N-SF8, N-SF10, N-SF11, N-SF14, N-SF15, N-SF57,
  N-SF57HT, N-SF66; the lead glasses F2, SF2, SF5, SF6, SF10, SF11, SF57; moulding glasses P-BK7, P-SK57, P-LASF47
- OHARA: S-BSL7, S-FPL51, S-FPL53, S-BAH11, S-LAL8, S-LAH64, S-NPH1, S-NPH2, S-TIH6, S-TIH11, S-TIH53, L-BAL35
- CDGM: H-K9L, H-K9LGT, H-QK3L, H-ZK3, H-BAK7, H-ZF7LA, H-ZF52, H-ZF62, H-ZLAF52A, H-LAK51A, D-ZK3, D-ZLAF52LA;
  HIKARI E-BAF11; SUMITA K-VC89
- Other glasses: `fused silica`, BGG
- Crystals: CaF2, BaF2, MgF2, sapphire, crystal quartz, calcite, YVO4, LiNbO3 (the ordinary index; add `-e`, as in
  `sapphire-e`, for the extraordinary one), YAG, LiF, NaCl, KBr, ZnSe, ZnS, Si, Ge, GaAs
- Plastics: PMMA, polycarbonate

Each material has dispersion data over a band (N-BK7 300-2500 nm, CaF2 230-9700 nm, ZnSe 540-18200 nm, Si
1357-11040 nm, Ge 2000-14000 nm); a scene whose sources lie outside the band of a lens's material is refused,
naming the band. The data are taken as published: catalogue glasses are relative to air, crystal data mostly
absolute (about 3e-4 higher). A uniaxial crystal is one isotropic index (no birefringence), so pick the ray
you want. An unknown name is refused with the closest known names.

A material absent from the index (a photoresist, a polymer) is given in the scene's own `materials` block, by one of
refractiveindex.info's dispersion formulas 1 to 9 (1 and 2 Sellmeier, 3 polynomial, 5 Cauchy n = c0 + c1 w^c2 + ...)
with its coefficients for wavelengths w in um, as the database gives them, and the band its data hold for. Its index
must be finite and at least 1 at every wavelength of `range_nm`, both ends included (it is sampled at 2001
wavelengths across it), and at every source wavelength (a pole of its formula between the samples is refused where
a source sits on it): the tracer takes every medium for a transparent one. Every other index, a catalog material or a
constant index of a lens, substrate or source `medium`, must also be at least 1 at every source wavelength. Elements and source media then name it
like any other material; it may not reuse a known material's name.

```yaml
materials:
  IP-Dip:
    formula: 5                     # Cauchy: n = 1.52 + 0.006 / w^2
    coefficients: [1.52, 0.006, -2]
    range_nm: [400, 1000]
    n_is_absolute: false           # optional
```

## Mounts

A mounted element stands on the table as a stack: base, post holder, post, optic mount.
The post slides in its holder to reach the beam height; the report says whether it can.

```yaml
mount:
  optic_mount: KM100              # must hold this optic's diameter
  post: TR30/M
  post_holder: PH30/M
  base: BA1S/M                    # optional; without it the post holder must sit on a table hole
  adapter: AE4M6M                 # optional thread adapter
```

The workbench writes the resolved hardware under `mount` when applying a suggested
stack. A sibling `mount_locks: []` allows the workbench to reconsider any of its
parts when the optic moves. List a role such as `optic_mount` to keep that part fixed.
Locking an omitted optional role such as `base` keeps it omitted. Stacks with
`mount_locks` are complete and bypass `mount_defaults`. Omit `mount_locks` for a
manual stack that keeps its hardware when moved.

- Use `optomech mounts` to compare commercial hardware across vendors. Check the thread at each joint.
  For example, Edmund 13-787 supports 25.0 through 25.4 mm optics and accepts a Thorlabs TR30/M post.
  The M4 top stud is independent of the holder attachment. Pair an M6 holder with an M6 board or base.
  A range endpoint or nominal post size may differ by 0.001 mm due to rounding. Verify near-limit fits.
- A mirror in a kinematic mount may be pitched up to the mount's adjustment range. Other mounts are fixed. The
  front plate of a KM100 turns with the optic and its back plate stays upright, so a tilted bore clips the beam where
  its tilted edge is; the report names the plate (`blocked[].piece`).
- A beamsplitter cube sits on a platform mount (`BSH1/M`), and a platform mount carries only a cube or a prism (a
  prism table, `GPT-25`); a prism stands on nothing else.
- A retaining-ring or kinematic mount takes optics up to its `max_optic_thickness` (LMR1/M 7.1 mm, LMR05/M 5 mm,
  KM100 7 mm) in its bore: for a lens, the glass outside the mount's opening (near its edge), for a flat optic
  (mirror, plate beamsplitter, filter, grating, phase plate, polarization part) its whole thickness: a catalog
  part's, or the `thickness` given on an element written out in the scene. Without one the fit is not checked and
  a diagnostic says so; the body is then taken as 6 mm for a mirror and a grating, 3 mm for a phase plate, 2 mm for
  a filter or polarization part, 1 mm for a plate beamsplitter. A front-loaded mount (KM100) seats a 6 mm optic 1 mm
  behind its face.
- A stack whose post and holder cannot reach the beam height is reported with the pairs that do; until it reaches,
  its own collisions (post into base and breadboard, holder into mount and optic) follow from that one cause and are
  left out of `diagnostics` (they stay in `collisions`). Where a post holder, post or base stops rays, the line says
  how high its top is against the beam and what to change.
- With a base the post holder stands on one end of it, and the base turns to a table hole its slot reaches. The engine
  picks a hole that keeps the base on the table and out of keep-outs, laser boxes and other post holders, then one
  clear of other bases (placed in order of element name), then one to the side of the beam. `base_deg: 90` on the
  element (next to `mount`) asks for the reachable hole nearest that direction from the post (degrees from +x about
  z) instead; the report's mount stack gives the direction taken (`base_deg`) and the hole (`bolt_hole_mm`), and a
  diagnostic names what a base hits and by how much.
- A camera (`CS165MU/M`) has its own tap: leave out `optic_mount` and give `adapter: AE4M6M`.
- A catalog part that no compatible mount holds (an iris such as ID25/M, a Faraday rotator, a square grating,
  a 12.7 mm cube) stands on a placeholder holder when its `mount` has no `optic_mount`: a 10 mm block under its body,
  on the post, holder and base given. It is not a part: `diagnostics` names the element and its body's size, the
  report's mount stack gives `placeholder_holder` (block and body in mm), the parts list names it under
  `not_in_catalog` with no part number or price, and the viewer and the STEP export draw it as a plain block. Choose
  a holder for it before building. A part a compatible mount holds still needs that `optic_mount`.

## The rest of the guide

`scene_guide()` returns this core file. Request a topic by its filename without the extension, for example
`scene_guide(topic="design")`. Use `topic="all"` for the core followed by these topics in order.

- `guide/prisms.md`: Prisms
- `guide/gratings.md`: Gratings and phase plates
- `guide/acousto_optics.md`: Acousto-optic cells
- `guide/polarization.md`: Polarization
- `guide/report.md`: What comes back
- `guide/sequential.md`: Sequential prescriptions
- `guide/diffraction.md`: Pupil diffraction
- `guide/imaging.md`: Detector imaging
- `guide/optimize.md`: Optimize
- `guide/aiming.md`: Pupil aiming and rigid frames
- `guide/materials.md` lists the glass and crystal names and wavelength limits.
- `guide/design.md`: Native and custom optimization, ray bundles, ordered paths and repeated evaluations
- `guide/folded.md`: Shared placements, flex cases, pupil grids and physical sensor verification
- `guide/notes.md`: Notes

