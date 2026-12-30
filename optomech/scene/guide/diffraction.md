## Pupil diffraction

### Through the optics in a scene

At a geometric focus every ray can pass through a pinhole while a sizeable fraction
of the optical power misses it. Use `optomech physical` to follow a scalar field
through the actual stop and on to a detector or forward monitor.

```bash
uv run optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8
```

The MCP tool is `physical_optics`. To include the same measurement in a full
`trace` report, add this top-level entry to `examples/soft_aperture.yaml`.

```yaml
field:
  model: physical
  solver: angular_spectrum
  source: laser
  detector: camera
  width_mm: 8
  samples: 512
  padding: 2
```

Read `physical` in the full report. In the viewer choose **Physical optics**
and select the source. Progressive shows a provisional image before the full
calculation. The `wave` block and optimizer use their own models.

The trace must find an illuminated ray on each route to the selected port.
A surviving off-axis ray can establish a route when a stop blocks the chief.
Use one monochromatic Gaussian source or a collimated disc. The disc launches
a coherent uniform field.

### Choosing the propagation method

Leave both widths out for automatic selection. Check `solver` in the report.

- `angular_spectrum` propagates each spatial frequency with the scalar Helmholtz
  phase on a common grid. For axial paths, giving only `width_mm` selects this method in auto.
- `scaled` uses a Fresnel integral for the last span. Set `output_width_mm` to
  sample a small focus or a wide beam. For a Gaussian and ideal lenses the
  solver can estimate both windows from the Gaussian beam parameter. Auto
  can select this method when the predicted widths differ by more than a
  factor of four. Check the phase warning at high angles.
  Use `plane_widths_mm` to change the window at intermediate optics.
- `surface` traces a meridian through the actual sag, uses local incidence
  angles for refraction and maps power between annuli. It supports one centred
  rotationally symmetric objective or axial focusing mirror, or two transmitting
  lenses with a Gaussian waist at launch. For the pair, the first face must be
  at least ten Rayleigh ranges from the waist. The pupil map must be single-valued.
  The receiver must be near focus. A small lateral offset of the receiver is supported.

For a narrow fibre mode and centred lenses, auto can select `surface`.
To set both windows explicitly, run

```bash
uv run optomech physical examples/fiber_to_fiber.yaml fiber_out --source fiber_in --solver surface --width-mm 13.75 --output-width-mm 0.055
```

Here `pupil_width_mm` spans the lenses. The returned `width_mm` spans the focus.
Each `surface_group` gives the power through one objective. A coaxial mount bore
acts as a circular pupil stop. Check `mount_bore_radius_mm` and `focus_power_error`,
the fractional power difference between the pupil and focal grids before the detector.
For an unclipped Gaussian mode, `reciprocal_power` checks the guided power by
projecting the receiving mode back into the pupil. `overlap_disagreement` gives
the absolute difference in power. A failed sampling or overlap check can withhold coupling.

### Tilted and displaced optics

Use `mesh` to check alignment on a single route through lenses and mirrors.
The ray tracer finds the illuminated faces. A two-dimensional mesh follows
their actual shapes and clear apertures. Each cell carries an optical path
and a power transmission. Changes in cell area set the amplitude.

For example, in a copy of `examples/fiber_to_fiber.yaml`, move the first
lens `C_in` by 1 µm in y. Its position becomes `[24.354, 0.001, 75]`.
Keep the receiver at the position in the example. Add this top-level block
and run a full trace.

```yaml
field:
  model: physical
  solver: auto
  source: fiber_in
  detector: fiber_out
  samples: 512
```

Read `physical.solver`. Both `auto` and `surface` select `mesh` for this
displacement. Expect about 45.95% of the detector power in the fibre mode.
The detector origin is the centre of the image. Read `x_axis_world` and
`y_axis_world` for its axes. The mesh has two propagation methods.

- `mesh_method: focal` traces directions from the receiver back through the
  objective. A Fourier integral gives the complex field near focus. A small
  Gaussian waist can illuminate the first lens through its angular spectrum
  when the lens is at least ten Rayleigh ranges away. A receiving mode or
  an explicit `output_width_mm` requests the focal calculation.
- `mesh_method: forward` maps a broad, nearly collimated beam to an exit
  plane and propagates it to the detector by angular spectrum. Leave
  `output_width_mm` out for a plate or a detector away from focus.

For a real intermediate focus between two refracting elements, the focal
mesh solver probes the local ray Jacobian in the clear air gap. A focus
can reverse both transverse axes together. The solver checks the interior
extremum of the determinant as well as its endpoints. For a detected focus
it transports the launch to the first exit pupil and diffracts to the second
entrance pupil. This preserves the phase through focus. Check for two
`mesh_group` entries and `propagation: angular_spectrum` on the first group.
The probe follows a narrow pencil. It cannot exclude every peripheral fold.

Repeat with more samples. Check the power in each `mesh_group` and the final
spot and coupling. Hard edges can converge slowly. A folded or singular pupil
cannot be represented by a single sheet. Avoid paths that cross an internal
focus within a group. Split routes, separate stops and arbitrary hardware
shadows are outside the mesh calculation.

### Sampling an internal focus

Consider a 4f relay with 100 mm lenses, a 633 nm Gaussian waist of radius
0.4 mm at the input and a filter called `mid` at the common focus. The waist
there has radius λf/(πw), about 0.050 mm. Use a narrow window at the filter,
then widen it again at the second lens `B`. In the `field` block, set

```yaml
solver: scaled
width_mm: 3.2
plane_widths_mm: {mid: 0.42, B: 3.2}
output_width_mm: 3.2
samples: 256
```

With `solver: auto` or `scaled`, omit all widths to let the solver size
grids for a single centred Gaussian path through ideal optics. It estimates
the beam radius at each element and changes grids at well separated waists
when the aperture, Fresnel phase and sampling checks allow it. For other
paths or to control the windows directly, supply the widths above.

The same map works in Python and MCP. On the CLI, repeat
`--plane-width-mm mid=0.42 --plane-width-mm B=3.2`. Specify the detector
window separately. A named width applies on arrival, on every visit.
When the window changes the solver evaluates the complex Fresnel integral
on the new grid. Other intermediate spans use angular spectrum propagation.
Check `width_mm`, `propagation` and power at each step. With a clear relay,
expect the original waist size at the image and a phase shift of π relative
to the carrier. Curved faces use vertex phase screens in this calculation.

For overlapping coherent branches with known phase, Python also accepts
`PupilSheet` objects in `optomech.wave.mesh.propagate_sheets(sheets, grid, distance_mm)`.
Register each branch in the same transverse frame on an air plane before
the caustic. Give the mapped coordinates, validity mask, real amplitude
before area correction, unwrapped optical path including relative phase
offsets and original pitch in mm. When disconnected patches overlap, the
solver separates them along invalid cells in the input mesh. It adds their
complex amplitudes before diffracting through focus. Use an `AngularGrid`
and optionally a second grid as `output` for scaled propagation.

For a connected mesh that folds during free flight in air, give each sheet
`directions` of shape `(rows, columns, 3)` in the common frame. Set
`clear_air_mm` to the axial distance back to a plane before the first fold.
The solver traces each forward unit vector back to that plane, subtracts
its geometric flight from the optical path, then diffracts across the
whole interval. For example, to measure the field on the supplied folded
plane with 20 mm of clear air back to the pupil, use
`propagate_sheets([sheet], grid, 0., clear_air_mm=20.)`.
The input grid must cover the earlier pupil. Include only geometric flight
phase for that interval. Diffraction supplies the focus phase. Check both
grids' diagnostics. A fold before the earlier plane, an intervening optic
or unknown relative phases invalidate this construction.

### Reading the optical path

For one route, read `path`. For several routes, each entry in `paths` lists
the surfaces on one route, including any shared sections. Each step gives
`incident_power` and outgoing `power` for that route in isolation.

For angular spectrum and scaled propagation, the following rules apply.

- Centred lenses transmit through each face in traversal order. Read
  `index_in` and `index_out` for the indices at the source wavelength.
  The solver uses the glass thickness between vertices and the surface sag
  as a phase screen at each vertex. It applies the specified AR reflectance
  in band and the normal-incidence Fresnel loss elsewhere. Ghosts are excluded.
- A mirror adds π and reflects the transverse axes. Curved mirrors require
  normal incidence on axis and apply twice the sag to the path. With large
  deflections the phase screen can be inaccurate even on a fine grid.
- Flat mirrors and thin splitters can be oblique. Their footprints are
  projected onto the transverse grid. A splitter applies the specified
  reflection phase and the power fractions at the axis angle. Follow
  `branch` to distinguish reflection and transmission at each encounter.
- Ideal thin lenses, filters including graded profiles, single-order transmitting
  phase plates, stops and detector planes must be perpendicular to the axis.
  Stops and receivers may be displaced across the beam. Passive monitors
  leave propagation unchanged.

### Interference and fibre coupling

The solver combines up to 32 routes from one source. Set `children.min_power`
to zero to retain weak reflections. The output grids must share a centre and
align up to flips and quarter turns. Read `x_axis_world` and `y_axis_world`
for the final frame. For mixed orientations, `field_components` counts the
independent contributions to the unpolarized intensity. Explicit polarization,
finite linewidth, custom obstacles and hardware clipping beyond the modelled bores are unsupported.
The trace can miss hardware that intercepts only the diffracted tails.

At a port with several routes, `incoherent_power` sums their individual powers.
Add `interference_power` to get the final `power`. The latter includes the
detector aperture. The solver projects the combined field onto the Gaussian
mode centred on the receiving fibre, using its mode field diameter at the source
wavelength. `coupled_power` is the guided power. Its fraction of the port power
is `coupling`. A dark port makes that ratio unreliable. Check `coupling_error`
for cancellation, a truncated mode, fewer than four samples across its diameter
or an unresolved field. When the receiver is offset, `detector_center_mm` gives
its centre in the transported frame.

### Checking the grid

A power drop between elements can mean light left the numerical window.
No power is restored.
The final `centroid_mm` and `d4sigma_mm` describe the light inside the selected
aperture and window. Hard edges can make second moments especially sensitive
to window size.

1. Choose `width_mm` to contain the beam throughout the path. The source grid
   must reproduce the launched power to within 1%.
2. Increase `samples` at fixed width to resolve narrow stops, spots and phase
   gradients. Then increase width and samples together to check the window.
3. Increase `padding` to check for FFT wraparound. Padding extends each angular spectrum step
   with zeros and the result is cropped back to the same width at every step.
   Defaults are 512 samples per side and padding 2. Use at least 8 samples and
   keep `samples × padding` at or below 2048. Check convergence even when
   `diagnostics` is empty.

### From a sampled pupil to a virtual plane

A ray spot has no diffraction in it. The `wave` block of a traced field gives second-moment sizes, M^2 and coupling,
not a profile, and it blurs a hard cut on the bench over a beamlet's width (`edge_power_share`). Neither shows what a
sharp stop does to a beam: the side lobes of a slit, the rings of an iris that cuts it, the energy within a small
radius at a focus. `optomech diffraction SCENE PLANE` (MCP `pupil_diffraction`) does: it samples the traced field of
one source on a plane of the bench, cuts it with a stop you give, and propagates it as a scalar field to a virtual
observation plane, either the focal plane of an ideal lens (`--focal-length-mm`, Fraunhofer) or a plane a distance
of air beyond (`--distance-mm`, Fresnel). The stop, the lens and the observation plane are virtual: nothing
downstream of the sampled plane on the bench enters, and the scene is not changed. It needs the `wave` extra (HCIPy);
without it the command stops with an error that says how to install it.

What the sampled plane needs, or the command refuses it with a message naming the plane:

- a `monitor` (or detector) the beam crosses forward, wide enough to hold the whole beam, placed before the stop it
  stands for: the grid (a square `--width-mm` wide, `--samples` per side) must capture the beam's power within 1%;
- light from one source that has a traced field: a `gaussian` source or a `collimated` one with `diffraction: true`;
- one intact path: nothing upstream has cut the beam, and no second path (a split, a return) reaches the plane;
- a scalar scene: no polarization anywhere and no `linewidth_mhz` on the source;
- a beam the grid resolves: less than pi of phase per sample where the beam is bright (more `--samples`, or less
  width), and a field the beamlets describe well (move the plane to where the beam diverges less, or add rays).

`pupil` in the result records how the field was sampled (pitch, captured fraction, phase step per sample, the plane's
frame). `input_power` is the beam on the grid, `transmitted_power` what the stop passes, `focal_power` (Fraunhofer)
or `window_power` and `outside_window_power` (Fresnel) what lands in the observation window. `peak_power_per_mm2`
and `peak_mm` locate the brightest sample; `horizontal_per_mm2` and `vertical_per_mm2` are cuts through the axis on
`axis_mm`. `--radius-mm` adds `encircled_energy` (of the transmitted power), and `--mfd-um` adds `fiber`: the
overlap with a centred Gaussian mode of that diameter, as `coupling` (of the transmitted power), `input_efficiency`
(of the power before the stop) and `coupled_power`. A Fresnel result also gives `boundary_power_fraction`, the light
near the edge of the padded grid; a diagnostic flags it above 1e-4 (raise `--padding`).

The focal sample pitch is wavelength x focal length / (padding x width); the observation window grows with
`--samples` at a fixed width. Hard stops put power into tails that run off any window, so check a number by raising
`--samples` and `--padding` in turn before relying on it. Samples must be even and at least 8, and samples x padding
at most 2048. Fresnel needs a padding of at least 2, and its distance is limited by the sampling (the message gives
the limit): widen the window or pad more.

Example (the shipped `examples/plates/pupil.yaml`: a 532 nm Gaussian with a 2 mm waist diameter on a 16 mm monitor):

```bash
uv run --extra wave optomech diffraction examples/plates/pupil.yaml pupil --source green --width-mm 8 \
  --focal-length-mm 100 --slit-mm 1 4 --radius-mm 0.02 --mfd-um 34
```

The 1 x 4 mm slit passes `transmitted_power` 0.68326 (the product of the error functions gives 0.68265);
`encircled_energy` within 20 um is 0.582, and `fiber.coupling` 0.685 of the light behind the slit (`input_efficiency`
0.468). Without the slit and with `--radius-mm 0.01693`, the ideal focal 1/e^2 radius, `encircled_energy` is 0.8637
against 1 - e^-2 = 0.8647, and the peak 2217 per mm^2 against 2221 for an ideal Gaussian focus.

Limits: one wavelength and one source per run; scalar and paraxial, so no high-NA vector focus; the lens is ideal
and thin, the stop is a hole in an opaque screen at the sampled plane, the fibre mode is a centred Gaussian. Detail
lost upstream (a beam already clipped by the bench) cannot be recovered: put the plane before the clipping.
