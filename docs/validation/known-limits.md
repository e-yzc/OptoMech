# Known limits

Choose the calculation that matches the measurement. See [known issues](known-issues.md)
for specific defects and workarounds and [the report guide](../../optomech/scene/guide/report.md) for report keys.

## Reading a result

- **Ray spot sizes are geometric.** `rms_radius_mm` and `max_radius_mm` exclude diffraction.
  For a Gaussian laser or single-mode fibre, the detector's `wave` block estimates beam size, waist and M².
  For a spot behind a pinhole or stop, use [physical](../reference/commands.md#physical) to calculate the
  intensity and transmitted power on a supported path.
- **Detector `power` counts rays.** It adds the power of every ray that arrives, so at a dark interferometer port it
  is not zero. For coherent power at a port, read `wave.port_power`.
- **Unpolarized by default.** Without explicit [polarization tracking](../../optomech/scene/guide/polarization.md),
  the engine averages s and p power at each face. It automatically retraces a wave source with two
  polarization states if multiple optical paths from that source reach a detector or monitor. Other
  sources stay scalar. Set `polarization: unpolarized` to track polarization even on a single path.
- **Ghosts are optional.** Fresnel losses apply even when the reflected rays are not followed.
  Set `fresnel: {ghost_order: 2}` to report them under each detector's `ghosts`. The optimizer ignores them.
- **No diagnostic does not mean no problem.** An element without a mount is listed in `mechanics.unmounted` and
  gives no diagnostic. Check that list before calling a bench buildable.
- **The catalog is not guaranteed.** Records are read from vendor pages, drawings and lens files. Check a number a
  result depends on against the vendor's current specification.
- **Point sources** sample a disk uniformly on a plane normal to the axis. Collection fractions
  scale with the squared tangent of the cone half-angle. Use weighted explicit rays for isotropic
  emission or a measured radiation pattern, especially at wide angles.

## Optical elements

- **Nearly tangent rays.** The asphere intersection search brackets crossings inside a bounded
  aperture region. Two crossings closer than the final subdivision can still go unresolved.

- **Surfaces.** Plane, sphere, conic and even asphere, each rotationally symmetric or as a cylinder, and toroids on
  a singlet. A cemented lens has spheres and planes only, with no cement layer. A curved mirror is on axis only:
  there is no off-axis parabola.
- **Lens outlines.** Round or rectangular. The edge of a cylindrical or rectangular lens stops a little more light
  than the real glass side does. Lenses sold in a housing are not in the catalog.
- **Prisms.** One convex glass with plane faces. No cemented prisms and no birefringence. Ground faces and both ends
  absorb the light that reaches them, with no scatter. A prism stands only on a platform mount.
- **Gratings and phase plates.** Thin phase surfaces on a plane, with the exact grating law and up to 8 orders per
  hit, each order a ray. Efficiency is a number, a spectrum, or scalar blaze theory: no Wood's anomalies and no
  vector solution. A Thorlabs ruled grating's blaze peak is one number read off the vendor's typical efficiency
  plot (the average of both polarizations at the blaze wavelength, to about 0.02): expect a real grating to differ,
  and its two polarizations to differ from each other; the record's source note names the plot. A phase is a polynomial (degree up to 12), Zernike terms (Noll index up to 28), a vortex or a
  cone, never a sampled map, so a spatial light modulator has no pixels, wrapping or quantization loss. They make no
  ghosts, and their glass has no thickness or index in the trace.
- **Axicons.** A thin cone phase with a point apex; a glass axicon's cone angle is the same at every wavelength. A
  field through an axicon converges slowly with the ray count (a beam width 13% high at 2000 rays, 1% at 10000).
- **Acousto-optic cells.** A thin grating that traces order 0 and one first order, with a weak-coupling efficiency.
  No frequency shift, no polarization dependence, no ghosts.
- **Ideal lens.** A perfect thin lens. Its optical path is exact only between its focus and infinity.
- **Splitters, filters and plates.** Ideal planes, with no glass, unless the scene gives an inline cube or round
  plate a `substrate` ([SCENE.md](../../optomech/scene/SCENE.md)).
- **Materials.** Ordinary traces use isotropic indices at catalog temperature. The
  [thermal study](../reference/thermal.md) supports uniform expansion and temperature-dependent indices
  for specified materials. Sources must be within the material's wavelength band.

## The field, beams and fibres

- **Scalar physical optics** requires a surviving ray on each route from one monochromatic source.
  Angular spectrum propagation uses one grid and vertex phase screens on curved faces.
  Large deflections can make those screens inaccurate. Scaled propagation changes intermediate
  and detector windows using a paraxial Fresnel integral. Surface propagation follows the actual sag for
  a centred objective near focus or a two-lens fibre relay. It requires a single-valued
  pupil map and represents a coaxial mount bore as a circular stop at the optic.
  Mesh propagation handles tilted and displaced lenses and mirrors on one route.
  It traces optical paths within each group and diffracts between reference planes.
  A mesh group must end before a caustic. The focal solver can separate
  successive groups across detected foci in clear air. The sampled pupil probes
  can miss folds between samples. Each restart needs a resolved, smooth wavefront. The Python pupil API can recover
  folds in clear air from known ray directions, geometric paths and the
  distance back to a regular pupil. Overlapping sheets need known relative phase.
  Check convergence at hard aperture edges and steep phase gradients.
  Check the [path and sampling limits](../../optomech/scene/guide/diffraction.md) before
  using a spot size or coupling. The optimizer uses its own coupling objective.

- **Sharp pupil edges.** Finite beamlets smooth a cut. When clipped beams overlap, check
  `wave.port_power` and `wave.coupling` at increasing ray counts, especially near cancellation.
  See [remapped pupils](validation.md#remapped-pupils).

- **The Gaussian beamlet field is paraxial** about each detector's axis. Each beamlet follows its ray to first order. Where that
  blurs the field, the `wave` block gives `beamlet_phase_error_rad` and `rays_needed`, and the diagnostics say how
  many rays the source needs. Below 0.05 rad a coupling is good to about 1%.
- **Beamlet count.** Above 40,000 beamlets at one detector, `wave.skipped` flags the omitted beamlet sum.
- **Beam moments** are taken along the beam's principal axes (ISO 11146). A twisted beam is not resolved. A beam cut
  on its way reads low in width and M² (17% low at 1000 rays for a cut at the 1/e² radius) and converges slowly with
  rays.
- **Ray power of a Gaussian beam near its waist.** A `gaussian` source's rays start one of two ways, decided by
  the first surface on its axis (a `monitor` does not count): within 3 Rayleigh ranges of the waist they start
  across the beam at the source plane, along its wavefront there (parallel at a waist), beyond it they start
  from the waist, one per direction. Rays started across the beam do not spread by diffraction, so the ray `power`
  through any later aperture ignores the beam's growth from that plane on. With 785 nm, a 0.1 mm waist (Rayleigh
  range 10 mm), a lens of f = 50 mm 5 mm from the waist and a 0.2 mm detector 150 mm behind it, the detector's
  `power` is 0.86 where the beam puts 0.04 on it. Rays started from the waist come close (0.155 for 0.140 with the
  lens at 40 mm). The `wave` block is not affected: it is summed from the beamlets and gives the beam's size, waist
  and M² either way (1.414 mm for 1.414 mm in the case above, with the detector open). For the power a small
  aperture passes, read the beam size from a `wave` block in front of it rather than the ray `power` through it.
- **Single-mode fibres** are the Gaussian of their mode field diameter at each wavelength: no higher-order modes, no
  bend loss, no tolerance on the mode field diameter. A source outside a fibre's band is refused. Gaussian sources
  are TEM00.
- **Fibre coupling** defaults to a paraxial estimate. Clipping and aberration corrections depend on
  sampling. Fewer than eight illuminated rays on a path leave its aberration uncorrected.
  Above 0.25 wave RMS, `rough` flags strong aberration. The report may then show field coupling
  while the optimizer keeps its paraxial objective. Compare the model labels. A phase step or a
  clipped, mismatched beam can give a large error even at low fitted aberration. Recheck with
  `coupling: {model: field}` and increase ray counts until the result stabilizes.
- **Gaussian beams measured only by monitors.** If the axis meets no optic beyond the monitors, the last
  monitor sets the launch representation. Adding a distant monitor can change ray power at earlier ones.
  Keep a fixed detector on axis beyond the monitors when comparing readings.
- **Detectors** absorb and count only light arriving along their axis. A `monitor` measures and lets light pass
  both ways.

## Coherence, coatings and polarization

- **Coherence.** Different sources never interfere. The paths of one source to a detector do. A source's linewidth
  weights each pair by its optical path difference for `port_power`, `visibility`, field Stokes parameters
  and fibre `coupled_power`. Beam images, beam sizes and fibre `coupling` (including optimization targets)
  assume coherent light within each source. The model omits partial spatial coherence and dispersion across the line.
- **Coatings.** An anti-reflection coating is a flat residual reflectance at every angle within its band; outside the
  band the glass is bare. A mirror, splitter or filter spectrum is the vendor's curve at one angle of incidence,
  shifted with the ray's angle. The engine has no thin-film solver: a plate takes a coating table computed elsewhere (`tmm`, see SCENE.md). A spectrum table is never extrapolated: a source outside
  it is refused.
- **Polarization elements** (polarizer, waveplate, Faraday rotator, polarizing cube) are ideal thin planes with no
  angle dependence. Gratings, phase plates and ideal lenses turn the field with the ray, with no s and p difference.
- **Ghosts** are incoherent rays. Tracing them is off by default. Intentional beamsplitter paths are still traced.
  A trace takes at most 1,000,000 ghost ray-bounces. Past that the reported ghosts are
  incomplete and a diagnostic says so.

## Hardware

- **Hardware stops rays as boxes and cylinders**, not as vendor bodies. A mount is its bounding box with a round
  opening; adjuster knobs and thumbscrews are not resolved. A lens edge stops what reaches it. An optic without a
  mount stops nothing outside its aperture.
- **Mounts stand on a vertical post.** A tilt out of the table plane is checked against the mount's adjustment
  range.
- **Kinematic mounts.** The CAD model uses the nominal optic diameter to
  the catalog seat depth from the front, then carries the minimum clear
  opening through the remaining thickness. Check actual bore clearances,
  retaining rings, threads and adjuster protrusions against vendor hardware.
- **Mounting base slots.** CAD models of BA1S/M and GB-60 use a nominal 6 mm
  bolt shank for the holder hole and slot. BA1S/M has an open slot. The GB-60
  model ends the slot at the specified bolt travel. Check head clearance,
  threads and counterbores separately. Rays and primitive checks use the
  outer envelope of the base.
- **Parts no catalog mount holds** (some irises, Faraday rotators, square gratings) stand on a placeholder holder, a
  10 mm block that is not a part: a diagnostic names it and the parts list puts it under `not_in_catalog`, so a
  real holder must still be chosen.
- **Collisions** depend on the installed backend. Read `mechanics.collision_bodies.mode`. With CAD,
  `cad` checks solids built from catalog records. Without CAD, `primitives` checks approximate boxes
  and cylinders and reports a warning. A primitive envelope can miss an interior extremum
  of an asphere. Check close clearances with solids. Compare the same mode and catalog
  revision across machines. With CAD, `--vendor-bodies` selects `vendor` and requires the vendor files
  in the cache. See [installation options](../reference/commands.md#lightweight-installation-and-python).
- **The body audit** compares outer dimensions only, not bore depths, slots or thread positions. `body_audit:
  none` means a record's body was never compared.
- **A source has no catalog part.** `body: {size: [...]}` gives it a laser box that takes space; the parts list
  names it under `not_in_catalog`.

## Optimization

- The optimizer moves and turns elements within the ranges given. It does not choose parts.
- It is a local search from the scene as written. With a loose tolerance it may stop slightly above the minimum.
- Mechanics are checked on the result. With `avoid_collisions: true` it also rejects trial placements that collide.
- `sensitivity` uses local slopes before six-decimal rounding of the solved coordinates.
  A tiny displacement around a clipped focus can change the beam width calculation. When
  the final probes switch between masked-pupil propagation and beamlets, sensitivity is
  withheld. See [optimization limits](../../optomech/scene/guide/optimize.md).

## Performance

- **Coating tables.** Each coated surface takes space for its longest spectral curve. A batch
  pads each scene to the largest total column count among the scenes. Trace a scene with
  exceptionally large tables separately if the padding is costly.

- The CPU engine uses float64. Set `OPTOMECH_NUM_THREADS` to limit its worker count. There is no GPU engine.
- A trace stops splitting rays (beamsplitters, ghosts, grating orders) at 5,000,000 rays and its report says so.
- A trace whose rays are estimated to take more than 4 GB of memory (about 400,000 rays, or 73,000 of a source
  whose field is traced; half that in a scene of 64 optical surfaces or more) is refused unless the call confirms it
  with `--allow-large` or `allow_large: true`. The estimate is per ray, grown with the surfaces a ray may meet past
  32; it does not count splits, so a scene that splits each ray many more times than the examples can take more.
  `--min-child-power` (or `children: {min_power}`) traces fewer split rays.
- The viewer and catalog page include Three.js and work offline. The viewer needs WebGL to start, even for
  the schematic and editor. Without WebGL you can still run `optomech trace`, browse the catalog and read
  each part's audit.
