## Polarization

A scene traces polarization when a source has a `polarization` key (`unpolarized` included) or the scene has a
`polarizer`, a `waveplate`, a `faraday_rotator` or a beamsplitter with `polarizing: true`, or a mirror, beamsplitter
or filter whose coating treats s and p light apart (below). Any of these choices enables polarization tracking
for the entire scene.

Without those choices, each source uses the scalar model, averaging s and p power at each interface.
There is one automatic exception. When light from a wave source reaches a detector or monitor along multiple
optical paths, the engine retraces that source with two incoherent polarization copies. Other sources stay
scalar, even at a shared detector. The decision uses positive ray power and the optical paths before beamlet
analysis, so geometric optimization, irradiance and full traces use the same model. Crossing a passive monitor
adds no path. A phase step of exactly one wave can trigger this retrace even though field analysis later joins
the two sides into one continuous beam. Set `polarization: unpolarized` explicitly to preserve polarization
between successive interfaces even on a single path.

Where it is traced, each ray carries its field as a complex vector across its direction (a Jones vector in the
lab frame), and every face acts on it by its own s and p amplitudes: a glass face by the Fresnel amplitudes (a
coated face passes sqrt(1 - R) of both, with no phase between them), total internal reflection by its phase between
s and p, a mirror as an ideal metal (the same for s and p), a plain beamsplitter as r = i sqrt(R), t = sqrt(T) for
both (a coating given for s and p apart: its own for each, below), a polarizing beamsplitter by s and p in the plane of incidence on its splitting plane. A ray's power is still
what it carries; its polarization decides what each face lets through.

A source without a `polarization` key in such a scene is unpolarized: it is traced as two copies of each ray,
polarized along its local x and along its local y, each with half the power. The two copies never interfere: their
powers add, at a detector as in a field.

By default a ray that leaves its source off the axis carries the source's polarization in the source's local x and y made
square to it: x projected across the ray, y = ray x x. A ray along local x itself (a `rays` source's `direction:
[1, 0, 0]`, within 1e-6 rad) takes y projected across it instead, and x' = y x ray: E along local x becomes E along
-z (the source's axis reversed) for a ray along +x.

Gaussian sources with `polarization_basis: lp01` and FC launches instead use
the shortest rotation from local z to each ray. This preserves the radial and
azimuthal polarization directions and reverses the detector rotation below.
Use this convention for reciprocal single-mode launch and collection.

The polarization elements are thin ideal planes, as a `filter`: no glass thickness, index or Fresnel reflection in
the trace. Their angles are in the element's local x (horizontal) and y (up), from x toward y, as for a source:

- `polarizer`: passes `transmittance` (Tmax) of the light polarized along `transmission_axis_deg` and Tmax /
  `extinction_ratio` of the light across it; it absorbs the rest.
- `waveplate`: delays the light polarized along its slow axis (`fast_axis_deg` + 90) by
  2 pi (order + retardance) design / lambda behind that along its fast axis, at any angle of incidence (the
  dispersion of the birefringence is not modelled). A half-wave plate turns linear light at angle a from its fast
  axis to -a; a quarter-wave plate at 45 deg makes it circular.
- `faraday_rotator`: turns the polarization by `rotation_deg` from local x toward local y for light travelling along
  its axis, and by the same turn in the lab for light going back: unlike a waveplate it is not reciprocal, which is
  what an isolator (`examples/isolator.yaml`) needs. The turn is the same at every wavelength (no Verdet
  dispersion): a catalog rotator states its design wavelength in its band.
- a polarizing beamsplitter: lossless (Ts + Rs = Tp + Rp = 1), from its two extinction ratios. A cube is one ideal
  splitting plane: its glass is not traced.

A plain beamsplitter's `phase_deg` (the interference paragraph under the report's `wave` block) is its reflection's phase for s and p alike.

Coatings for s and p light: a mirror's, beamsplitter's or filter's `reflectance` and `transmittance` may each be
given for s light (polarized across the plane of incidence) and p light (in it) apart, each a number or a spectrum
(its own `n_eff` and `aoi_deg`: a maker quotes about 2.08 for s and 1.62 for p; the s pair, and the p pair, share
theirs), and a mirror or beamsplitter may take `sp_phase_deg`, the phase of its reflected p amplitude against its
reflected s one (the retardance on reflection, default 0):

```yaml
- {name: IC, type: beamsplitter, position: [100, 0, 75], yaw_deg: 136, diameter: 25.4,   # a cavity input coupler at 44 deg
   reflectance: {s: 0.9965, p: 0.957}, transmittance: {s: 0.0035, p: 0.043}}
- {name: M, type: mirror, position: [200, 0, 75], yaw_deg: 135, diameter: 25.4,
   reflectance: {s: 0.98, p: 0.95}, sp_phase_deg: 12}
```

Such a coating turns polarization on for the scene (an unpolarized source is then traced as its two copies), so light
that meets two of them keeps (Rs1 Rs2 + Rp1 Rp2) / 2, not the product of the means. s light reflects sqrt(Rs) and p
light sqrt(Rp) e^(i sp_phase_deg) of its amplitude, with the reflection's own phase (-1 at a mirror, e^(i phase_deg) at
a beamsplitter); both pass sqrt(T) of theirs, without phase. A beamsplitter's p light keeps the energy bound on its
phase, `phase_deg` + `sp_phase_deg` (so a lossless one takes `sp_phase_deg` 0 or 180 only). The values hold at every
angle of incidence (a spectrum moves with it as above); at normal incidence, where s and p are one, a coating that
treats them apart still splits the light along a direction the engine picks: give such a coating to an element met
off its normal. `{s: x, p: x}` with no `sp_phase_deg` is one coating, traced as `x`. Catalog parts: the Generic input
couplers (GIC25) and thin-film polarizers (GTFP25).

`examples/polarization.yaml` is a half-wave plate and a polarizing cube used as a variable splitter. The isolator
is a scene of three elements (polarizer, rotator, analyzer at 45 deg): there is no single isolator part.

Where polarization is traced, each detector and monitor in the report has a `polarization` block, in its local x
(horizontal) and y (up), from x toward y. For a tilted crossing, the engine takes the shortest rotation that
aligns the ray with the nearer detector normal (+z forward, -z backward), rotates its electric field by the same
amount, and reads x and y there. This preserves orthogonality and keeps unpolarized light unpolarized.

```yaml
polarization: {stokes_s1: 0.5, stokes_s2: 0.866025, stokes_s3: 0.0, dop: 1.0, pol_angle_deg: 30.0, ellipticity: 0.0}
```

`stokes_s1`, `stokes_s2`, `stokes_s3` are the Stokes parameters over S0 (S1: x against y; S2: +45 against -45 deg;
S3: right against left circular, +1 for `circular: right`), each ray's weighed by its power, so the two copies of
unpolarized light add in power. `dop` is the degree of polarization (0 for unpolarized light, 1 for fully
polarized); `pol_angle_deg` the angle of the polarization ellipse's major axis, between -90 and 90 (null where the
light has no linear part: circular or unpolarized); `ellipticity` its minor over its major axis, + right-handed
(null for unpolarized light). Light of one source that reaches a detector along several paths adds here as if
incoherent; where a field is traced, `field` gives the same from the summed field (the paths interfere there).
`by_source` has a block per source. Each is a target for the optimizer (Optimize), which can turn a polarizer's
`transmission_axis_deg`, a waveplate's `fast_axis_deg` or a bare Faraday rotator's `rotation_deg`.
