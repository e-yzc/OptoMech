## Pupil diffraction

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
