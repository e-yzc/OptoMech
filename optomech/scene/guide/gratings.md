## Gratings and phase plates

A `grating` or a `phase_plate` is a flat surface that adds a phase phi(x, y) across the beam (x, y in its local
frame, mm). A ray that meets it in order m gains m times the gradient of phi in its wave vector along the surface,
exactly (the grating equation, not paraxial), and its normal part follows from the ray's wavelength: it goes on
through the surface, or back from it where the element `reflects`. For a grating of period d that is

    sin(out) = sin(in) + m lambda / d      (the components along the grating's local x: across the grooves)

and the component along the grooves is kept (conical incidence). Order m adds m lambda / d to the ray's direction
along the grating's local x (for a level axis: in the table plane, so the grooves stand upright; `groove_deg` turns
them about the axis, from local x toward local y). Which sign a design needs depends on the side the light comes
from: trace it, and flip `order` if the light leaves the wrong way. The ray's optical path gains m phi lambda / (2 pi), so a Gaussian beam's field carries the
phase (`wave` blocks, couplings and interference stay right through a grating, and it changes a beam's width across
the grooves by cos(out) / cos(in)).

```yaml
- {name: G, type: grating, position: [0, 0, 75], yaw_deg: 20.875, diameter: 25.4, lines_per_mm: 1200,
   order: -1, reflects: true, efficiency: 0.7, second_order: {order: 0, efficiency: 0.2}}
- name: SLM
  type: phase_plate
  position: [100, 0, 75]
  yaw_deg: 135
  size: [15.36, 8.64]
  reflects: true
  phase:
    ramp: {period_um: 32, angle_deg: 90}           # a blazed ramp, 2 pi per period, rising along local y
    lens: {focal_length: 500}                      # -pi r^2 / (lambda0 f): a lens of f at the design wavelength
    zernike: {radius_mm: 5, waves: {4: 0.25, 11: -0.1}}   # Noll index: waves RMS at the design wavelength
    vortex: {charge: 1}                            # charge x the angle about the axis
    axicon: {angle_deg: 0.5}                       # -2 pi sin(angle) r / lambda0: a cone, every ray turned by it
    polynomial: [[2, 1, 0.05]]                     # [i, j, c]: c x^i y^j, radians, i + j <= 12
  design_wavelength_nm: 1064
  efficiency: 0.85
  second_order: {order: 0, efficiency: 0.1}        # the unmodulated light of an SLM
```

The `phase` terms add. `ramp` rises along local x turned by `angle_deg` toward local y. `lens` and `zernike` are
counted at `design_wavelength_nm`; Zernike terms are Noll's (indices 1 to 28, radial orders up to 6), normalised to an
RMS of 1 over `radius_mm` and continued as the same polynomial beyond it; in JSON, where keys are text, write the
index as text (`{"4": 0.25}`). `axicon` (needs `design_wavelength_nm`) is the phase -2 pi sin(beta) r / lambda0
of a cone: at the design wavelength every ray leaves turned towards the axis by beta = `angle_deg` (negative: away
from it), so a collimated beam of radius w makes a Bessel zone on the axis out to w / tan(beta). `{cone_deg,
material}` in its place is the glass cone it stands for (base angle alpha, light entering the flat face):
beta = asin(n sin alpha) - alpha, n at the design wavelength. Write `dispersion: refractive` for a glass axicon
(the same beta at every wavelength: the glass's own dispersion is not modelled); with the default, beta's sine
grows with the wavelength, as a diffractive axicon's does. The apex is a point: a ray through it goes straight on.
How the phase acts at other wavelengths:

- A `grating`, and a `phase_plate` with `dispersion: diffractive` (the default: an SLM, a kinoform, a zone plate),
  add the phase in radians at every wavelength, so the deflection grows with the wavelength (lambda / period for a
  ramp; a `lens` term has the focal length f lambda0 / lambda).
- A `phase_plate` with `dispersion: refractive` (a deformable mirror, a refractive phase plate, a spiral phase plate
  of glass) adds the optical path phi lambda0 / (2 pi), the same at every wavelength: its ramp deflects by lambda0 /
  period and its lens has the same f at every wavelength.

Each traced order passes its `efficiency` (a number or a spectrum, as a reflectance is; with a `second_order` the
two must add to at most 1 at every wavelength, the rest is lost). The first order goes on; the second is a ray of its
own, as a beamsplitter's reflection is. An order that does not propagate (the grating equation gives a sine above 1:
an evanescent order) is lost: the ray stops there, or goes on in the second order where that one propagates, and the
report names the element, the order and the wavelength.

Up to 8 orders at once (a beam sampler's 0 and +-1, a Dammann grating, a binary SLM's +-1 pair) are written as
`orders`, in place of `order`, `efficiency` and `second_order`: a list of whole numbers or `{order, efficiency}`
entries (efficiency as above, default 1; together at most 1 at every wavelength, the rest absorbed). The ray goes on
in the first listed order that propagates, and every later one that propagates is a ray of its own with its own
power, direction and optical path (so each order carries its own field); `children: {min_power}` (and
`--min-child-power`) drops the weak ones, and `max_rays` counts them all.

```yaml
- {name: sampler, type: grating, position: [0, 0, 75], yaw_deg: 0, diameter: 25.4, lines_per_mm: 300,
   reflects: false, orders: [{order: 0, efficiency: 0.9}, {order: 1, efficiency: 0.04}, {order: -1, efficiency: 0.04}]}
```

A `grating` may be `blaze`d instead of given efficiencies: `blaze: {angle_deg: 8.6}` (the facet angle; positive
favours the positive orders) or `blaze: {wavelength_nm: 500}` (the wavelength its facet is blazed for: in Littrow,
2 d sin(blaze) = |m| lambda, on a reflection grating; at normal incidence on a transmission one; in the blaze `order`,
default +1 or -1 by the sign of the first traced order other than 0), with `peak` (its efficiency at the blaze: a
number, default 1, or `{s: 0.9, p: 0.6}` for light polarized along and across the grooves) and, on a transmission
grating, `material` (the glass of its teeth, whose index at each wavelength sets the facet's delay). Each order's
efficiency then follows per ray from scalar blaze theory: a facet of depth h = d tan(blaze) delays the light across
one period by delta = n h (cos i + cos m) / lambda waves (reflection; h (sqrt(n_g^2 - n^2 sin^2 i) - n cos m) /
lambda in transmission), with i and m the actual angles of the incident ray and of the order from the normal, and
order m takes peak x sinc^2(m - delta): it changes with wavelength and angle, and is the peak exactly in Littrow at
the blaze wavelength. Where the traced orders that propagate would take more than the light (their sinc^2 sum above
1), they are scaled to sum to 1; what no traced order takes is absorbed. In a polarized scene the peak is s for the
field along the grooves and p across them, each order taking s |E_s|^2 + p |E_p|^2 and leaving with E_s and E_p
weighted by sqrt(s) and sqrt(p); without polarization, their mean. This is scalar theory, not a rigorous (vector,
coupled-wave) solution: no Wood's anomalies, no resonances, no polarization dependence of the envelope's shape,
and a thin facet (its depth enters only through the delay).

```yaml
- {name: G, type: grating, position: [0, 0, 75], yaw_deg: 17.5, diameter: 25.4, lines_per_mm: 1200, reflects: true,
   orders: [-1, 0], blaze: {wavelength_nm: 500, peak: {s: 0.9, p: 0.65}}}
```

Gratings and phase plates make no Fresnel ghosts; their
glass has no thickness or index in the trace (the body, for mounts and collisions, lies behind the face as a
mirror's for a reflecting one, beyond it as a filter's for a transmitting one: its `thickness` or the record's, else 6 mm for a
grating and 3 mm for a phase plate). A catalog grating (`list_parts` kind `grating`) sets its grooves, `reflects`
and the efficiency of its first orders (or its `blaze`): the scene gives `order` (1 or -1 with such a part),
`groove_deg` and `second_order`, or `orders` (orders 1 and -1 take the part's efficiency, the others give their own). `examples/spectrometer.yaml` (a Czerny-Turner resolving the sodium D lines) and
`examples/slm_steering.yaml` (a blazed ramp on an SLM steering a spot through a 4f relay, with a zero-order block)
show both.
