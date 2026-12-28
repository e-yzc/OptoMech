## What comes back

`trace_scene` and `beam_profile` default to `field_quality="full"`. Use `"fast"` for a
provisional report at the configured ray count. Where `wave.deferred_moments` is true,
the beam diameter, waist and M² still need a full calculation. With `"progressive"`,
clients subscribed to MCP progress get the provisional JSON before the full result.
The CLI accepts the same choices with `--field-quality` and sends the preview to stderr.

The report has `diagnostics`: sentences that name an element and give a number, such as a beam height
out of reach, two bodies overlapping, rays stopped by a mount, or an element no ray hits. An empty list
means nothing was found. It also has, per detector, power, centroid, RMS radius, divergence, `tilt_mrad`
(the beam's mean direction against the detector axis), `wavefront_rms_waves` and whether
the beam is collimated or where it focuses; with more than one source, `by_source` gives the same per source, so a
laser spot, an illumination field and test objects on one camera can be told apart; per element, rays hit and clipped; the chief ray's path;
`blocked` (which hardware took how much light); `collisions`; the mount stacks; and the parts list. An element with an
`annulus` aperture (an iris: a `block` with a hole) also has `rays_through_opening` and `power_through_opening`, the
light that passed through its hole (counted each time it passes, so light going out and back counts twice); such an
element is "not hit by any ray" only where no light passed through its hole either.

The detector's `rays` counts all recorded crossings, including extinguished rays. Only positive-power
crossings determine spot size, focus and wavefront fits. A source that contributes only zero-power
crossings remains visible under `by_source` as `dark` and does not suppress the other source's wavefront.

At a focus, every geometric ray can pass through a pinhole smaller than the diffraction spot.
Request [physical optics](diffraction.md) to check the transmitted power.
Find the pinhole by name in `physical.path` or, for several branches, in `physical.paths`.
Compare `incident_power` with `power` just after the stop on each route.
The final `physical.power` includes interference and the detector aperture.
For a receiving fibre, `physical.coupled_power` gives the power in the Gaussian mode.
Read `physical.coupling_error` if the fraction `physical.coupling` is absent.
Check `physical.diagnostics` and repeat with a finer grid.

For catalog parts with a specified wavelength range, `wavelength_mismatches` lists the
out-of-band sources aimed at each part. The check traces all explicit `launch` entries and
samples up to 19 rays per generated beam, including the chief ray, without hardware blocking them.

Ghost tracing is off by default. Set `fresnel: {ghost_order: 2}` to trace up to two reflections.
With a positive `ghost_order` in the report, each detector has `ghosts`, giving their `rays` and `power`,
`share_of_signal` (against the light itself there), and the brightest `paths`, each named by the surfaces of its
first two `reflections` (such as `["L1.s2", "L1.s1"]`: reflected back at L1's second face, then forward again at its
first), with its power, centroid, `rms_radius_mm` and `irradiance_vs_signal` (its mean irradiance over its RMS
disc against the signal's; given for a path of 10 rays or more). Only the five most powerful paths are listed.
Every path with at least 10 rays is checked for the 1% irradiance warning, including fainter paths
that focus into a small spot.
The viewer and the PNG draw ghost rays faintly in violet (the PNG at most 20,000 of their segments).
A trace takes at most 1,000,000 ghost ray-bounces (one ghost ray from one surface to the next): past them it traces no
more ghosts and a diagnostic says "ghost rays stopped after 1,000,000 ray-bounces"; the ghosts reported are then
incomplete and the light itself is not. Gratings among lenses multiply ghosts fastest (each 3-order grating crossed
makes 3 of every ghost): `fresnel: {ghost_order: 1}` or `children: {min_power: 0.01}` (which drops the ghosts of
coated faces, and any grating order or split under 1% of its ray) trace fewer ghosts in full.

When more than one path or crossing direction reaches a detector, read `wavefront_by_path`
(under `by_source` for several sources). Each path has a separate fit and `mean_opl_mm`.
The combined RMS is null so an arm delay cannot appear as a wavefront aberration.
Passive monitors do not split optical paths in the wavefront fit, fibre coupling or interference
calculation. The geometric fit removes piston separately for distinct optical paths even when
a whole-wave phase step makes the field continuous. This keeps the fit independent of which
other targets need beamlets. The optimization PNG shows the geometric RMS radius and the
power-weighted RMS of the individual wavefront fits, using the target's chosen reference.
At an interferometer use `wave.port_power` for coherent power. Detector `power` and hardware
`blocked` entries count rays, even at a dark fringe. To measure interference at a blocker,
place a directional monitor just before it. The report skips a field crossing both ways
and gives a diagnostic. Zero-power returns do not count as a second direction. If the
power-weighted directions cancel to within 1e-12 of the total power, the mean direction
is undefined. By convention the report gives zero tilt and an RMS divergence of pi/2 radians
(1570.8 mrad). Select one direction on the monitor for a beam profile.

`wavefront_rms_waves` is the RMS optical path error across the beam. `wavefront_reference` says against what:
`plane` (the best-fitting plane wave, for a collimated beam) or `focus` (a wave converging on the beam's centroid
in the detector plane, so defocus counts). For `focus`, each ray's path is taken to its closest approach to that
point rather than to a reference sphere through the exit pupil, as lens design programs do. The two agree for a
well-corrected focus and drift apart as aberration grows: about 2% for an LA1131 singlet at f/5 (0.665 against
0.651 waves). So read large values as a ranking, not a textbook number. Below about 0.07 waves a beam is diffraction limited. Spot sizes are
geometric: an RMS radius far below the wavelength means "diffraction limited", not a spot that small. For the
spot a beam really makes, give it a `gaussian` source and read `wave`.

Where a traced field arrives (a `gaussian` source, or `diffraction: true`), the detector has a `wave` block, measured
from the field rather than the rays, per principal axis of the beam (ISO 11146 second moments):
`beam_diameter_mm` (4 sigma: the 1/e^2 diameter of a Gaussian beam), `waist_diameter_mm`, `waist_shift_mm` (where
the waist is along the detector axis), `rayleigh_range_mm` and `m2`. A positive shift points along the detector or
monitor's positive axis even when the beam travels backward. The longitudinal plot uses the same sign. The axes are the
detector's x and y, unless the beam is turned from them (a cylindrical lens at an angle, an astigmatic beam): then
`axes_deg` is the angle from the detector's x toward its y to the first axis (between -45 and 45), the second
being 90 deg on, and every pair is along those axes (ISO 11146-2, simple astigmatism; a twisted beam is not
resolved). A beam clipped by an aperture or aberrated by a lens has M^2 above 1. A beam cut on its way (an aperture
or an edge that stops part of it) is measured as ISO 11146-1 prescribes, over three beam widths about its centre
(its far field 20 Rayleigh ranges either side of its waist), since the diffraction of a hard edge has no finite
second moments; `edge_power_share` then says how much of the light that passed the cut the beamlets' field lacks
(they blur the cut over their width), and the widths and M^2 read low by up to some 4 times that share (at the
focus of a beam cut at its 1/e^2 radius, M^2 1.06 at 1000 rays and 1.24 at 16000 against 1.28): more rays bring
them closer. One geometry is measured exactly instead, wherever that error could pass 2%: a near-collimated
Gaussian focused by one unmounted `ideal_lens` onto a detector in its focal plane, cut by the lens's round aperture
(from 0.70 beam radii) or by one block's straight edge (from 0.35), whose cut field is propagated without beamlets
(widths and M^2 within 2% of the closed forms, at any ray count). Passive monitors leave this
correction in place. On a fibre face (`fiber` or `mode_field_diameter`)
it also has `coupling`, the share of the light arriving that enters the fibre mode, and `coupled_power`, the power
the mode takes, on the scale of `power`. For coherent light, `coupled_power` equals `coupling` times the
wave sources' combined `port_power`, even with several sources or a common aperture before a splitter.
A dark port therefore contributes zero. Light from a source without a traced field counts in `port_power`
and is excluded from this calculation. With no wave light at the face, both quantities are zero.
For finite linewidth see below. In the paraxial report, `beam_coupling` describes the brightest
path before cuts and aberration. Ties favour the path with higher chief-beam coupling.
The paraxial `fiber` block adds path powers without interference. The optimizer keeps the scene's
coupling model throughout the search and reports that `model` on each coupling target. The default
is `paraxial`. Above 0.25 wave RMS of aberration the paraxial estimate is marked `rough`. When
field coupling is available, the report then shows it under `fiber` with `model: field` and retains
the paraxial value as `paraxial_coupling`. A paraxial optimizer still judges the latter.
To optimize the field result, set `coupling: {model: field}`.

The paraxial aberration fit and the fraction that passed a cut depend on ray sampling.
A path with fewer than eight illuminated rays gets no aberration correction. In this case
`insufficient_fit_rays` gives the lowest such count among contributing paths, and
`aberration_waves` is null if the brightest path lacks a fit. Increase the ray count until the
estimate stabilizes. Coupling targets carry the final quality flags, including `rough` and
`insufficient_fit_rays`, even when the Python solver runs with `summarize=False`.
Diagnostics identify warnings at either the initial or the final settings.
If the illuminated samples cannot constrain a quadratic fit even with eight or more rays,
`rank_deficient_fit` indicates that the path has no aberration correction.

When the field projection requires more power than is available, `wave.coupling_error`
replaces `wave.coupling` and `wave.coupled_power`. For overlapping clipped pupils, check
the convergence of both port power and coupling near destructive interference.

The paraxial calculation scales the uncut overlap by the fraction of the beam that passed.
This assumes a mode match. Clipping can change the beam shape and even improve the match.
When an illuminated path loses more than 1% to clipping and its uncut chief beam couples less
than 99%, `fiber.clipped_mismatch` and the diagnostics flag the approximation. This warning
alone leaves the model unchanged. Check with `coupling: {model: field}` and increase the ray count
until the coupling stabilizes.

For a flat-top beam only the coupling is given: its second moments depend on how sharp its edge is. Light that arrives without a
beamlet counts as not coupled (and in `port_power`, also where none of a source's light keeps one). If the field is blurred (`beamlet_phase_error_rad`), the diagnostics say how many
rays the source needs (`rays_needed`), or, where more rays would not help, to make the beam less divergent at the
detector. Where the beam was cut on its way to a fibre, the coupling is normalised to the light that passed, which
corrects the blur of the cut. For a matched beam, `edge_coupling_error` estimates the remaining error
from the square of `edge_power_share`. With mode mismatch the error can be larger. Above 0.005 the field counts as blurred too and the diagnostics give `rays_needed`.
`uv run optomech beam scene.yaml DETECTOR --png out.png` (the `beam_profile` tool) draws that field: its
intensity on the detector with the fibre mode, the beam through its waist, and its profiles. When several sources
contribute positive ray power, select one with `--source NAME` or the MCP `source` argument, even if only one
has a traced field. At an interferometer the beam report's `power` and PNG title show the selected beam's
`wave.port_power`. Its `ray_power` gives the sum before interference. If the field exceeds the beamlet or path
limits, the beam report gives `power: null`, the ray sum in `ray_power` and the reason in `wave.skipped`.
A PNG request on the same field fails with that reason. The beam report includes the numerical
warnings for the selected beam, including resolution, missing beamlets and coherence. The PNG
labels the power basis and the coupling model used for its displayed values.

The field is traced as one Gaussian beamlet per ray, each following its ray to first order, so a lens's
aberrations are resolved down to the beamlet size; the engine picks the narrowest beamlets the detector allows. Light from different sources does not interfere.
Where the scene traces polarization, each beamlet carries its ray's polarization: the field has an x and a y
component at the detector, a fibre's mode takes either (its coupling sums both), and the two copies of unpolarized
light add in power. Otherwise the field is scalar. The `polarization` block's `field` Stokes values weigh each
source by the power its field puts on the detector (its share of `port_power`), so a source at a dark fringe adds
nothing. For paths from the same source the polarization cross terms carry the same degree of
coherence as the port power. Two equal, orthogonally polarized arms with a delay well beyond the
coherence length therefore give unpolarized light.

Light of one source that reaches a detector along several paths (a Michelson, a Mach-Zehnder) interferes there. A
beamsplitter reflects with a phase of i and transmits with none (r = i sqrt(R), t = sqrt(T)), a mirror reflects with
-1, so the two ports of a lossless splitter share the power: what one port lacks, the other has (examples/michelson.yaml).
A splitter with R + T below 1 loses the rest; a lossy (metal-film) splitter's phase between r and t need not be 90
deg: give it as `phase_deg` (r = sqrt(R) e^(i phase_deg), the same from both sides, s and p alike). Energy
conservation bounds it: |cos(phase_deg)| <= (1 - R - T) / (2 sqrt(R T)), so a lossless splitter takes only +-90, and
R = T = 0.4 anything from 75.5 to 104.5 deg (or -104.5 to -75.5); a value outside is refused, naming the range. A
`phase_deg` other than 90 needs `reflectance` and `transmittance` as numbers (not spectra).
A scene that names no polarization is of unpolarized light. Where a wave source reaches a detector along two or
more illuminated optical paths, the trace tracks two orthogonal copies of that source's rays whose fringes add
in power. Other sources stay scalar. The report lists those detectors by source under `unpolarized_interference`.
Where the arms differ by an odd number of reflections, unpolarized light shows no
fringe there (s light's fringe and p light's are complementary), and arms whose fields arrive orthogonal (one turned
by a periscope out of the table plane, or by a waveplate) do not interfere. Name the polarization (`{linear_deg: 90}`
for s light in a fold in the table plane) for the fringe of polarized light. A scene with one path per detector is
traced once, without polarization. Each path keeps its Gouy phase through every focus, also where the two axes do
not focus together (a cylindrical lens: pi / 2 per line focus).
The `wave` block of such a detector also gives `paths`, `port_power` (the power the field puts there: 4 R T of
the input at a Michelson's bright fringe, 1 for a lossless 50:50 splitter, 0 at a dark one) and `visibility` (2 |<E1|E2>| / (P1 + P2) of the two
brightest paths: 1 for equal, aligned beams, lower for unequal powers, sizes, curvatures or a tilt between them).
The opposite sides of a phase step can interfere in the image and the fibre mode. Their overlap integrates
to zero in the total power because they came from disjoint parts of the source. If a phase plate covers
part of just one arm, the calculation divides both arms into the same launch regions. Splitter copies
interfere within each region. The report skips the field above 40,000 beamlets per detector or 1,024 paths
from one source at a detector. Field calculations also limit each set of path masks to 64 MiB. If a target
exceeds a path limit, optimization stops with a scene error. Reduce the ray count for a large field or
limit the number of splitter paths or diffraction orders.
For a source with a linewidth (Sources), each pair of paths interferes times its degree of coherence |gamma| at the
difference of their optical paths (each path's power-weighted mean at the detector), so a port reads between the
coherent fringe and the sum of its paths' powers, and the two ports of a splitter still hold the input between
them. The `wave` block then also gives `path_difference_mm` and `degree_of_coherence` of the two brightest paths,
and `path_opl_spread_mm` (with a diagnostic) where one path's own optical path spreads across its beam enough to
lose 1% of coherence within it (a detector turned from the beam, a very short coherence length), where the fringe it
shows is deeper than the light's. Beam sizes, images and fibre `coupling` assume coherent light within
each source. This applies to source weights and optimizer residuals for `coupling` too. Field Stokes
values and a fibre's `coupled_power` use the same |gamma| as `port_power`. With finite linewidth,
`coupled_power` can therefore differ from `coupling` times `port_power`.

For a rectangular camera with `pixel_um`, `--pixel-roi LEFT BOTTOM NX NY` selects native
pixels from a zero-based lower-left origin. In MCP, set `pixel_roi` to those four integers.
Use it in place of `--bins`, `--size-mm` and `--center-mm`. For example, the 1440 by 1080
CS165MU/M in `examples/plates/catalog.yaml` has a 3.45 um pitch. Select its four central
pixels with `--pixel-roi 719 539 2 2`. Adjacent regions count a shared boundary ray once.
Use several regions for a frame larger than 1048576 pixels.

For a geometric irradiance image use `optomech irradiance examples/plates/splitter.yaml transmitted
--source blue --bins 48 32 --size-mm 3 2 --center-mm 1.6 0 --rays 50000 --png spot.png`
or the MCP tool `detector_irradiance`. The window defaults to the active aperture's bounding rectangle
centered on the axis. Choose [columns, rows] independently of `pixel_um`, up to 16384 each and
1048576 pixels total. Use `--wavelength-nm` for an exact source wavelength and `--direction` for
a subset of recorded crossings. A return on a two-way monitor counts again unless filtered.

`irradiance_per_mm2` starts at the bottom left. Rows increase along local y and columns along local x.
Pixel values use source power units per square mm. Multiply their sum by the two `pixel_size_mm`
components to recover `binned_power`. Add `excluded_power` outside the window for `selected_power`.
Both outer edges count. Internal boundaries belong to the pixel above or to the right. Increase
ray count to check sampling. The map excludes ghosts, diffraction and interference. Use the wave
report for coherent port power.

For diffraction at an ideal Fourier focus, place a wide monitor before the intended stop.
Run `uv run --extra wave optomech diffraction examples/plates/pupil.yaml pupil
--source green --width-mm 8 --focal-length-mm 100 --slit-mm 1 4 --radius-mm 0.02`
or use MCP `pupil_diffraction`. One forward scalar field is sampled and masked at the
monitor. Replace `--focal-length-mm` with `--distance-mm` for Fresnel propagation in air.
Both virtual observation planes leave the bench unchanged. Use `--diameter-mm` instead of
`--slit-mm` for a round stop. Refine `--samples` and `--padding` independently before
relying on encircled energy.

For one centred round lens and a collimated Gaussian, use MCP `fiber_scan` or
`uv run --extra wave optomech fiber-scan examples/plates/fiber_scan.yaml fiber
--source beam_a --offsets-mm -0.02 0 0.02`. This experimental angular overlap keeps
defocus and spherical aberration together. Positive offsets follow the detector axis.
Verify the best sample with a resolved field before changing the bench.

A `monitor` lets light pass both ways. The default `direction: both` records all crossings.
Use `direction: forward` to measure rays travelling along the positive monitor axis or
`direction: backward` to measure rays travelling against it. The selection affects measurements
and optimization targets. Physical surface crossings and ray paths stay unchanged.
Leave a gap between a monitor and the surface you want to measure. For example, place
the monitor 0.0001 mm before a mirror to measure the incident beam. If a ray reaches
the monitor and another surface or monitor within 1e-9 mm of travel, the trace raises
`SceneError`. This applies even when the selected direction excludes that crossing.
On a two-way monitor `optomech beam scene.yaml pupil --direction backward` isolates the
return. The beam and irradiance commands decide automatic polarization from the crossings the
scene records before selecting a direction. Use `direction="forward"` or `"backward"` in `beam_profile`.
This selection cannot recover crossings already excluded by the scene.

Check `mechanics.collision_bodies.mode` when comparing clearances. The `cad` mode checks model
solids, `vendor` uses cached vendor bodies for hardware and `primitives` checks approximate
boxes and cylinders. The fallback to primitives without CAD adds a diagnostic.
The CLI option `--no-cad` selects primitives explicitly. With `--no-collisions`, the mode is
`skipped` and `collisions` is null. Only an empty list indicates that a check found no collisions.
Hardware can still block rays in either mode. Check
`mechanics.unmounted`, cages and any placeholder holders separately. The parts list reports a
`priced_subtotal_usd` and a null `total_cost_usd` if prices or custom items are missing.

`collisions` covers bodies of different elements, parts of one element that are not made to touch (a mount
sitting on its post holder, an optic against its post), and anything that reaches into the breadboard.

Limits worth knowing: light is unpolarized unless the scene traces polarization (see Polarization), and then
Fresnel losses are for unpolarized light; a lens coating is a flat residual
inside its band, and a mirror, dichroic or filter curve depends on the wavelength only (not on the angle of
incidence or polarization); ghosts are incoherent (no interference with the beam); flat filters and splitters default to ideal planes
unless a substrate is specified; hardware stops rays as simple boxes and cylinders.
