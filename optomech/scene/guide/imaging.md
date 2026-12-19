## Detector imaging

The report gives a detector's light as a few numbers (power, centroid, RMS radius). To see how it is spread, as a
camera would, bin the rays' power on the detector plane: the shape of a spot, a beam pushed off centre, vignetting,
an illumination field, the light of one source among several. This is geometric irradiance: each ray that crosses
the plane adds its power (after every loss on its way, Fresnel included) to the bin it lands in, divided by the bin's
area. There are no fringes, no diffraction, no ghosts and no sensor response (quantum efficiency, noise,
saturation); values are in source power units per mm^2. A tilted beam spreads over more bins by itself; there is no
further cosine weight.

Two ways in:

- `optomech trace SCENE --irradiance DETECTOR FILE.png` images a whole sensor at its own pixels. The detector needs
  `pixel_um` (a catalog camera's record gives it: 3.45 um for a CS165MU/M). Its report then has an `irradiance`
  block (`pixel_um`, `size_px`, `peak_power_per_mm2`, `power`, `png`). `pixel_um` alone, without the image, adds
  `centroid_px` (counted from the sensor's centre, not from a corner) and `rms_radius_px` to the detector.
- `optomech irradiance SCENE DETECTOR` (MCP `detector_irradiance`) bins a window you choose, on a detector or a
  monitor, with or without `pixel_um`: a grid of `--bins` over `--size-mm` around `--center-mm`, or a block of the
  camera's own pixels (`--pixel-roi`). It can keep one source, one wavelength or one direction of crossing. It
  returns the map as numbers (`irradiance_per_mm2`, laid out as described under "What comes back") with its frame in
  table coordinates. A fibre face is imaged like any detector: the fibre's coupling is not computed for it.

`selected_power` is the light that reached the plane and passed the source, wavelength and direction filters;
`binned_power` is the part of it inside the window and `excluded_power` the rest, which landed on the plane outside
the window. A nonzero `excluded_power` means the window is too small or off the beam, not that light was lost. Light
that never reached the plane is not counted at all: the report's `blocked` names what stopped it. The rim pixels of
a round or cut aperture keep their full area, so they read low where the aperture covers part of them.

The map is as fine as the rays allow. A bin value is a count of rays times their power, so with a few rays per bin
it is grainy, and `peak_power_per_mm2` reads high: raise `--rays` (or coarsen the grid) until the numbers you use
stop moving. A trace estimated to need more than 4 GB (about 10 kB a ray) is refused unless given `--allow-large`.

For the size of a laser beam, its waist and M^2, or the coupling into a fibre, use the `wave` block of a `gaussian`
source (or `optomech beam` / MCP `beam_profile`, which also draws the field's intensity): they come from the
traced field, so a focus has its diffraction-limited waist and paths that meet show their fringes. At a focus the
geometric map shows the ray spot, aberrations included, which can be far smaller than the real one. For the profile
behind a sharp stop, see Pupil diffraction.

Example (the shipped `examples/plates/catalog.yaml`: a 1 mm collimated beam at 780 nm through a BS014 cube and a
wedged BSN11 pickoff onto a CS165MU/M camera, whose glass pushes the spot off centre):

```bash
uv run optomech trace examples/plates/catalog.yaml --ghosts 0 --rays 100000 --irradiance camera camera.png
uv run optomech irradiance examples/plates/catalog.yaml camera --rays 100000 --bins 160 120 --size-mm 4 3 \
  --center-mm 0.8 0.3 --png spot.png
```

The camera receives `power` 0.41501 with `centroid_mm` [1.566, 0.612], `centroid_px` [453.82, 177.3] and
`rms_radius_px` 102.48; its `irradiance` block spans `size_px` [1440, 1080]. The 4 x 3 mm window (25 um bins) holds
all of it: `binned_power` 0.41501, `excluded_power` 0. A 0.5 x 0.5 mm window centred on the spot keeps 0.132 and
excludes 0.283. The peak of the 25 um map is 0.730 per mm^2 at 10,000 rays, 0.564 at 100,000 and 0.548 at 400,000;
on the 3.45 um pixels of the full sensor, at about 1.5 rays a lit pixel, it reads 1.39 at 100,000 rays.
