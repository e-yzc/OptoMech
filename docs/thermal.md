# Thermal analysis and tolerancing

Use `thermal` to trace a nominal assembly at a set of uniform temperatures. Use
`tolerance` on the same file to test manufactured assemblies at those temperatures.
Both commands use the native scalar geometric tracer. Temperatures are absolute kelvin,
positions and lengths are millimetres, and wavelengths are nanometres.

```sh
uv run optomech thermal examples/thermal/housing.yaml
uv run optomech thermal examples/thermal/pair.yaml
uv run optomech tolerance examples/thermal/pair.yaml --sensitivity
uv run optomech tolerance examples/thermal/pair.yaml --monte-carlo 1024 --seed 73 --compensate --report pair.html
uv run optomech tolerance examples/thermal/pair.yaml --replay 294 --seed 73 --compensate
```

Python exposes the same results through `optomech.tolerancing.thermal(path)` and
`optomech.prepare_tolerance(path)`. Ordinary `trace` and `sequential` commands use
the original scene schema. Use a file without the thermal block for those commands.

## A folded beam at 77 K

In the [housing example](../examples/thermal/housing.yaml), the beam travels along X,
reflects at a plane mirror and travels along Y to a camera. A 50 mm aluminum arm
positions the mirror. A 50 mm Invar arm and 100 mm stainless spacer position the camera.
The mirror and detector surfaces retain their shapes. The temperature label refers to
the hardware. There is no liquid nitrogen in the optical path.

```yaml
thermal:
  reference_k: 293.15
  cases:
    - {name: room, temperature_k: 293.15}
    - {name: nitrogen, temperature_k: 77}
  supports:
    - {of: fold, material: aluminum_6061_t6, vector_mm: [50, 0, 0]}
    - {of: camera, material: invar_36, vector_mm: [50, 0, 0]}
    - {of: camera, material: stainless_304, vector_mm: [0, 100, 0]}
```

Each support is a directed length from a fixed datum or the preceding joint, expressed
in world coordinates at the reference temperature. The solver adds
`(scale - 1) * vector_mm` for each segment to the named element and its associated
hardware blockers. Vectors describe the expanding portions of a load path. They need
not sum to the world position. Unlisted supports, the table and sources stay fixed.
Include shared segments once for each element they support.

At 77 K the mirror moves −194.52 µm along X and the camera moves −20.01 µm along X.
The 174.51 µm difference exceeds the 100 µm pointing allowance. The steel spacer
contracts by 280.19 µm along Y, which does not affect the nominal on-axis pointing.
### Comparing support materials on the same assemblies

Changing the camera's X arm from Invar to 6061-T6 cancels the nominal X drift.
The comparison below holds the steel spacer, 0.05° mirror tilt half-width,
100 µm centroid limit and 10,000 manufacturing draws fixed (seed 73).

| X arms | Pass at 293.15 K | Pass at 77 K | Pass at both |
|---|---:|---:|---:|
| 6061-T6 and Invar | 56.98% | 29.39% | 7.09% |
| Both 6061-T6 | 56.98% | 57.01% | 56.98% |

The mixed pair shifts the cold acceptance interval toward negative mirror tilt.
Only a small part overlaps the room-temperature interval. Matching the X arms
restores that overlap. The remaining failures come from mirror tilt in this
idealized geometry. These simulated fractions do not predict hardware yield
without measured assembly tolerances.

```python
from pathlib import Path
from optomech import ToleranceStudy

scene = Path("examples/thermal/housing.yaml").read_text()
for arm in ("invar_36", "aluminum_6061_t6"):
    study = ToleranceStudy(scene.replace("invar_36", arm))
    result = study.monte_carlo(10_000, seed=73)
    print(arm, [c["yield"] for c in result["thermal_cases"]], result["yield"])
```

## Expansion from the installed hardware

Run `uv run optomech thermal examples/thermal/assembly.yaml` for two independent
post stacks or `uv run optomech thermal examples/thermal/spacer.yaml` for a
camera located from the lens. Both work with `tolerance` and the same case list.
Use the following block inside `thermal` in place of manual `supports`.

```yaml
  assembly:
    datum_mm: [0, 0, 0]
    materials:
      MB4560/M: aluminum_6061_t6
      BA1S/M: aluminum_6061_t6
      PH30/M: aluminum_6061_t6
      TR30/M: stainless_304
      LMR05/M: aluminum_6061_t6
      CS165MU/M: aluminum_6061_t6
```

These are illustrative material assignments. Verify each construction and
temperature range before using a result. Each part number maps to one expansion
model across the scene. Use `fixed` for a deliberate zero expansion assumption.
Missing and unused assignments are errors. Glass still uses the optical models
below. The table datum defaults to the world origin and must lie on the table top.
Sources stay fixed in world coordinates.

The tracer follows the bolt selected by mechanical placement, including any
lateral offset through the base, to the holder top. It assumes the post is
clamped there. Only the exposed length contributes to the height above the
holder. The next segment runs from the tapped mounting position to the seat.
A flush thread insert adds no length. For a camera this includes the signed
offset to the sensor and its axis height. A mirror is located by its back face
with constant substrate thickness.

For a singlet, placement supplies the shoulder contact annulus. Each draw
recomputes the contact from the perturbed surface and thickness with the
mount aperture and glass radius scaled independently. The optic midpoint
follows that contact. The rear contact includes wedge when checking the
mount thickness limit. Automatic paths also scale the dimensions and bores
of the associated hardware blockers. Detector active area stays fixed.

### Connecting a spacer

Remove the downstream element's mount and add this list under `assembly`.

```yaml
    spacers:
      - {from: lens, to: camera, material: titanium_grade_5}
```

The placement graph has no spacer connectivity. Declare each link once.
The solver infers the signed axial length from the upstream rear vertex
to the next lens front vertex, the axial station of the camera tap or an
inline detector plane. It adds the camera's tap-to-sensor distance with
the camera material. These are ideal axial constraints. No spacer solid,
aperture or annular end contact is inferred. Only forward coaxial chains
with one mounted root are accepted. Lens thickness changes propagate to
downstream seats. The profile check includes
relative axial placement errors and wedge. It does not resolve collisions
introduced by decenter or tilt.

In these examples, cooling from 293.15 K to 253.15 K reduces the lens
midpoint to sensor distance by about 46.17 µm on separate posts and
18.04 µm on the titanium link. This is mechanical travel. Use the optical
measurements to assess focus. Each case's `models` lists the segment
vectors, materials, sources and displacements. `assembly_paths` gives
the nominal total XYZ translation in mm, including the contact correction.
The reported shoulder `contact_mm` is relative to the reference midpoint.

Placement errors describe local deviations about a moving seat. A root
height compensator carries its spacer chain. Other compensators, tilted
mounts, unverified shoulders, cages, fibre assemblies and launch plates
require a different support model. Check radial fits, bevels, preload,
retention and collisions separately. The model assumes unconstrained
isotropic strain within each part and a single mounting path per optic.


## Axial dimensions

The [air-spaced pair](../examples/thermal/pair.yaml) uses two N-BK7 singlets.
Declare one gap per lens, including the final image distance.

```yaml
  gaps:
    front: {material: aluminum_6061_t6, datum: front_vertex}
    rear: {material: invar_36, datum: rear_vertex}
```

For as-built thickness `t`, clear gap `g`, glass scale `s` and structure scale `h`,

- `rear_vertex` (default) gives a new gap of `h*g`. The spacer starts at the back face.
- `front_vertex` gives `h*(t+g) - s*t`. The housing locates the next front seat or
  image plane from the current front seat. The glass consumes part of that distance.

The reported `delta_mm` is the change in the constrained length before manufacturing
errors. It describes the pitch for a front seat. Use `material: fixed` for a deliberately
invariant length. The entrance pupil is fixed. Radii, thickness and diameter expand
together. Conic constants stay fixed and each aspheric coefficient of degree p scales
by s raised to 1−p. Without assembly paths, bench singlets expand about their midpoint.

For `sequential-surfaces`, use S0, S1, … as targets. A glass row controls its outgoing
index, thickness, aperture and radius. Its air exit face inherits the glass scale
unless assigned a separate surface model in `optics`. At a cemented interface
the outgoing glass sets the common curvature. This is a free-expansion approximation.
Specify `gaps` only for finite non-glass distances, using the default datum.
Other distances and unassigned free surfaces stay fixed.

## Material models and provenance

Each case has a `models` list with target, role, material, source, valid range,
expansion law and scale. Optical entries include the index law and resolved nominal
indices by wavelength. Use the JSON for numerical review. HTML and CSV summarize
the material choices and case results.

| Material ID | Source and model | Supported temperature | Change per 100 mm from 293.15 K to 77 K |
|---|---|---|---|
| `aluminum_6061_t6` | [NIST 6061-T6](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm), integrated strain, 4% fit error | 4–300 K | −389.03 µm |
| `stainless_304` | [NIST 304](https://trc.nist.gov/cryogenics/materials/304Stainless/304Stainless_rev.htm), integrated strain, 5% fit error | 4–300 K | −280.19 µm |
| `invar_36` | [NIST Fe-36Ni](https://trc.nist.gov/cryogenics/materials/Invar%28Fe-36Ni%29/Invar_rev.htm), integrated strain, 5% fit error | 4–300 K | −40.02 µm |
| `titanium_grade_2` | [NBS Monograph 29, Table 2.1](https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph29.pdf#page=12), **ungraded pure titanium proxy** | 4–300 K | ≈ −143 µm |
| `titanium_grade_5` | [NIST Ti-6Al-4V, UNS R56400](https://trc.nist.gov/cryogenics/materials/Ti6Al4V/Ti6Al4V_rev.htm), integrated strain, 1.5% fit error | 4–300 K | −162.44 µm |
| `inconel_718` | [NIST Inconel 718](https://trc.nist.gov/cryogenics/materials/Iconel%20718/Inconel718_rev.htm), integrated strain, 1.1% fit error | 4–300 K | −223.75 µm |
| `beryllium_copper` | [NIST beryllium copper](https://trc.nist.gov/cryogenics/materials/Beryllium%20Copper/BerylliumCopper_rev.htm), unspecified grade, 1.5% fit error | 4–300 K | −296.25 µm |
| `stainless_316` | [NIST 316](https://trc.nist.gov/cryogenics/materials/316Stainless/316Stainless_rev.htm), integrated strain, 5% fit error | 4–300 K | −280.19 µm |
| `aluminum_5083` | [NIST 5083](https://trc.nist.gov/cryogenics/materials/5083%20Aluminum/5083Aluminum_rev.htm), integrated strain, 4% fit error | 4–300 K | −389.03 µm |
| `N-BK7` | [SCHOTT glass data](https://shop.schott.com/medias/schott-datasheet-n-bk7-eng.pdf?context=bWFzdGVyfHJvb3R8NjkxODAwfGFwcGxpY2F0aW9uL3BkZnxoZTUvaDM4Lzg4MTAzMTYxMDM3MTAucGRmfGJjNmI4ZjFmY2Q1NjMxMTE0MjkzMTUwOGRmMTUzOTg2NWJjZTgzMjA0OTc2NTNiMThjN2RhMjI4NGZmMWM4MWU), mean CTE 7.1 ppm/K and [TIE-19](https://media.schott.com/api/public/content/63b62a0d73a640efa8c6fde92f2ad5c2), dry normal air | 243.15–343.15 K, reference 293.15 K, 365–2000 nm | Outside model |
| `fixed` | Explicit invariant assumption | No material data | 0 by assumption |

NIST gives strain relative to 293 K. The length ratio is
`(1 + strain(T)) / (1 + strain(reference))`, including the low-temperature plateaus.
The quoted fit errors are relative to the underlying data. They do not define a
probability distribution for a particular batch. Verify the alloy and heat treatment.
For N-BK7 the solver converts relative catalog index to absolute, applies the SCHOTT
temperature polynomial, then divides by the dry-air index at the new temperature.
The wavelength range is a conservative implementation limit.

Unknown glasses and out-of-range temperatures fail validation. A custom model can
override a material by name or be assigned to one lens via `optics`. For example,
the following **synthetic** linear model applies to the front singlet only.

```yaml
  optics: {front: measured_sample}
  materials:
    measured_sample:
      source: Synthetic regression example
      range_k: [250, 310]
      cte_ppm_per_k: 8
      dn_dt_per_k: 0.000003
```

Custom optical coefficients are relative to the surrounding medium, independent
of wavelength, and add to the existing dispersion. Mechanical materials only need
the expansion coefficient, range and source. Custom definitions take precedence
over the built-ins. A range declaration is the author's responsibility.

The built-in SCHOTT N-BK7 model requires an N-BK7 prescription. It cannot be
substituted for another glass or a numeric index. For a measured thermal response,
give the custom model its own name. Optical reports retain both the original
`dispersion` and the selected thermal `material`, including for `fixed` overrides.

### Choosing a titanium model

Use `material: titanium_grade_5` or `material: titanium_grade_2` on a support or gap.
For Grade 2, the built-in model uses ungraded titanium data. The model linearly
interpolates tabulated contraction from 293 K, then divides the resulting lengths
at the operating and reference temperatures. This gives about 143 µm of contraction
per 100 mm at 77 K, consistent with [NASA's pure titanium example](https://ntrs.nasa.gov/api/citations/20150000199/downloads/20150000199.pdf#page=37).
JSON marks this estimate with `proxy: true`. HTML and CSV identify the proxy
in the expansion law. Stock form and grain orientation can affect the result.
For tight fits, verify against the actual stock and orientation. A measured
mean CTE can override the ID in `thermal.materials` for its measured interval.

NIST uses the same expansion coefficients for 316 and 304 stainless, and for
5083 and 6061-T6 aluminum. Those pairs therefore predict identical changes in
length. Their other mechanical properties can differ.


## Assembly acceptance

Declare 1–128 named cases. Include the reference case explicitly to require
optical performance there. The solver checks whether the assembly fits at the
reference temperature even if the case list omits it. A negative as-built gap
cannot be rescued by cooling. Such assemblies remain in the yield denominator,
fail every case and count toward `factory_invalid_geometry`. The broader
`invalid_geometry` count includes assemblies with an invalid unadjusted
operating case, some of which a shared setting can recover.

The standalone sweep uses declared requirements when present. Without
a tolerancing block it returns throughput, geometric RMS radius and centroid
displacement. Displacement uses the nominal reference-temperature centroid.
If the reference detector is dark, an unconstrained sweep reports null displacement
at every temperature and preserves throughput, coverage and available RMS readings.
An explicit displacement requirement still needs a lit reference.

Each trial draws one set of manufacturing errors, applies it before expansion and
evaluates every declared case. The top-level yield counts assemblies that pass
every requirement across every case. Per-case yields share that same population.
Wilson intervals cover sampling uncertainty. They exclude material model error.
A finite case list makes no guarantee about intermediate temperatures.

With `--compensate`, `thermal.compensation` defaults to `reference_only`. The solver
adjusts at the reference temperature and reuses the achieved setting, including
repeatability error, across all cases. Search status then describes the factory
adjustment. Use `shared` to find a single setting against the combined requirements.
The command is treated as an additive displacement in operating millimetres.
The solver checks clearance at the commanded and achieved settings, including
the wedge rim and the factory image gap. A shared command can move the detector
before cooling to avoid an operating collision. Without `--compensate` there is
no adjustment.

`lost_after_setting` counts passing commands that fail after applying repeatability
error on the original alignment targets. For `reference_only` those are the factory
targets. Temperature drift alone does not increment this count. For `shared` the
targets span all operating cases.

The model covers scalar geometric benches with circular singlets, mirrors and
detectors, and sequential prescriptions. Manual supports translate rigid blockers.
It does not solve thermal gradients, contact forces, stress, mount distortion, changes in
actuator travel or CAD clearances. Recheck fits separately. Active per-temperature
refocus, thermal robust search, cost allocation, ghosts, polarization and wave optics
are outside this implementation.
