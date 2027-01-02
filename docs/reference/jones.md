# Polarization extinction in reflection

Use the Python checkout or the packaged CLI with the CAD runtime. Both examples
launch a 780 nm Gaussian from a 5 µm mode field diameter and collect the
reflection into a second single-mode fibre. The splitter transmits half the
input power and redirects half the return into the collection arm. These
are ideal optical models without mounting hardware.

```sh
uv run optomech extinction examples/jones_confocal.yaml output --source input --analyzer analyzer --monitor pupil --width-mm 10 --refine
uv run optomech extinction examples/jones_circular.yaml output --source input --analyzer analyzer --monitor pupil --width-mm 10 --refine
```

The analyzer's configured angle defines the desired signal. The leakage
measurement rotates it 90° at fixed placement. For circular analysis, leave
the quarter-wave plate fixed in front of the analyzer. Account for every
reflection when choosing the bright state. In the circular example the
sample and splitter each reverse handedness. The plate converts the return
to vertical linear polarization, so the bright angle is 90°.

## Reading the measurement

For each setting the report gives the power at the collimated monitor after
the analyzer, the power coupled into the receiving Gaussian LP01 mode and
their ratio. Both `coupled_power` and `reciprocal_coupled_power` are measured
before the receiving facet. The efficiencies use the same convention.
For an FC receiver, `guided_power` and `reciprocal_guided_power` multiply
those powers by `facet_transmission` once. The transmission is unity when
the receiver has no facet model. A common facet loss cancels in extinction.
A normal single-mode fibre accepts both transverse polarizations. Their
coupled powers add.

- `free_space_db` is 10 log10 of the desired to leakage pupil power ratio.
- `fiber_db` uses the direct field overlap at the receiver for the same ratio.
- `reciprocal_fiber_db` uses the two reverse launches described below.
- `enhancement_db` is `fiber_db` minus `free_space_db`. Positive values mean
  that the collection optics and fibre suppress leakage more than signal.

Both ideal examples give 60 dB extinction before and after fibre coupling.
Their only leakage is the analyzer's finite transmission of one millionth.
The bright and dark fields have the same spatial profile, so the receiving
mode accepts the same fraction of each.

Use `polarization_basis: lp01` on a Gaussian source representing a single-mode
fibre. This rotates both transverse axes onto each skew ray by the shortest
rotation, the inverse of the receiver convention. FC sources select this
automatically. Other Gaussian sources default to `projected_x`, which projects
the local horizontal axis across each ray. These specify different physical
angular spectra. Mixing the two conventions can create apparent spatial
filtering even for an ideal reflector. The LP01 model assumes a transverse
Gaussian waist and does not solve the vector eigenmodes of a real fibre.

A useful positive control in [the vector reference](../../tests/physics/polarization/test_vectorial_reference.py)
rotates the polarization of one tail of a Gaussian using a half-wave plate.
The analyzer selects the core or the tail. If the tail contains fraction
`t` of the incident power, the matched fibre accepts powers proportional to
`(1-t)²` and `t²`. At a cutoff one standard deviation from the centre,
`t ≈ 0.1587`, giving about 7.25 dB extra rejection.

Without `--refine`, `converged` is null. Refinement runs the initial ray count,
twice and four times that count, then doubles the grid samples per axis at
the largest count. The final result includes earlier readings in `previous`.
A stable ratio can hide changes in both powers. Inspect
`refinement.ratios_stable`, `powers_stable` and `efficiencies_stable`
separately. Each quantity must span at most 0.1 dB across all four runs.
For powers and efficiencies `refinement.span_db` uses 10 log10 of the
maximum divided by the minimum for each analyzer setting. Zero is unresolved.
Overall convergence also requires clean diagnostics at every level. The
two projections must agree to 0.1 dB and within 0.001 of the pupil power.
Check `--width-mm` independently. A numerical zero or a ratio
at floating-point roundoff gives null. An unilluminated plane raises an
error. Neither implies infinite experimental extinction. A stable result
only checks sampling within this model.

## Jones pupil

```python
from optomech import load_scene, jones_pupil, reciprocal_coupling

scene = load_scene("examples/jones_confocal.yaml")
p = jones_pupil(scene, "input", "return")
print(p.powers("H", "H"))
print(p.circular()[p.valid])
r = reciprocal_coupling(scene, "input", "pupil", "output", width_mm=10)
print(r["amplitudes"], r["direct_amplitudes"])
```

The `return` monitor is upstream of the analyzer. Each row of `p.matrix`
is a complex 2×2 transfer matrix at one launch ID, with output polarization
first and H,V input columns. The circular basis is R,L with R = (1, −i)/√2.
Use `direction="backward"` for a return through a shared monitor.
Backward crossings reverse the Jones y axis to keep the frame right-handed.
The positions in `xy_mm` keep the monitor axes. The two columns share
`opl_mm`, which is separate from polarization phase. `present` flags
individual recorded columns and `valid` selects rows with at least one.
Missing amplitudes are zero. Recombined paths require the field model.

`powers` integrates ray powers. A coherent overlap also needs the phase,
illumination and spatial sampling weights. The reciprocal calculation uses
the polarized Gaussian beamlet fields directly. It launches the detector's
two unit-power modes backwards, undoing the detector's polarization rotation.
In common transverse monitor coordinates the complex amplitude is the integral
of the forward field dotted with the physically backward field. Do not
conjugate the latter a second time. The two calculations may differ by a
common phase. Compare their powers or relative polarization phases.

Use a single coherent polarized source, a reciprocal optical train, and a
monitor in air spanning the full collimated beam. Every collected path must
cross that pupil once toward the fibre. Both APIs reject collected branches that
bypass the monitor. The extinction command also checks analyzer order.
The diagnostics identify field quality issues on forward and reverse traces. Disable ghosts and child pruning.
The beamlet field is transverse and paraxial about the measurement axis.
The annular reference in `tests/physics/polarization/test_jones_reference.py` checks
polarization transport and coherent cancellation through NA 0.8 for
individual rings. The vector reference integrates the reflected pupil over
the full cone at NA 0.8 and checks all three complex focal-field components
against independent Richards–Wolf integrals. This validates Jones transport
and projection. High-NA beamlet propagation remains an approximation.

## Plots

```sh
uv run python examples/jones_pupil.py -o pupil.png
uv run python examples/jones_pupil.py --circular -o circular.png
uv run python examples/jones_sweep.py -o sweep.png --refine
```

The sweep varies the objective focal length and clear radius at fixed
illumination. Fill is the nominal collimated Gaussian radius divided by
pupil radius. Use `--offset` in receiving mode radii and `--defocus` in
nominal paraxial Rayleigh ranges. Open markers are exploratory results.
Review the printed diagnostics before interpreting a trend.
