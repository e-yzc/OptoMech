# Files over 500 lines

The starting snapshot of `a6e366d` included the pending lens editor changes.
Of 93 text files over 500 lines, 55 contained first-party code or tests.
The count includes comments, blank lines and a final unterminated line.
It covers tracked and unignored working files, excluding binary assets and ignored build output.

## Source and tests

Each row gives the original path, its line count before and after, and the modules that took over work.
Module names are relative to the original directory. Existing entry points remain in place.

The ray tracer now passes batch geometry, launch information and recording state between stages.
The optimizer separates problem construction, scoring and search. Native numerical kernels stay
in headers where they need to be inlined. The browser assembles shared-scope scripts in template
order through `view/assets.py` for both the local server and offline builder.

| Original file | Before | After | Extracted modules |
|---|---:|---:|---|
| [`native/barrel_design.cpp`](../native/barrel_design.cpp) | 581 | 349 | `barrel_plan.h` |
| [`native/interaction.h`](../native/interaction.h) | 1,305 | 460 | `surface_response.h`, `polarized_response.h`, `diffraction_orders.h` |
| [`native/intersection.h`](../native/intersection.h) | 1,008 | 253 | `aperture_bounds.h`, `asphere_roots.h` |
| [`native/main.cpp`](../native/main.cpp) | 542 | 438 | `catalog_cli.h` |
| [`native/mechanics.cpp`](../native/mechanics.cpp) | 618 | 464 | `mechanics_collision.cpp` |
| [`native/mechanics_scene.cpp`](../native/mechanics_scene.cpp) | 643 | 328 | `mount_stack.cpp`, `mount_stack.h` |
| [`native/ordered.h`](../native/ordered.h) | 806 | 421 | `ordered_step.h` |
| [`native/ordered_bind.cpp`](../native/ordered_bind.cpp) | 566 | 466 | `ordered_design_bind.h` |
| [`native/ordered_design.h`](../native/ordered_design.h) | 517 | 492 | `ordered_algebra.h` |
| [`native/ordered_variant.h`](../native/ordered_variant.h) | 527 | 290 | `ordered_variant_model.h` |
| [`native/physical_scene.h`](../native/physical_scene.h) | 668 | 461 | `physical_train.h` |
| [`native/prescription.cpp`](../native/prescription.cpp) | 636 | 346 | `prescription_format.h`, `prescription_trace.cpp` |
| [`native/report.cpp`](../native/report.cpp) | 2,185 | 346 | `report_internal.h`, `report_scene.cpp`, `detector_report.cpp`, `mechanics_report.cpp`, `bench_optimize.cpp`, `bench_plan.h`, `bench_alignment.h` |
| [`native/scene.cpp`](../native/scene.cpp) | 1,012 | 480 | `surface_scene.h`, `element_scene.h` |
| [`native/tolerance.cpp`](../native/tolerance.cpp) | 601 | 306 | `tolerance_check.h`, `tolerance_simulation.cpp` |
| [`native/transport.cpp`](../native/transport.cpp) | 708 | 427 | `transport_check.h`, `transport_step.h`, `transport_tables.cpp` |
| [`optomech/analysis/physical.py`](../optomech/analysis/physical.py) | 510 | 338 | `physical_transfer.py` |
| [`optomech/analysis/report.py`](../optomech/analysis/report.py) | 1,140 | 348 | `detector_report.py`, `diagnostics.py`, `summary.py` |
| [`optomech/cli.py`](../optomech/cli.py) | 827 | 466 | `cli_analysis.py`, `cli_parts.py` |
| [`optomech/engine/frozen/metal.py`](../optomech/engine/frozen/metal.py) | 797 | 102 | `geometry.metal`, `bounce.metal` |
| [`optomech/engine/packing.py`](../optomech/engine/packing.py) | 504 | 466 | `bounds.py` |
| [`optomech/engine/trace.py`](../optomech/engine/trace.py) | 1,847 | 394 | `batch.py`, `ray_launch.py`, `path_state.py`, `recording.py`, `bounces.py`, `collect.py` |
| [`optomech/mcp_server.py`](../optomech/mcp_server.py) | 744 | 343 | `mcp_runtime.py`, `mcp_analysis.py` |
| [`optomech/mechanics/__init__.py`](../optomech/mechanics/__init__.py) | 566 | 478 | `advice.py`, `bill.py` |
| [`optomech/mechanics/cad.py`](../optomech/mechanics/cad.py) | 1,377 | 306 | `cad_assembly.py`, `cad_hardware.py`, `cad_optics.py` |
| [`optomech/optimize/design.py`](../optomech/optimize/design.py) | 590 | 273 | `scoring.py` |
| [`optomech/optimize/solver.py`](../optomech/optimize/solver.py) | 1,194 | 465 | `least_squares.py`, `prealign.py`, `problem.py`, `solution.py` |
| [`optomech/parts/audit.py`](../optomech/parts/audit.py) | 538 | 363 | `audit_checks.py` |
| [`optomech/parts/catalog.py`](../optomech/parts/catalog.py) | 602 | 331 | `catalog_schema.py` |
| [`optomech/parts/generic.py`](../optomech/parts/generic.py) | 2,253 | 268 | `generic_base.py`, `generic_coatings.py`, `generic_devices.py`, `generic_filters.py`, `generic_flats.py`, `generic_hardware.py`, `generic_lenses.py`, `generic_prisms.py`, `generic_reflectors.py` |
| [`optomech/parts/vendor.py`](../optomech/parts/vendor.py) | 656 | 346 | `step_dimensions.py` |
| [`optomech/rays/queries.py`](../optomech/rays/queries.py) | 564 | 483 | `encounters.py` |
| [`optomech/scene/build.py`](../optomech/scene/build.py) | 757 | 448 | `source_specs.py`, `spectral_checks.py` |
| [`optomech/scene/elements.py`](../optomech/scene/elements.py) | 773 | 465 | `lens_specs.py`, `reflectors.py` |
| [`optomech/sequential/surface_optimize.py`](../optomech/sequential/surface_optimize.py) | 850 | 234 | `surface_problem.py`, `surface_validation.py` |
| [`optomech/view/documents.py`](../optomech/view/documents.py) | 891 | 417 | `document_trace.py`, `draft.py`, `replay.py` |
| [`optomech/view/editing.py`](../optomech/view/editing.py) | 567 | 381 | `numeric_edits.py` |
| [`optomech/view/lens.py`](../optomech/view/lens.py) | 1,036 | 374 | `lens_model.py`, `lens_pupil.py`, `lens_search.py` |
| [`optomech/view/payload.py`](../optomech/view/payload.py) | 1,057 | 338 | `geometry.py`, `ray_details.py`, `schematic.py` |
| [`optomech/view/server.py`](../optomech/view/server.py) | 691 | 176 | `responses.py`, `routes.py` |
| [`optomech/view/static/home.html`](../optomech/view/static/home.html) | 766 | 225 | `inline/tabs.js`, `inline/library.js` |
| [`optomech/view/static/index.html`](../optomech/view/static/index.html) | 4,577 | 460 | `bench.css`, `inline/catalog-dialog.html`, `inline/viewport.js`, `inline/optics.js`, `inline/diagram.js`, `inline/bench.js`, `inline/cameras.js`, `inline/selection.js`, `inline/edits.js`, `inline/transforms.js`, `inline/inspector.js`, `inline/measurements.js`, `inline/annotations.js`, `inline/review.js`, `inline/layers.js`, `inline/session.js` |
| [`optomech/view/static/lens.css`](../optomech/view/static/lens.css) | 1,293 | 449 | `lens-analysis.css`, `lens-sheet.css` |
| [`optomech/view/static/lens.js`](../optomech/view/static/lens.js) | 2,574 | 444 | `lens-studies.js`, `lens-surfaces.js`, `lens-sheet.js`, `lens-solver.js`, `lens-plots.js`, `lens-workspace.js` |
| [`optomech/view/static/mounts.js`](../optomech/view/static/mounts.js) | 538 | 493 | `floating.js`, `mount-form.js` |
| [`optomech/view/static/picker.js`](../optomech/view/static/picker.js) | 998 | 496 | `model-preview.js`, `projection.js`, `placement.js` |
| [`optomech/wave/attach.py`](../optomech/wave/attach.py) | 544 | 340 | `seams.py` |
| [`optomech/wave/mesh.py`](../optomech/wave/mesh.py) | 605 | 444 | `pupil_sheet.py` |
| [`tests/parts/test_generic.py`](../tests/parts/test_generic.py) | 510 | 402 | `test_generic_identity.py` |
| [`tests/physics/test_interferometer_ports.py`](../tests/physics/test_interferometer_ports.py) | 542 | 387 | `test_coherent_replay.py` |
| [`tests/physics/test_ordered.py`](../tests/physics/test_ordered.py) | 628 | 354 | `test_ordered_jacobian.py` |
| [`tests/physics/test_wave_cut_beams.py`](../tests/physics/test_wave_cut_beams.py) | 625 | 487 | `test_wave_pieces.py` |
| [`tests/view/test_movement.py`](../tests/view/test_movement.py) | 559 | 429 | `test_clipboard.py`, `viewer_js.py` |
| [`tests/view/test_viewer.py`](../tests/view/test_viewer.py) | 552 | 425 | `test_schematic_beams.py` |
| [`tests/view/test_viewer_display.py`](../tests/view/test_viewer_display.py) | 642 | 386 | `test_viewer_controls.py`, `viewer_js.py` |

## Files retained intact

The remaining 38 files are maintained as documents, third-party sources or data.
The table lists their ownership or the boundary to use if they need to grow.

| File | Lines | Reason or future division |
|---|---:|---|
| `benchmarks/native/m5.json` | 1,373 | Recorded results for one benchmark environment. |
| `docs/cell-mounts.csv` | 844 | One catalog audit table. Filter by part or vendor when reading. |
| `docs/commands.md` | 1,349 | Separate bench, sequential and catalog commands if the reference grows. Preserve links to command headings. |
| `docs/edmund-mounts.csv` | 1,381 | One catalog audit table. Filter by part or vendor when reading. |
| `docs/edmund-retention.csv` | 859 | One catalog audit table. Filter by part or vendor when reading. |
| `docs/edmund-step.csv` | 1,381 | One catalog audit table. Filter by part or vendor when reading. |
| `docs/thermal.md` | 652 | Separate lens barrel design from installed bench expansion and material models. |
| `docs/thorlabs-step.csv` | 950 | One catalog audit table. Filter by part or vendor when reading. |
| `docs/tolerancing.md` | 810 | Separate sampling and reports, robust design, cost allocation and manufacturing. |
| `examples/sessions/confocal_camera_arm/steps/11.json` | 1,123 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/12.json` | 1,107 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/13.json` | 1,107 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/14.json` | 1,091 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/2.json` | 693 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/3.json` | 1,890 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/5.json` | 1,860 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/confocal_camera_arm/steps/8.json` | 973 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/fiber_coupling/steps/15.json` | 857 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/fiber_coupling/steps/17.json` | 907 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/fiber_coupling/steps/19.json` | 907 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/fiber_coupling/steps/3.json` | 1,860 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/michelson_dark/steps/2.json` | 1,890 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/michelson_dark/steps/7.json` | 588 | One recorded session step. The session reader loads it as a unit. |
| `examples/sessions/michelson_dark/steps/9.json` | 588 | One recorded session step. The session reader loads it as a unit. |
| `native/vendor/pocketfft/pocketfft_hdronly.h` | 3,872 | Third-party source. Preserve upstream layout for updates. |
| `native/vendor/yaml/api.c` | 1,393 | Third-party source. Preserve upstream layout for updates. |
| `native/vendor/yaml/parser.c` | 1,398 | Third-party source. Preserve upstream layout for updates. |
| `native/vendor/yaml/scanner.c` | 3,616 | Third-party source. Preserve upstream layout for updates. |
| `native/vendor/yaml/yaml.h` | 2,019 | Third-party source. Preserve upstream layout for updates. |
| `native/vendor/yaml/yaml_private.h` | 684 | Third-party source. Preserve upstream layout for updates. |
| `optomech/parts/materials.yaml` | 16,538 | Single dispersion database consumed by Python and the native bundle. Partition by glass supplier only with loader support. |
| `optomech/scene/SCENE.md` | 628 | Keep the MCP guide entry point. Sources, elements and mounting could become topics. |
| `optomech/scene/guide/materials.md` | 1,585 | Generated material index. Change the generator for vendor-specific views. |
| `optomech/scene/guide/sequential.md` | 545 | Keep the MCP topic. Separate prescriptions from merit functions and optimization if needed. |
| `optomech/view/static/three/OrbitControls.js` | 1,417 | Third-party source. Preserve upstream layout for updates. |
| `scripts/web/NOTICES.txt` | 1,855 | Bundled third-party notices. Keep license text complete. |
| `tests/data/golden/traces.json` | 3,250 | Golden metadata paired with the trace arrays. Regenerate both together. |
| `uv.lock` | 3,025 | Dependency resolution managed by uv. |

## Verification

The final suite passed 7,259 tests and skipped 2,301 under the default selection.
Ruff and mypy passed. Pytest ran with four workers and two OptoMech threads per worker.
The baseline snapshot had four portable builder failures because the tests depended on
another file adding `scripts/` to the import path. All six portable tests passed on the
baseline with that path supplied. A scoped fixture now supplies it. The checkout also
contains local ignored tests outside the snapshot.

All 452 array fingerprints across eight golden cases matched between builds.
On 36 top-level examples, both native report paths and four native optimizations
produced 76 identical outputs. The extended viewer benchmark compared 460 arrays
across four examples at its standard tolerances. The desktop app, both offline
pages and both CLI packages were smoke-tested. The frozen Metal shader sources
reassemble byte for byte. The frozen GPU engine was not run.

### Before and after timings

Two separate Python 3.12 processes ran the starting snapshot and the edited checkout
on the same Mac with one OptoMech thread each. Each pair ran sequentially and the
order alternated. The first two series used opposite starting orders. The three series
used two warmups each, then 20, 30 and 50 measured pairs respectively. Short calls repeated for at least 40 ms of CPU time
per sample. Compilation and startup are excluded. Other work on the machine affected
elapsed time, especially during the first series.

Times are median milliseconds per call. Each change is the median of 100 paired
after/before ratios minus one. Pairing reduces the effect of machine load changing during
a run, so the percentages can differ from dividing the two displayed medians.
The geometric mean across the 19 workloads was **+0.09% (-0.19% to +0.29%)** for CPU time and
**+0.08% (-0.19% to +0.28%)** for elapsed time. Parentheses show approximate 95% bootstrap
intervals from 3,000 resamples of pairs within each workload. They describe run
variation on this machine, without accounting for systematic effects.

| Workload | CPU before | CPU after | Change | Elapsed before | Elapsed after | Change |
|---|---:|---:|---:|---:|---:|---:|
| Worst field | 0.247 | 0.240 | -3.7% | 0.247 | 0.241 | -3.7% |
| Beam expander | 1.285 | 1.289 | -0.5% | 1.285 | 1.289 | -0.5% |
| Fibre confocal draft | 40.631 | 38.959 | +2.4% | 40.837 | 39.009 | +2.4% |
| Michelson fringes | 38.001 | 38.613 | +1.3% | 38.061 | 38.695 | +1.4% |
| Confocal example | 283.088 | 280.134 | +0.7% | 286.583 | 287.076 | +0.7% |
| Beam expander report | 4.914 | 4.822 | -0.6% | 4.918 | 4.840 | -0.7% |
| Generic catalog | 73.841 | 77.578 | +0.7% | 73.959 | 77.612 | +0.7% |
| Ordered lens pair | 2.111 | 2.103 | -0.2% | 2.113 | 2.105 | -0.2% |
| Ghost trace | 4.302 | 4.241 | -0.8% | 4.315 | 4.258 | -0.8% |
| Viewer ray payload | 8.965 | 8.943 | +0.4% | 8.976 | 8.958 | +0.4% |
| First frame | 5.186 | 5.299 | -0.6% | 5.193 | 5.305 | -0.6% |
| Optimizer `coupled_0.001` | 16.874 | 16.973 | +0.2% | 17.062 | 17.031 | +0.3% |
| Optimizer `coupled_0.0` | 16.714 | 16.732 | +0.6% | 16.759 | 16.768 | +0.6% |
| Optimizer `two_wells` | 7.228 | 7.003 | -3.5% | 7.244 | 7.007 | -3.5% |
| Optimizer `worst_field` | 14.237 | 14.106 | +0.1% | 14.264 | 14.226 | +0.3% |
| Optimizer `rounded` | 3.827 | 3.795 | -0.3% | 3.829 | 3.798 | -0.4% |
| Optimizer `confocal` | 116.086 | 122.425 | +3.3% | 116.252 | 122.577 | +3.1% |
| Optimizer `confocal_staged` | 117.259 | 120.365 | +3.5% | 117.343 | 120.409 | +3.5% |
| Optimizer `bounded` | 1.287 | 1.272 | -1.1% | 1.287 | 1.273 | -1.1% |

The first five measurements use `trace` on preloaded examples. The beam expander
report includes loading with collisions skipped. The ordered pair uses 10,000 rays.
The ghost trace uses order two. The viewer measures schematic ray payloads from
an existing trace and the first drawing of a fresh beam expander document.
Catalog generation uses the default seed. The eight solver cases come from
[`benchmarks/optimizer.py`](../benchmarks/optimizer.py) with its default settings.
Both confocal cases therefore use the same sampling settings. Scores, feasibility,
termination, ray counts and evaluations matched in all eight cases.

The aggregate interval includes zero. The confocal solves still took 3.1% and
3.5% longer in paired comparisons, and both remained slower in the final series.
The draft fibre trace took 2.4% longer. The cause remains unresolved. A trial
shortcut for ordered ray IDs did not improve the solves and was removed.

The broader [example benchmark](../benchmarks/example_traces.py) aborted on the
original checkout when it tried to export a sequential doublet as an air-spaced
singlet bench. The timings above cover the named workloads only.
