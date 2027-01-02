"""MCP tools for tracing, beam analysis and optimization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from anyio import from_thread
from mcp.server.mcpserver import Context

from ..analysis.field_quality import Preview, check_field_quality
from ..analysis.report import collision_mode, summarize
from ..engine.trace import ghost_orders, trace
from ..scene import (
    GHOST_ORDER_MAX,
    Scene,
    SceneError,
)
from ..scene.output import scene_output
from .runtime import _prescription, _require_scene_input, _scene, _tool, _traceable, _user_path


def _preview(ctx: Context | None) -> Preview | None:
    # MCP runs synchronous tools in an AnyIO worker. Send previews only through
    # the request's progress channel and leave the structured result unchanged.
    if ctx is None:
        return None

    def send(report: dict) -> None:
        from_thread.run(ctx.report_progress, 1., 2., json.dumps(report))

    return send


@_tool
def trace_scene(scene_yaml: str | None = None, scene_path: str | None = None, rays: int | None = None,
                blocking: bool = True, vendor_bodies: bool = False, ghosts: int | None = None,
                min_child_power: float | None = None, allow_large: bool = False, power_balance: bool = False,
                field_quality: str = "full", ctx: Context | None = None, collisions: str = "skipped") -> dict[str, Any]:
    """Trace a scene and return the report.

    power_balance=True checks ray power by source, including traced ghosts and pruned children.
    field_quality="fast" defers beam sizes, waist and M². "progressive" sends this provisional JSON
    as a progress message to subscribed clients, then returns the same report as "full" (default).
    Review `diagnostics` and verify detector targets. Check mechanics.unmounted, cages, collision mode and
    parts_list separately before calling a bench buildable. Detector power is geometric. For interference read
    wave.port_power and for coupling check the model used.
    `detectors` gives power, centroid, RMS radius, divergence, tilt, wavefront error and focus per detector. `blocked` says which hardware
    stopped how much light, `collisions` which bodies overlap, `mechanics.assemblies` how each mount stack is built.

    A detector hit can miss a required monitor. See scene_guide(topic="design") for checking ordered
    paths and diagnosing individual lost rays in Python. Use scene_guide(topic="aiming") for pupil sampling.
    rays changes the sample count for sampled sources. Explicit launch rows stay fixed. blocking=False lets light pass
    through mounts and posts, to see what the optics alone would do. Check mechanics.collision_bodies.mode.
    Hardware blocks rays by default. Collision checks are separate. Set collisions="primitives" for approximate
    overlaps, "cad" for solids or "auto" for the best available check.
    vendor_bodies=True needs CAD and all vendor hardware bodies cached (fetch_vendor_files).
    ghosts: maximum Fresnel reflections to follow at lens faces. Defaults to the scene's `fresnel.ghost_order`
    or 0 (off). With ghost tracing enabled, each detector reports the ghost light's power and its
    brightest paths, named by the surfaces that reflected it, with their irradiance against the signal's. Ghost
    light is kept apart: every other number in the report is the same at any value.
    min_child_power: a split's reflected light, a ghost or a second diffraction order is traced as a new ray only
    where it carries more than this share of its parent ray's power (default: the scene's `children: {min_power}`,
    else 0: only rays of no power are dropped). The light dropped is lost; raise it (0.001, say) to trace fewer rays.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    Give the scene as YAML text or as a file path, not both.
    """
    mode = collision_mode(collisions, vendor_bodies)
    check_field_quality(field_quality)
    scene = _traceable(scene_yaml, scene_path, rays, allow_large)
    if ghosts is not None and not 0 <= ghosts <= GHOST_ORDER_MAX:
        raise SceneError(f"ghosts must be 0 to {GHOST_ORDER_MAX}, not {ghosts}")
    order = ghost_orders(scene) if ghosts is None else ghosts
    if min_child_power is not None and not 0 <= min_child_power < 1:
        raise SceneError(f"min_child_power must be from 0 to below 1 (a share of the parent ray's power), not "
                         f"{min_child_power}")
    return summarize(scene, trace(scene, block=blocking, ghost_order=order, min_child_power=min_child_power,
                                  record_segments="report", record_power="summary" if power_balance else False),
                     use_vendor=vendor_bodies, field_quality=field_quality, on_preview=_preview(ctx), collisions=mode)


@_tool
def check_convergence(detector: str, measure: str, scene_yaml: str | None = None, scene_path: str | None = None,
                      rays: int = 500, max_rays: int = 32000, atol: float = 0.001,
                      allow_large: bool = False) -> dict[str, Any]:
    """Double rays per sampled source until three readings span at most atol in absolute units.
    Choose power (geometric), port_power (interference) or coupling (always field). Check status and samples.
    """
    from ..analysis.convergence import check_convergence as check

    return check(_scene(scene_yaml, scene_path), detector, measure, rays=rays, max_rays=max_rays,
                 atol=atol, allow_large=allow_large)


@_tool
def fiber_scan(detector: str, source: str, scene_yaml: str | None = None, scene_path: str | None = None,
               offsets_mm: list[float] | None = None, rays: int | None = None,
               allow_large: bool = False) -> dict[str, Any]:
    """Experimental HCIPy overlap for a centred Gaussian, one round lens and a fibre detector in air.

    Positive offsets_mm move the virtual fibre away from the lens. The best row is the best sampled offset.
    Requires one unclipped path. Confirm the result against a resolved field before using a design.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from ..analysis.axisymmetric import fiber_scan as scan

    scene = _traceable(scene_yaml, scene_path, rays, allow_large)
    return scan(scene, detector, source, [0.] if offsets_mm is None else offsets_mm)


@_tool
def physical_optics(detector: str, source: str, width_mm: float | None = None,
                    scene_yaml: str | None = None, scene_path: str | None = None,
                    samples: int = 512, padding: int = 2, png_path: str | None = None,
                    allow_large: bool = False, solver: str = "auto",
                    output_width_mm: float | None = None, plane_widths_mm: dict[str, float] | None = None,
                    tolerance: float | None = None, max_samples: int | None = None) -> dict[str, Any]:
    """Propagate a Gaussian or collimated source and combine the fields at a detector, fibre or monitor.

    Choose auto, angular_spectrum (common grid), scaled (Fresnel final step), surface
    (centred objective or fibre relay) or mesh (tilted or displaced objectives). Set width_mm for
    the input or pupil and output_width_mm for a separate detector window with scaled, surface or mesh. Set samples to
    the number of points per side and padding to the FFT side multiplier. Inspect diagnostics and
    repeat at finer sampling and larger windows to check convergence. For adaptive sampling set
    tolerance to a relative threshold and max_samples to a grid side limit. png_path writes a new
    irradiance image in the reported frame. allow_large overrides the ray memory guard.
    """
    from ..view.shared.irradiance import physical_image

    return physical_image(_traceable(scene_yaml, scene_path, None, allow_large), detector, source=source,
                          width_mm=width_mm, samples=samples, padding=padding, png_path=png_path,
                          solver=solver, output_width_mm=output_width_mm, plane_widths_mm=plane_widths_mm,
                          tolerance=tolerance, max_samples=max_samples)


@_tool
def pupil_diffraction(detector: str, source: str, width_mm: float, focal_length_mm: float | None = None,
                      scene_yaml: str | None = None, scene_path: str | None = None,
                      samples: int = 128, padding: int = 4, diameter_mm: float | None = None,
                      slit_mm: tuple[float, float] | None = None, radius_mm: float | None = None,
                      png_path: str | None = None, distance_mm: float | None = None,
                      mfd_um: float | None = None, allow_large: bool = False) -> dict[str, Any]:
    """Propagate a scalar field with HCIPy. Give distance_mm for free space or focal_length_mm for a Fourier lens.

    Choose an unclipped monitor before the aperture. width_mm sets the square grid side.
    Use diameter_mm or slit_mm [width, height] for a hard stop and radius_mm for encircled energy.
    Set mfd_um to project onto a centred Gaussian fibre mode of this diameter in micrometres.
    Returns irradiance cuts through the optical axis. The virtual lens does not change the bench.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from ..view.shared.irradiance import diffraction_image

    return diffraction_image(_traceable(scene_yaml, scene_path, None, allow_large), detector, source=source, width_mm=width_mm,
                             focal_length_mm=focal_length_mm, distance_mm=distance_mm, samples=samples, padding=padding,
                             diameter_mm=diameter_mm, slit_mm=slit_mm, radius_mm=radius_mm, png_path=png_path,
                             mfd_um=mfd_um)


@_tool
def detector_irradiance(detector: str, scene_yaml: str | None = None, scene_path: str | None = None,
                        bins: tuple[int, int] | None = None, size_mm: tuple[float, float] | None = None,
                        center_mm: tuple[float, float] | None = None, source: str | None = None,
                        wavelength_nm: float | None = None, direction: str = "both", rays: int | None = None,
                        pixel_roi: tuple[int, int, int, int] | None = None,
                        blocking: bool = True, png_path: str | None = None, allow_large: bool = False,
                        batch_size: int = 65536, sequential: bool = False) -> dict[str, Any]:
    """Bin geometric ray power per square mm on a detector or monitor. No diffraction, fringes or ghosts.

    Set sequential=true for a fixed lens prescription and use its image plane as detector.
    bins is [columns, rows], size_mm is [width, height] (default full aperture), center_mm is local [x, y].
    Alternatively give pixel_roi [left, bottom, columns, rows] from zero on a rectangular camera with pixel_um.
    Rows start at the bottom. Use direction forward, backward or both within the monitor's recorded crossings.
    Start with a small grid. The full array is returned even when writing a new PNG file.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from ..view.shared.irradiance import detector_image

    if sequential:
        from ..sequential.design import PreparedPrescription

        scene: Scene | PreparedPrescription = PreparedPrescription(
            _prescription(scene_yaml, scene_path), rays=200 if rays is None else rays)
    else:
        scene = _traceable(scene_yaml, scene_path, rays, allow_large)
    return detector_image(scene, detector, bins=bins, pixel_roi=pixel_roi, size_mm=size_mm, center_mm=center_mm, source=source,
                          wavelength_nm=wavelength_nm, direction=direction, blocking=blocking, png_path=png_path,
                          batch_size=batch_size)


@_tool
def beam_profile(detector: str, scene_yaml: str | None = None, scene_path: str | None = None, source: str | None = None,
                 png_path: str | None = None, direction: str = "both", rays: int | None = None,
                 allow_large: bool = False, blocking: bool = True, field_quality: str = "full",
                 batch_size: int | None = None, memory_mb: int | None = None,
                 ctx: Context | None = None) -> dict[str, Any]:
    """The traced field at one detector or monitor, for a `gaussian` source (or a collimated one with diffraction: true).

    `wave` gives, per principal axis of the beam (the detector plane's x and y, or `axes_deg` from its x where the
    beam is turned from them), the 4-sigma beam diameter there, the waist diameter, where the waist is along the
    detector axis (`waist_shift_mm`, positive along that axis even for a backward beam), the Rayleigh range
    and M^2 (ISO 11146). On a fibre face (`fiber` or `mode_field_diameter`) it gives the coupling into its mode.
    field_quality="fast" defers the beam fit. "progressive" sends this provisional JSON to progress
    subscribers before returning the full result (default). PNGs always use full measurements.
    Give `source` when several sources contribute positive ray power, including sources without a traced field.
    Where paths interfere, `power` is the selected port power and `ray_power` is the sum before interference.
    If the field exceeds the beamlet or path limits, `power` is null, `ray_power` gives the ray sum and
    `wave.skipped` explains why. A PNG request then fails.
    On a two-way monitor use direction forward or backward to isolate a beam before tracing its field.
    png_path also writes an image: the intensity on the detector with the fibre mode, the beam through its waist,
    and its profiles. rays overrides the ray count of every source; blocking=False lets light pass
    through mounts, posts and other hardware. Give the scene as YAML text or as a file path,
    not both.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from ..view.shared.render import beam_hits, beam_report, png_target, render_beam, trace_beam

    check_field_quality(field_quality)
    scene = _traceable(scene_yaml, scene_path, rays, allow_large).with_direction(detector, direction)
    target = None
    if png_path is not None:
        if Path(png_path).suffix != ".png":
            raise SceneError(f"'png_path' must end in .png, got {png_path!r}")
        target = png_target(_user_path(png_path), _user_path(scene_path) if scene_path else None)
    result = trace_beam(scene, batch_size, memory_mb, block=blocking)
    hits = beam_hits(scene, result, detector, source)
    out = beam_report(hits, result, detector, source, field_quality=field_quality, on_preview=_preview(ctx))
    if target is not None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SceneError(f"cannot create the PNG directory for '{target}': {exc}") from None
        out["png"] = str(render_beam(scene, hits, detector, target, report=out, result=result).resolve())
    return out


@_tool
def optimize_scene(scene_yaml: str | None = None, scene_path: str | None = None, output_path: str | None = None,
                   max_iterations: int = 40, vendor_bodies: bool = False, allow_large: bool = False,
                   installed: bool = False, collisions: str = "skipped", search_report: bool = False) -> dict[str, Any]:
    """Solve a scene's `optimize` block within the declared variable ranges.

    Set collisions="primitives" or "cad" to check the solved layout. The default skips final overlap checks.
    Use `objective` for worst-field or mean spot radius with optional one-sided `constraints`. Read
    `objective`, `objective_limiting_field` and `feasible` separately from numerical `converged`.
    Set `search_report=true` to include trial history, cumulative rays and final verification in `search`.
    For least-squares alignment give `targets` instead. See scene_guide(topic="optimize").
    Request scene_guide(topic="design") for a complete scene and a comparison with a Python callback.
    Callbacks run in the Python client only.

    Only positions and angles change; the parts stay as they are. `variables` gives how far each one moved and
    whether it stopped at a limit, `targets` each measure before and after and whether it is met. Act on
    `diagnostics`: a target not met, a variable at its limit, light lost on the way, or variables the targets cannot
    tell apart. `scene_diagnostics` is what a trace of the solved scene reports (collisions, posts, clipping).
    `scene_yaml` in the result is the solved scene: the input with only the varied numbers changed. output_path also
    writes it to a .yaml file. Give the scene as YAML text or as a file path, not both.
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from ..optimize.solver import optimize

    _require_scene_input(scene_yaml, scene_path)
    if output_path is not None and Path(output_path).suffix not in (".yaml", ".yml"):
        raise SceneError(f"'output_path' must end in .yaml or .yml, got {output_path!r}")
    if scene_path is not None:
        try:
            scene_yaml = _user_path(scene_path).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise SceneError(f"scene file not found: {scene_path}") from None
        except (OSError, UnicodeDecodeError) as e:
            raise SceneError(f"cannot read the scene file {scene_path}: {e}") from None
    assert scene_yaml is not None
    target = _user_path(output_path) if output_path is not None else None
    mode = collision_mode(collisions, vendor_bodies)
    with scene_output(target, kind="solved scene", create_parents=True) as (staged, _):
        result, solved = optimize(scene_yaml, installed=installed, max_iterations=max_iterations, use_vendor=vendor_bodies,
                                  allow_large=allow_large, collision_mode=mode, search_report=search_report)
        if mode != "cad":
            result["collision_mode"] = mode
        if staged is not None:
            staged.write_text(solved, encoding="utf-8")
    if target is not None:
        result["saved"] = str(target.resolve())
    return {**result, "scene_yaml": solved}
