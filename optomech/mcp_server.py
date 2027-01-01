"""MCP server: the engine as tools an agent can call.

Most tools are a thin wrapper around a command of the command line and return the same JSON; `check_scene`,
`get_part` and `save_scene` exist only here. A scene comes either as YAML text (`scene_yaml`) or as a file on this machine
(`scene_path`). Mistakes in a scene come back as errors that say what to change.
"""

from __future__ import annotations

import functools
import json
import threading
from pathlib import Path
from typing import Any

import yaml
from anyio import from_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import mechanics
from .analysis.field_quality import Preview, check_field_quality
from .analysis.report import collision_mode, summarize
from .engine.trace import ghost_orders, trace
from .parts import catalog, vendor
from .scene import (
    CAD_MISSING,
    CAD_MODULES,
    GHOST_ORDER_MAX,
    Scene,
    SceneError,
    check_rays,
    load_scene,
    scene_from_dict,
    set_rays,
)
from .scene.output import scene_output
from .scene.yaml_input import load_yaml

_GUIDE = Path(__file__).parent / "scene" / "SCENE.md"
# The guide's topics, after SCENE.md and in this order (SCENE.md, "The rest of the guide").
_GUIDE_TOPICS = ("materials", "prisms", "gratings", "acousto_optics", "polarization", "report", "sequential", "diffraction", "imaging",
                 "optimize", "aiming", "design", "folded", "notes")


def _guide_text() -> str:
    """The whole scene guide: SCENE.md, then each topic file of scene/guide/."""
    parts = [_GUIDE] + [_GUIDE.parent / "guide" / f"{name}.md" for name in _GUIDE_TOPICS]
    return "\n".join(p.read_text(encoding="utf-8") for p in parts)

INSTRUCTIONS = """\
OptoMech designs, simulates and optimizes free-space optical systems. Use trace_scene for non-sequential
3D ray tracing, Gaussian beams and polarization, including clipping by Thorlabs mounting hardware.
Use sequential_design to trace, optimize or image a prescription and export a bench scene.

How to work:
1. Read `scene_guide` for the scene format. Request a topic for details.
2. Find parts with `list_parts`. Follow next_offset until null, then use `get_part` for full details.
   Use real catalog parts for builds. Generic parts are generated and cannot be ordered.
3. Trace the YAML with `trace_scene`. Review diagnostics, including numerical limits. Verify optical targets
   at the detectors, using wave.port_power for interference and the requested fibre coupling model.
   Use `optimize_scene` for alignment and trace the solved scene again.
4. Check mechanical readiness separately. Review collisions and mechanics.collision_bodies.mode,
   mechanics.unmounted, assemblies and cages. Choose real holders for placeholders and account for sources.
   An empty diagnostics list alone cannot establish buildability. Report unresolved items explicitly.
5. Inspect `parts_list` for not_in_catalog, not_orderable, unpriced and assumptions before proposing a build.
   A priced_subtotal_usd can exclude required parts. A null total_cost_usd means the cost is unknown.
   `export_step` creates a CAD assembly and `view_scene` opens the live viewer.

For multi-field focus, request scene_guide(topic="design") for runnable native YAML and custom Python
examples. Use optimize_scene with targets for alignment or an objective and constraints for worst-field
blur. Check valid, feasible and converged separately. See scene_guide(topic="optimize") for the measures.
For a moving mirror and fixed pupil samples, request scene_guide(topic="aiming"). A ray can miss a
monitor and still reach the camera. Require coverage at each necessary plane. For exact ordered paths,
field and pupil IDs, repeated evaluations and custom objectives use the Python API in the design topic.
For shared variables across flex or tolerance cases, request scene_guide(topic="folded") for a runnable
Python PreparedDesignGroup example with pupil sampling, signed margins and physical sensor checks.
MCP accepts declarative scenes and does not execute Python callbacks.

Positions are where the optics are, not where the posts are: the engine places the mount stack and tells you if it does not fit.
Lens faces lose their Fresnel reflection (coated parts their coating's residual). To follow that reflected
light for up to two reflections, call `trace_scene` with `ghosts=2`. Each detector reports this light
separately under `ghosts`. The optimizer and other measurements ignore it.
Polarization is traced where the scene asks for it: give a source a `polarization` (`{linear_deg: 0}`,
`{circular: right}`, `{jones: [...]}`, or `unpolarized`), or use a `polarizer`, `waveplate`, `faraday_rotator` or a
beamsplitter with `polarizing: true`, or a mirror, beamsplitter or filter coated for s and p apart (`reflectance:
{s: ..., p: ...}`, `sp_phase_deg`) (see `scene_guide`, Polarization). Then each ray carries its Jones field: lens
faces pass s and p by their own Fresnel coefficients, total internal reflection gives its true phase, polarizers,
waveplates, Faraday rotators (not reciprocal: a double pass turns twice) and polarizing cubes act on it, and an
unpolarized source is traced as two incoherent copies. Each detector then has a `polarization` block (Stokes over
S0, degree of polarization, angle, ellipticity), which the optimizer can target (`stokes_s1`, `stokes_s2`,
`stokes_s3`, `dop`, `pol_angle_deg`) while it varies a `transmission_axis_deg`, `fast_axis_deg` or `rotation_deg`.
A scene without any of these is traced as unpolarized light (each face passes the mean of s and p): say so when a
result depends on polarization, or turn it on.
Ray spot sizes are geometric: a spot far below the diffraction limit means "diffraction limited", not that size.
For a laser or a single-mode fibre, use a `gaussian` source: its field is traced, so each detector's `wave` block gives
the estimated beam size, waist and M^2, a fibre face (`fiber: PART`, a catalog fibre, or `mode_field_diameter`) gives the coupling, and `beam_profile` draws it.
"""

server = MCPServer("optomech", instructions=INSTRUCTIONS)
_viewers: dict[int, tuple[str, bool]] = {}


def _tool(fn):
    """Register a tool. A mistake the caller can fix (a bad scene, an unknown part) is passed on with its
    message; the SDK hides the text of any other exception as a crash."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (SceneError, catalog.CatalogError, RuntimeError) as e:
            raise ToolError(str(e)) from None
        except ModuleNotFoundError as e:
            if e.name not in CAD_MODULES:
                raise
            raise ToolError(CAD_MISSING) from None

    return server.tool()(run)


def _user_path(value: str) -> Path:
    """Resolve home-directory notation consistently for tool inputs and outputs."""
    return Path(value).expanduser()


def _require_scene_input(scene_yaml: str | None, scene_path: str | None) -> None:
    if (scene_yaml is None) == (scene_path is None):
        raise SceneError("give exactly one of 'scene_yaml' (the scene as YAML text) or 'scene_path' (a scene file)")


def _scene(scene_yaml: str | None, scene_path: str | None) -> Scene:
    _require_scene_input(scene_yaml, scene_path)
    if scene_path is not None:
        return load_scene(_user_path(scene_path))
    assert scene_yaml is not None
    try:
        return scene_from_dict(load_yaml(scene_yaml))
    except yaml.YAMLError as e:
        raise SceneError(f"scene_yaml is not valid YAML: {e}") from None


def _traceable(scene_yaml: str | None, scene_path: str | None, rays: int | None, allow_large: bool) -> Scene:
    """The scene, with `rays` given to every source, refused where its rays would take too much memory to trace
    (check_rays) unless allow_large."""
    scene = _scene(scene_yaml, scene_path)
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return scene


def _specs(record: dict) -> dict[str, Any]:
    """The numbers of a record, flattened, without where its CAD file lives."""
    out = {**record.get("nominal", {}), **record.get("optical", {}), **record["mechanical"]}
    out.pop("step", None)
    return {k: ("inf" if isinstance(v, float) and v == float("inf") else v) for k, v in out.items()}


@server.resource("optomech://scene-guide", name="scene-guide", mime_type="text/markdown",
                 description="The scene file format and its conventions.")
def scene_guide_resource() -> str:
    return _guide_text()


@_tool
def scene_guide(topic: str = "scene") -> str:
    """Read the core scene format (scene). Request design for runnable native and custom optimization
    examples, RayBundle, named hits, path checks and batch evaluation. Request folded for multi-configuration
    optimization with a moving source and shared placements. Request optimize for targets,
    objectives and constraints, or aiming for pupil aiming, oriented boxes and convex STEP supports. Other topics are
    materials (names and wavelength limits), prisms, gratings, acousto_optics, polarization, report, sequential, diffraction, imaging and notes.
    Use all for the entire guide."""
    if topic == "scene":
        return _GUIDE.read_text(encoding="utf-8")
    if topic == "all":
        return _guide_text()
    if topic not in _GUIDE_TOPICS:
        raise SceneError(f"unknown guide topic {topic!r}. Choose scene, {', '.join(_GUIDE_TOPICS)} or all.")
    return (_GUIDE.parent / "guide" / f"{topic}.md").read_text(encoding="utf-8")


@_tool
def audit_dimensions(part_numbers: list[str] | None = None, tolerance_mm: float = 0.05) -> dict[str, Any]:
    """Compare catalog dimensions with recorded STEP measurements offline. Omit part_numbers for all parts."""
    from .parts.audit import audit_catalog_dimensions

    return audit_catalog_dimensions(part_numbers, tolerance_mm=tolerance_mm)


@_tool
def list_parts(kind: str | None = None, vendor: str | None = None, search: str = "",
               offset: int = 0, limit: int = 20) -> dict[str, Any]:
    """List catalog parts with their key numbers. Search matches part numbers or descriptions, ignoring case.
    Returns total matches and up to limit records (1 to 100). Pass next_offset as offset until it is null.

    kind narrows the list: lens, mirror, beamsplitter, filter, grating, prism, polarizer, waveplate, faraday_rotator,
    aom, phase_plate, block, fiber, detector, mount, adapter, post, post_holder, base, breadboard.
    vendor narrows it too: Thorlabs, Edmund Optics or Generic (generated parts for free
    exploration: priced, traceable and mountable like any other, but not sold by anyone; 'orderable' is false for them).
    Use real parts for a setup someone will build. Lengths are in mm. For a lens, efl and bfl are the focal lengths
    at wavelength_nm.
    """
    kinds = sorted({p["kind"] for p in catalog.list_parts()})
    if kind is not None and kind not in kinds:
        raise catalog.CatalogError(f"unknown kind '{kind}'. Kinds in the catalog: {', '.join(kinds)}")
    if vendor is not None and vendor.lower() not in {v.lower() for v in catalog.vendors()}:
        raise catalog.CatalogError(f"unknown vendor '{vendor}'. Vendors in the catalog: {', '.join(catalog.vendors())}")
    from .parts.audit import listing_row

    if offset < 0 or not 1 <= limit <= 100:
        raise SceneError("list_parts needs offset >= 0 and limit between 1 and 100")
    query = search.strip().casefold()
    matches = [p for p in catalog.list_parts(kind, vendor)
               if query in p["part_number"].casefold() or query in p["description"].casefold()]
    end = offset + limit
    return {"total": len(matches), "next_offset": end if end < len(matches) else None,
            "parts": [{**listing_row(p), "specs": _specs(p)} for p in matches[offset:end]]}


@_tool
def get_part(part_number: str) -> dict[str, Any]:
    """One part's full record: every dimension, where it was checked, and whether its vendor CAD body is on this machine."""
    from .parts.audit import checks

    record = catalog.load_part(part_number)
    return {"part_number": record["part_number"], "vendor": record["vendor"], "kind": record["kind"],
            "description": record["description"], "specs": _specs(record),
            **checks(record),
            "orderable": not record["source"].get("synthetic", False),
            "source": {k: str(v) for k, v in record["source"].items()},
            "vendor_body_cached": vendor.has_body(record)}


@_tool
def check_scene(scene_yaml: str | None = None, scene_path: str | None = None) -> dict[str, Any]:
    """Check that a scene is well formed without tracing it. Returns what it contains, or an error that says what to change.
    Give the scene as YAML text or as a file path, not both."""
    scene = _scene(scene_yaml, scene_path)
    return {"ok": True, "name": scene.name, "sources": [s.name for s in scene.sources],
            "elements": [{"name": e.name, "type": e.type, "part": e.part, "mounted": e.mount is not None} for e in scene.elements],
            "table": scene.table["part"] if scene.table else None}


def _prescription(scene_yaml, scene_path, aiming=None, material_overrides=None):
    from .scene import load_prescription, prescription_from_dict

    _require_scene_input(scene_yaml, scene_path)
    if scene_path is not None:
        path = _user_path(scene_path)
        return load_prescription(path, aiming=aiming if Path(path).suffix.lower() == ".json" else None,
                                 material_overrides=material_overrides)
    if material_overrides:
        raise SceneError("material overrides require Optiland JSON input")
    try:
        return prescription_from_dict(load_yaml(scene_yaml))
    except yaml.YAMLError as exc:
        raise SceneError(f"scene_yaml is not valid YAML: {exc}") from None


@_tool
def convert_sequential(file_path: str, output_path: str, native: bool = False, strict: bool = False,
                       aiming: str | None = None, material_overrides: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert a fixed sequential system between OptoMech YAML, Zemax ZMX, CODE V SEQ and Optiland JSON.
    Use native for traceable singlet YAML. Strict rejects warnings. The output must be a new file.
    Set aiming to paraxial or iterative. For Optiland JSON map input names to models with material_overrides."""
    from .sequential.exchange import convert

    return convert(_user_path(file_path), _user_path(output_path), native=native, strict=strict,
                   aiming=aiming, material_overrides=material_overrides)


@_tool
def sequential_design(scene_yaml: str | None = None, scene_path: str | None = None, optimize: bool = False,
                      imaging: bool = False, export_only: bool = False, rays: int = 200,
                      batch_size: int = 65536, samples: int = 128, defocus_mm: list[float] | None = None,
                      weights: list[float] | None = None, field_deg: list[float] | None = None,
                      fields_deg: list[list[float]] | None = None, geometry_only: bool = False,
                      strategy: str | None = None, focus_gap_mm: list[float] | None = None,
                      configurations: dict[str, Any] | None = None, aiming: str | None = None,
                      material_overrides: dict[str, str] | None = None,
                      draft_rays: int | None = None) -> dict[str, Any]:
    """Trace a prescription in surface order. Air-spaced singlets also return bench_yaml.
    For surfaces set aiming="iterative" to aim at the physical stop. Use optimize to apply
    the prescription's surface variables, or focus_gap_mm=[lo, hi] with optimize for sensor focus alone.
    Use configurations to trace named alternatives with overrides keyed by surface number. Use export_only to skip tracing.
    With optimize, draft_rays can seed the full solve from a smaller sample.
    Optimization defaults to the active-set solver. Set strategy="projected" to clip steps to the bounds.
    The experimental strategy="trust-region" reports stop="local" for an unconfirmed local stop.
    Set optimize for a solved prescription_yaml or imaging for PSF and MTF. Give relative incident
    powers in wavelength order as weights and image plane offsets in mm as defocus_mm.
    Use geometry_only for equal-weight fixed traces without power or optical path measurements.
    field_deg=[x, y] tilts the imaged field in degrees. Use fields_deg=[[x,y], ...] for geometric tracing and optimization.
    """
    from .sequential.bench import to_bench
    from .sequential.design import prescription_data, run_design
    from .sequential.model import Prescription

    spec = _prescription(scene_yaml, scene_path, aiming, material_overrides)
    spec, report = run_design(spec, optimize=optimize, imaging=imaging, export_only=export_only,
                              rays=rays, batch_size=batch_size, samples=samples, defocus_mm=defocus_mm,
                              weights=weights, field_deg=field_deg, fields_deg=fields_deg, geometry_only=geometry_only,
                              strategy=strategy, focus_gap_mm=focus_gap_mm, configurations=configurations, aiming=aiming,
                              draft_rays=draft_rays)
    if optimize:
        report["prescription_yaml"] = yaml.safe_dump(prescription_data(spec), sort_keys=False)
    if isinstance(spec, Prescription) and configurations is None:
        report["bench_yaml"] = yaml.safe_dump(to_bench(spec), sort_keys=False)
    return report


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
    from .analysis.convergence import check_convergence as check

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
    from .analysis.axisymmetric import fiber_scan as scan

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
    from .view.irradiance import physical_image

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
    from .view.irradiance import diffraction_image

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
    from .view.irradiance import detector_image

    if sequential:
        from .sequential.design import PreparedPrescription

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
    from .view.render import beam_hits, beam_report, png_target, render_beam, trace_beam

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
    from .optimize.solver import optimize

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


@_tool
def suggest_mounts(scene_yaml: str | None = None, scene_path: str | None = None,
                   names: list[str] | None = None, vendor: str | None = None,
                   locks: dict[str, dict[str, str | None]] | None = None) -> dict[str, Any]:
    """Propose mounts, post stacks and a board without writing the scene. Omit names for all unmounted optics.
    Pin a part with locks keyed by element name then mount role. A null part excludes that role.
    Review warnings and verify clearance with solid models before building."""
    from .mechanics.selection import suggest_mounts as suggest

    return suggest(_scene(scene_yaml, scene_path), names, vendor=vendor, locks=locks)


@_tool
def parts_list(scene_yaml: str | None = None, scene_path: str | None = None) -> dict[str, Any]:
    """The parts a scene needs, with quantities and which elements use each. Optics given without a catalog part
    and generic laser boxes are listed under not_in_catalog. Check unpriced and not_orderable too.
    total_cost_usd is null for missing prices or custom items. priced_subtotal_usd sums only priced items."""
    return mechanics.parts_list(_scene(scene_yaml, scene_path))


@_tool
def save_scene(scene_yaml: str, path: str) -> dict[str, Any]:
    """Write a scene to a .yaml file on this machine, replacing a writable regular file with no other links.
    The scene is checked first and nothing is written if it is not well formed. Use this before `view_scene`
    or `export_step` with a path."""
    target = _user_path(path)
    if target.suffix not in (".yaml", ".yml"):
        raise SceneError(f"'path' must end in .yaml or .yml, got {path!r}")
    scene = _scene(scene_yaml, None)
    with scene_output(target, create_parents=True) as (staged, _):
        assert staged is not None
        staged.write_text(scene_yaml if scene_yaml.endswith("\n") else scene_yaml + "\n", encoding="utf-8")
    return {"saved": str(target.resolve()), "name": scene.name}


@_tool
def export_step(output_path: str, scene_yaml: str | None = None, scene_path: str | None = None) -> dict[str, Any]:
    """Write the setup as a STEP assembly (one named body per part) for a CAD program, and return its bodies and collisions.
    Hardware uses the vendor CAD body where it has been fetched, a simplified model otherwise. The file embeds vendor
    geometry, so it is for the user's own use."""
    from .mechanics.cad import export_step as write_step

    return write_step(_scene(scene_yaml, scene_path), _user_path(output_path))


@_tool
def view_scene(scene_path: str, port: int = 8765, allow_large: bool = False,
               field_quality: str | None = None) -> dict[str, Any]:
    """Open a live 3D page of a scene file for the person you are working with. The page redraws whenever the file
    is saved, so keep editing the same file. Returns the address to give them, with the port the page is served on
    (port=0: any free port, or the page already showing this file with the same allow_large setting).
    field_quality sets the tab's initial beam profile mode (progressive, fast or full).
    allow_large=True traces even where the rays would take more memory than a trace takes without asking (about 4 GB,
    estimated from the ray counts); without it such a scene is refused, with the estimate, and nothing is traced.
    """
    from .view import field_query
    from .view.server import serve

    query = field_query(field_quality)

    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise SceneError(f"'port' must be a whole number from 1 to 65535 (or 0 for any free port), got {port!r}")
    path = str(_user_path(scene_path).resolve())
    check_rays(load_scene(path), allow_large)  # fail now, with a clear message, if the file is missing or broken
    config = (path, allow_large)
    if port == 0:
        port = next((p for p, shown in _viewers.items() if shown == config), 0)
    if port in _viewers:
        if _viewers[port] != config:
            shown, large = _viewers[port]
            raise SceneError(f"port {port} already shows {shown} with allow_large={large}; "
                             f"pass another port or 0 for {path} with allow_large={allow_large}")
        return {"url": f"http://localhost:{port}{query}", "watching": path, "already_open": True}
    started, bound, failed = threading.Event(), list[int](), list[Exception]()

    def run():
        try:
            serve(path, port=port, on_port=bound.append, on_ready=started.set, allow_large=allow_large,
                  field_quality=field_quality)
        except Exception as e:  # noqa: BLE001 - reported to the caller below, whatever stopped the server
            failed.append(e)
        finally:
            started.set()  # set again (harmless) when serve_forever ends; first set where it never listened

    threading.Thread(target=run, daemon=True, name=f"OptoMech viewer {port}").start()
    where = f"port {port}" if port else "a free port"
    if not started.wait(30):
        raise SceneError(f"the viewer of {path} did not start listening on {where} within 30 s; "
                         "call view_scene again, or pass another port")
    if failed or not bound:
        why = f"{type(failed[0]).__name__}: {failed[0]}" if failed else "it stopped before listening"
        raise SceneError(f"could not open the viewer on {where} ({why}); pass another port, or 0 for any free one")
    _viewers[bound[0]] = config
    return {"url": f"http://localhost:{bound[0]}{query}", "watching": path, "already_open": False}


@_tool
def fetch_vendor_files(part_numbers: list[str] | None = None, scene_yaml: str | None = None, scene_path: str | None = None,
                       local_file: str | None = None) -> dict[str, Any]:
    """Download the vendor CAD files for named parts, or for the parts a scene uses, into the local cache.

    Deliberately slow: one file every 30 s, so allow about half a minute per missing file. Files already cached are
    not requested again. Only needed for exact bodies in the viewer, the STEP export and the collision check;
    everything works without them on simplified models. A download that fails is reported in that part's row
    (status, hint) and stops nothing. local_file is the path of a STEP file already on this machine, for the one
    part named in part_numbers: it is copied into the cache and nothing is downloaded.
    """
    if local_file is not None:
        if len(part_numbers or []) != 1 or scene_yaml is not None or scene_path is not None:
            raise SceneError("local_file is the STEP file of one part: name exactly that part in 'part_numbers'")
        assert part_numbers is not None
        return {"cache": str(vendor.cache_dir()), "files": vendor.fetch([], local={part_numbers[0]: str(_user_path(local_file))})}
    parts = list(part_numbers or [])
    if scene_yaml is not None or scene_path is not None:
        parts += [item["part_number"] for item in mechanics.parts_list(_scene(scene_yaml, scene_path))["items"]]
    if not parts:
        raise SceneError("name the parts to fetch in 'part_numbers', or give a scene to fetch what it uses")
    return {"cache": str(vendor.cache_dir()), "files": vendor.fetch(parts)}


@_tool
def audit_parts(part_numbers: list[str] | None = None) -> dict[str, Any]:
    """Compare catalog records with their vendor CAD bodies, dimension by dimension. Without part_numbers, every part.
    A part whose body has not been fetched reports the verdict stored in its record ('agrees (recorded DATE)') while
    the record is unchanged since, and 'no vendor body' otherwise."""
    from .parts.audit import audit

    return audit(part_numbers)


@_tool
def audit_lens_file(part_number: str, file_path: str, element: int | None = None) -> dict[str, Any]:
    """Compare a catalog lens record with the vendor's lens file on this machine: Zemax (.zmx, .zar) or CODE V (.seq).

    `checks` gives each number (radii, conics, asphere coefficients, thickness, glass, diameter) with the record's
    value, the file's, the difference and whether it is within `tolerance`; `surfaceN.sag` says whether each face has
    the same shape however its terms are split. The lens may face either way in the file: `file.orientation` says
    which way agreed. `not_mapped` lists by surface what the engine cannot represent (odd aspheres, toroids
    with terms of their own, gratings, tilts, coatings); a plain cylinder or toroid is read as one. A cemented group is held against a record of `radii`, `thicknesses`, `materials`. element picks one glass element when the file holds several.
    """
    from .parts.lensfile import lens_audit

    return lens_audit(part_number, file_path, element=element)


@_tool
def import_lens_file(file_path: str, part_number: str | None = None, vendor: str | None = None,
                     output_path: str | None = None, element: int | None = None, reverse: bool = False,
                     overwrite: bool = False) -> dict[str, Any]:
    """Turn a Zemax (.zmx, .zar) or CODE V (.seq) lens file on this machine into a draft catalog record
    for a lens not in the catalog yet.

    Returns the record, its YAML (`record_yaml`, or written to output_path), `warnings` (a glass the engine does not
    know yet, a model glass) and `not_mapped` (coatings). Refuses, naming the surface, when the lens uses something
    the engine cannot represent. reverse turns the lens around (the file's last face becomes r1). The draft is not a
    catalog part until it is placed under catalog/<vendor>/ and checked against the vendor drawing.
    """
    from .parts.lensfile import import_lens

    return import_lens(file_path, output=output_path, part_number=part_number, vendor=vendor, element=element,
                       reverse=reverse, force=overwrite)


def run() -> None:
    """Serve over stdin and stdout until the client disconnects."""
    server.run("stdio")
