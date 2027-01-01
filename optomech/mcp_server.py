"""MCP server: the engine as tools an agent can call.

Most tools are a thin wrapper around a command of the command line and return the same JSON; `check_scene`,
`get_part` and `save_scene` exist only here. A scene comes either as YAML text (`scene_yaml`) or as a file on this machine
(`scene_path`). Mistakes in a scene come back as errors that say what to change.
"""

from __future__ import annotations

import threading
from typing import Any

import yaml

from . import mechanics
from .mcp_analysis import beam_profile as beam_profile
from .mcp_analysis import check_convergence as check_convergence
from .mcp_analysis import detector_irradiance as detector_irradiance
from .mcp_analysis import fiber_scan as fiber_scan
from .mcp_analysis import optimize_scene as optimize_scene
from .mcp_analysis import physical_optics as physical_optics
from .mcp_analysis import pupil_diffraction as pupil_diffraction
from .mcp_analysis import trace_scene as trace_scene
from .mcp_runtime import _GUIDE, _GUIDE_TOPICS, _guide_text, _prescription, _scene, _tool, _user_path, _viewers, server
from .mcp_runtime import INSTRUCTIONS as INSTRUCTIONS
from .parts import catalog, vendor
from .scene import (
    SceneError,
    check_rays,
    load_scene,
)
from .scene.output import scene_output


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
