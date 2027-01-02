"""Scene loading, tracing, design and analysis commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..analysis.convergence import check_convergence
from ..analysis.report import summarize
from ..engine.trace import ghost_orders, trace
from ..scene import Scene, SceneError, check_rays, load_scene, set_rays


def _load_scene(path: str, rays: int | None, allow_large: bool = False) -> Scene:
    scene = load_scene(path)
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return scene


def _cmd_thermal(args) -> dict:
    from ..tolerancing import thermal

    try:
        return thermal(args.scene)
    except (OSError, ValueError) as exc:
        raise SceneError(str(exc)) from exc


def _cmd_tolerance(args) -> dict:
    from ..tolerancing import prepare_tolerance, tolerance_report

    try:
        study = prepare_tolerance(args.scene)
        if args.search:
            result = getattr(study, args.search)(seed=args.seed, compensate=args.compensate)
        elif args.replay is not None:
            result = study.monte_carlo(1, seed=args.seed, first=args.replay, details=True, compensate=args.compensate)
        elif args.monte_carlo is not None:
            result = study.monte_carlo(args.monte_carlo, seed=args.seed, details=args.details,
                                       compensate=args.compensate)
        else:
            result = study.sensitivity(compensate=args.compensate)
        if args.report:
            text = tolerance_report(result, args.report.suffix[1:])
            with args.report.open("x", encoding="utf-8", newline="") as file:
                file.write(text)
        return result
    except (OSError, ValueError) as exc:
        raise SceneError(str(exc)) from exc


def _material_overrides(entries):
    overrides = {}
    for value in entries or ():
        name, _, model = value.partition("=")
        if not name or not model or name in overrides:
            raise SceneError("use --material NAME=MODEL once per input name")
        overrides[name] = model
    return overrides


def _cmd_convert(args) -> dict:
    from ..sequential.exchange import convert

    return convert(args.source, args.output, native=args.native, strict=args.strict,
                   aiming=args.aiming, material_overrides=_material_overrides(args.material))


def _cmd_sequential(args) -> dict:
    import yaml

    from ..scene import load_prescription
    from ..sequential.bench import to_bench
    from ..sequential.design import prescription_data, run_design

    if args.export_only and not args.bench:
        raise SceneError("--export-only needs --bench OUTPUT.yaml")
    if args.png is not None and Path(args.png).suffix.lower() != ".png":
        raise SceneError("--png needs a .png path")
    paths = [Path(value) for value in (args.optimize, args.bench, args.png) if value is not None]
    if len({p.resolve() for p in paths}) != len(paths):
        raise SceneError("choose a different path for each output")
    for path in paths:
        if path.exists() or not path.parent.is_dir():
            raise SceneError(f"'{path}' already exists or its directory is missing, choose a new writable path")
    configurations = None
    if args.configurations:
        from ..scene.yaml_input import load_yaml

        if args.bench:
            raise SceneError("a configuration set cannot be exported as one bench")
        try:
            configurations = load_yaml(Path(args.configurations).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise SceneError(f"cannot read configurations: {exc}") from None
        if not configurations:
            raise SceneError("expected a nonempty configuration mapping")
    imported = load_prescription(args.scene, aiming=args.aiming if Path(args.scene).suffix.lower() == ".json" else None,
                                 material_overrides=_material_overrides(args.material))
    spec, report = run_design(imported, optimize=args.optimize is not None,
                              imaging=args.imaging or args.png is not None, export_only=args.export_only,
                              rays=args.rays, batch_size=args.batch_size, samples=args.samples,
                              defocus_mm=args.defocus_mm, weights=args.weights, field_deg=args.field_deg,
                              fields_deg=args.trace_field_deg, geometry_only=args.geometry_only, strategy=args.strategy,
                              focus_gap_mm=args.focus_gap_mm, configurations=configurations, aiming=args.aiming,
                              draft_rays=args.draft_rays)
    outputs = {}
    if args.optimize:
        outputs["optimize"] = yaml.safe_dump(prescription_data(spec), sort_keys=False).encode()
    if args.bench:
        outputs["bench"] = yaml.safe_dump(to_bench(spec), sort_keys=False).encode()
    if args.png:
        from ..sequential.imaging import image_png

        outputs["png"] = image_png(report["imaging"])
    for key, content in outputs.items():
        path = Path(getattr(args, key))
        try:
            with path.open("xb") as stream:
                stream.write(content)
        except OSError as exc:
            raise SceneError(f"could not write '{path}': {exc}") from None
        report[key] = str(path)
    return report


def _preview(report: dict) -> None:
    print(json.dumps(report), file=sys.stderr, flush=True)


def _cmd_stream(args) -> dict:
    """Write one complete set of geometric detector columns per launch range."""
    from ..engine.stream import trace_batches

    scene = _load_scene(args.scene, args.rays, args.allow_large)
    batches = trace_batches(scene, batch_size=args.batch_size, max_rays=args.max_rays, block=not args.no_blocking,
                            ghost_order=ghost_orders(scene) if args.ghosts is None else args.ghosts)
    target = Path(args.output)
    count = hits = ghosts = 0

    def columns(groups):
        return {name: {key: ({"real": a.real.tolist(), "imag": a.imag.tolist()}
                              if a.dtype.kind == "c" else a.tolist()) for key, a in rows.items()}
                for name, rows in groups.items()}

    incomplete = False
    try:
        with target.open("x", encoding="utf-8") as output:
            incomplete = True
            for batch in batches:
                result = batch.result
                row = {"first": batch.first, "stop": batch.stop, "detector_hits": columns(result.detector_hits),
                       "ghost_hits": columns(result.ghost_hits), "diagnostics": result.notes}
                output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
                hits += sum(len(h["ray"]) for h in result.detector_hits.values())
                ghosts += sum(len(h["ray"]) for h in result.ghost_hits.values())
        incomplete = False
    except (OSError, ValueError) as exc:
        raise SceneError(f"cannot stream to '{target}': {exc}") from None
    finally:
        if incomplete:
            target.unlink(missing_ok=True)
    return {"output": str(target), "batches": count, "hits": hits, "ghost_hits": ghosts}


def _cmd_trace(args) -> dict:
    if args.png or args.irradiance:
        from ..view.shared.render import png_target, render_irradiance, render_png

    scene = _load_scene(args.scene, args.rays, args.allow_large)
    png = png_target(args.png, args.scene, args.irradiance[1] if args.irradiance else None) if args.png else None
    if args.max_bounces < 0:
        raise SceneError(f"--max-bounces must be 0 or more (the surfaces a ray may meet after its launch), not "
                         f"{args.max_bounces}")
    ghosts = ghost_orders(scene) if args.ghosts is None else args.ghosts
    # Every ray's segments only for the drawing; the report reads a few of them (trace's record_segments="report").
    result = trace(scene, device=args.device, dtype=args.dtype, max_bounces=args.max_bounces, block=not args.no_blocking,
                   ghost_order=ghosts, min_child_power=args.min_child_power,
                   record_segments=True if args.png else "report", record_power="summary" if args.power_balance else False)
    report = summarize(scene, result, use_vendor=args.vendor_bodies, collisions=args.collision_mode,
                       field_quality=args.field_quality, on_preview=_preview)
    if args.irradiance:
        from ..analysis.irradiance import sensor_irradiance

        detector, path = args.irradiance
        image = sensor_irradiance(scene, result, detector)
        report["detectors"][detector]["irradiance"] = {
            **image.summary(), "png": str(render_irradiance(image, path))}
    if png:
        report["png"] = str(render_png(scene, result, png))
    return report


def _cmd_converge(args) -> dict:
    return check_convergence(load_scene(args.scene), args.detector, args.measure, rays=args.rays,
                             max_rays=args.max_rays, atol=args.atol, allow_large=args.allow_large)


def _cmd_extinction(args) -> dict:
    from ..analysis.extinction import extinction

    return extinction(_load_scene(args.scene, args.rays, args.allow_large), args.source, args.analyzer,
                      args.monitor, args.detector, width_mm=args.width_mm, samples=args.samples,
                      refine=args.refine, allow_large=args.allow_large)


def _cmd_fiber_scan(args) -> dict:
    from ..analysis.axisymmetric import fiber_scan

    return fiber_scan(_load_scene(args.scene, args.rays, args.allow_large), args.detector, args.source, args.offsets_mm)


def _cmd_physical(args) -> dict:
    from ..view.shared.irradiance import physical_image

    widths = {}
    for entry in args.plane_width_mm:
        name, _, width = entry.rpartition("=")
        if not name or name in widths:
            raise SceneError("--plane-width-mm needs a unique ELEMENT=WIDTH for each plane")
        try:
            widths[name] = float(width)
        except ValueError:
            raise SceneError(f"Invalid plane width for '{name}'") from None
    return physical_image(_load_scene(args.scene, None, args.allow_large), args.detector, source=args.source,
                          width_mm=args.width_mm, samples=args.samples, padding=args.padding, png_path=args.png,
                          solver=args.solver, output_width_mm=args.output_width_mm, plane_widths_mm=widths or None,
                          tolerance=args.tolerance, max_samples=args.max_samples)


def _cmd_diffraction(args) -> dict:
    from ..view.shared.irradiance import diffraction_image

    return diffraction_image(_load_scene(args.scene, None, args.allow_large), args.detector, source=args.source, width_mm=args.width_mm,
                             focal_length_mm=args.focal_length_mm, distance_mm=args.distance_mm,
                             samples=args.samples, padding=args.padding,
                             diameter_mm=args.diameter_mm, slit_mm=args.slit_mm, radius_mm=args.radius_mm,
                             png_path=args.png, mfd_um=args.mfd_um)


def _cmd_irradiance(args) -> dict:
    from ..view.shared.irradiance import detector_image

    if args.sequential:
        from ..scene import load_prescription
        from ..sequential.design import PreparedPrescription

        scene: Scene | PreparedPrescription = PreparedPrescription(
            load_prescription(args.scene), rays=200 if args.rays is None else args.rays)
    else:
        scene = _load_scene(args.scene, args.rays, args.allow_large)
    return detector_image(scene, args.detector, bins=args.bins, pixel_roi=args.pixel_roi,
                          size_mm=args.size_mm, center_mm=args.center_mm, source=args.source,
                          wavelength_nm=args.wavelength_nm, direction=args.direction, png_path=args.png, batch_size=args.batch_size,
                          blocking=not args.no_blocking)


def _cmd_beam(args) -> dict:
    from ..view.shared.render import beam_hits, beam_report, png_target, render_beam, trace_beam

    scene = _load_scene(args.scene, args.rays, args.allow_large).with_direction(args.detector, args.direction)
    png = png_target(args.png, args.scene) if args.png else None
    result = trace_beam(scene, args.batch_size, args.memory_mb, block=not args.no_blocking, device=args.device)
    hits = beam_hits(scene, result, args.detector, args.source)
    out = beam_report(hits, result, args.detector, args.source, field_quality=args.field_quality, on_preview=_preview)
    if png:
        out["png"] = str(render_beam(scene, hits, args.detector, png, report=out, result=result))
    return out


def _cmd_optimize(args) -> dict:
    from ..optimize.solver import optimize
    from ..scene.output import scene_output
    from ..view.shared.render import png_target

    try:
        text = Path(args.scene).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SceneError(f"scene file not found: {args.scene}") from None
    except (OSError, UnicodeDecodeError) as e:
        raise SceneError(f"cannot read the scene file {args.scene}: {e}") from None
    png = png_target(args.png, args.scene, args.output) if args.png else None
    output = Path(args.output) if args.output is not None else None
    with scene_output(output, kind="solved scene", png=png) as (staged, image):
        result, solved = optimize(text, installed=args.installed, max_iterations=args.max_iterations, png=str(image) if image else None,
                                  use_vendor=args.vendor_bodies, allow_large=args.allow_large,
                                  collision_mode=args.collision_mode, strategy=args.strategy,
                                  starts=args.starts, ray_stages=tuple(args.ray_stages),
                                  search_report=args.search_report)
        if args.collision_mode != "cad":
            result["collision_mode"] = args.collision_mode
        if staged is not None:
            staged.write_text(solved, encoding="utf-8")
            result["solved_scene"] = args.output
    if png:
        result["png"] = str(png)
    return result
