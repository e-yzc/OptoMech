"""Hardware, catalog and vendor commands."""

from __future__ import annotations

import sys

from ..parts import catalog
from ..scene import SceneError, load_scene


def _cmd_mounts(args) -> dict:
    from ..mechanics.selection import suggest_mounts

    return suggest_mounts(load_scene(args.scene), args.names or None, vendor=args.vendor)


def _cmd_bom(args) -> dict:
    from ..mechanics import parts_list

    return parts_list(load_scene(args.scene))


def _cmd_step(args) -> dict:
    from ..mechanics.cad import export_step

    return export_step(load_scene(args.scene), args.output, table_holes=not args.no_holes, use_vendor=not args.no_vendor)


def _cmd_fetch(args) -> dict:
    from ..parts.vendor import cache_dir, fetch

    parts = list(args.parts)
    if args.scene:
        from ..mechanics import parts_list

        parts += [item["part_number"] for item in parts_list(load_scene(args.scene))["items"]]
    if not parts:
        raise SceneError("name the parts to fetch, or pass --scene FILE to fetch the parts that scene uses")
    local = None
    if args.from_file:
        if len(parts) != 1 or args.scene:
            raise SceneError("--from takes the STEP file of one part: optomech fetch PART --from FILE")
        local, parts = {parts[0]: args.from_file}, []
    files = fetch(parts, force=args.force, delay_s=args.delay, local=local,
                  progress=lambda m: print(m, file=sys.stderr, flush=True))
    return {"cache": str(cache_dir()), "files": files}


def _cmd_audit(args) -> dict:
    from ..parts.audit import audit

    return audit(args.parts or None, record=args.record)


def _cmd_lens_audit(args) -> dict:
    from ..parts.lensfile import lens_audit

    return lens_audit(args.part, args.file, element=args.element)


def _cmd_lens_library(args) -> dict:
    from ..parts.lensfile.library import scan_library

    return scan_library(args.directory, args.vendor)


def _cmd_lens_import(args) -> dict:
    from ..parts.lensfile import import_lens

    return import_lens(args.file, output=args.output, part_number=args.part_number, vendor=args.vendor,
                       element=args.element, reverse=args.reverse, force=args.force)


def _cmd_catalog(args) -> None:
    from ..parts.audit import serve

    serve(port=args.port)


def _cmd_mcp(args) -> None:
    from ..mcp.server import run

    run()


def _cmd_generic(args) -> dict:
    from ..parts import generic

    if args.write:
        return generic.write()
    stale = generic.stale()
    if stale:
        raise catalog.CatalogError(f"{len(stale)} records in catalog/generic are not what the generator gives "
                                   f"({', '.join(stale[:8])}{', ...' if len(stale) > 8 else ''}); "
                                   "run: optomech generic --write")
    return {"directory": str(generic.DIRECTORY), "seed": generic.SEED, "parts": len(generic.records()), "stale": []}


def _cmd_dimensions(args) -> dict:
    from ..parts.audit import audit_catalog_dimensions

    return audit_catalog_dimensions(args.parts or None, tolerance_mm=args.tolerance_mm)


def _cmd_parts(args) -> dict:
    from ..parts.audit import listing_row

    names = catalog.vendors()
    if args.vendor is not None and args.vendor.lower() not in {v.lower() for v in names}:
        raise catalog.CatalogError(f"unknown vendor '{args.vendor}'. Vendors in the catalog: {', '.join(names)}")
    return {"parts": [listing_row(p) for p in catalog.list_parts(vendor=args.vendor)]}
