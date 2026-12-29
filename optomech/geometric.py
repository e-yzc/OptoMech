"""The native geometric report, shared by the wheel and the standalone command."""

from __future__ import annotations

import json
from pathlib import Path


def _part_json(record: dict) -> str:
    from .parts import catalog

    # Use the snapshot's lossless encoding, with planar radii in the scene spelling.
    text = catalog._json(catalog._encode(record)).decode()
    return text.replace('{"$float":"inf"}', '".inf"').replace('{"$float":"-inf"}', '"-.inf"')


def _part(name: str) -> str:
    from .parts import catalog

    return _part_json(catalog.load_part(name))


def _material(name: str) -> str:
    from .parts import materials

    try:
        m = materials.record(name)
    except KeyError as exc:
        raise ValueError(str(exc)) from None
    if m is None:
        return ""
    return json.dumps({"formula": m.formula, "coefficients": m.coefficients, "range_um": m.range_um}, allow_nan=False)


def _run(path: str | Path, hits: bool) -> str:
    from ._native import native, workers

    return native.geometric_report(Path(path).read_text(encoding="utf-8-sig"), _part, _material, hits, workers())


def geometric_trace(path: str | Path, *, hits: bool = False) -> dict:
    """Trace native geometric scenes. Unsupported features raise ValueError. No CAD or wave calculations."""
    return json.loads(_run(path, hits))


def main(args: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="optomech geometric", description=geometric_trace.__doc__)
    parser.add_argument("scene")
    parser.add_argument("--hits", action="store_true", help="Include detector coordinates and optical path per ray.")
    options = parser.parse_args(args)
    try:
        print(_run(options.scene, options.hits))
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    return 0
