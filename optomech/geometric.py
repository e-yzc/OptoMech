"""The native geometric report, shared by the wheel and the standalone command."""

from __future__ import annotations

import json
from pathlib import Path


def _part_json(record: dict) -> str:
    from .parts import catalog

    if record["kind"] in {"post", "mount", "post_holder", "base", "breadboard", "adapter"}:
        from .parts.interfaces import with_threads

        record = with_threads(record)
    if record["kind"] == "beamsplitter":
        if model_data := catalog._splitter_substrate(record):
            record = dict(record, substrate_model=model_data)
    if record["kind"] == "fiber":
        from .parts.fiber import MARCUSE_TERMS, V_CUTOFF, fit

        model = fit(record)
        record = dict(record, mode_fit={"scale_mm": model.core_radius_um * 1e-3,
                                        "v_nm": V_CUTOFF * model.cutoff_nm,
                                        "terms": [list(term) for term in MARCUSE_TERMS]})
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


def _run(path: str | Path, hits: bool, ghosts: int | None, no_field: bool) -> str:
    from ._native import native, workers

    if ghosts is not None and (type(ghosts) is not int or not 0 <= ghosts <= 8):
        raise ValueError("ghosts must be an integer from 0 to 8")
    return native.geometric_report(Path(path).read_text(encoding="utf-8-sig"), _part, _material, hits, workers(),
                                   ghosts, no_field)


def geometric_trace(path: str | Path, *, hits: bool = False, ghosts: int | None = None, no_field: bool = False) -> dict:
    """Trace rays, polarization and beamlet fields without CAD. Unsupported features raise ValueError."""
    return json.loads(_run(path, hits, ghosts, no_field))


def geometric_image(path: str | Path, detector: str, *options: str) -> dict:
    """Stream a scalar point or collimated source scene using the native irradiance command options."""
    from ._native import native, workers

    return json.loads(native.geometric_image(Path(path).read_text(encoding="utf-8-sig"), _part,
                                             _material, detector, options, workers()))


def main(args: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="optomech detectors", description=geometric_trace.__doc__)
    parser.add_argument("scene")
    parser.add_argument("--ghosts", type=int, help="Override fresnel.ghost_order (0 to 8).")
    parser.add_argument("--no-field", action="store_true", help="Trace wave sources as rays without detector fields.")
    parser.add_argument("--hits", action="store_true", help="Include detector coordinates and optical path per ray.")
    options = parser.parse_args(args)
    try:
        print(_run(options.scene, options.hits, options.ghosts, options.no_field))
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    return 0
