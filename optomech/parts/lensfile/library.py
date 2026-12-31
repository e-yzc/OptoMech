"""Review local prescription libraries without installing or overwriting parts."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from .. import catalog
from .lenses import elements, read_lens_file
from .record import _draft, record_yaml


def scan_library(directory: str | Path, vendor: str | None = None) -> dict:
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise catalog.CatalogError(f"expected a lens library directory: {root}")
    installed = {r["part_number"].casefold() for r in catalog.list_parts()}
    rows: list[dict] = []
    names: Counter[str] = Counter()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".zmx", ".zar", ".seq", ".len"} or path.is_symlink() or not path.is_file():
            continue
        source = {"path": path.relative_to(root).as_posix()}
        try:
            source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            lens = read_lens_file(path)
            source["format"] = lens.format
            groups = elements(lens)
            if not groups:
                raise catalog.CatalogError("no refractive lens elements")
        except (ValueError, OSError, ArithmeticError) as exc:
            rows.append({**source, "status": "rejected", "reason": str(exc)})
            continue
        for i, group in enumerate(groups, 1):
            row: dict = dict(source, element=i, surfaces=group.label)
            try:
                record, report = _draft(lens, None, vendor, i, False)
            except (ValueError, OSError, ArithmeticError) as exc:
                rows.append({**row, "status": "rejected", "reason": str(exc)})
                continue
            name = record["part_number"]
            names[name.casefold()] += 1
            rows.append({**row, "part_number": name, "yaml": record_yaml(record),
                         "warnings": report["warnings"], "not_mapped": report["not_mapped"]})
    for row in rows:
        if "part_number" not in row:
            continue
        key = row["part_number"].casefold()
        if key in installed:
            row["warnings"].append("part number already in catalog")
        if names[key] > 1:
            row["warnings"].append("part number repeated in library")
        row["status"] = "review" if row["warnings"] or row["not_mapped"] else "draft"
    return {"counts": dict(Counter(r["status"] for r in rows)), "entries": rows}
