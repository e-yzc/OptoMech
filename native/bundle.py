"""Compile validated production inputs into the optional standalone executable."""

import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optomech.geometric import _material, _part_json
from optomech.parts import catalog, materials
from optomech.parts.audit import _dimensions, audit_catalog_dimensions, listing_row


def emit(out, name, rows):
    print(f"static const Entry {name}[] = {{", file=out)
    for key, text in rows:
        if ')omdata"' in text or len(text.encode()) >= 16380:
            raise ValueError(f"{key}: record cannot be represented as a C++ literal")
        print(f'    {{{json.dumps(key)}, R"omdata({text})omdata"}},', file=out)
    print("};", file=out)


def listing_fingerprint(files):
    # FNV-1a over the sorted filenames and raw YAML. Matches listing_current in main.cpp.
    value = 14695981039346656037
    for name, data in sorted(files.items()):
        for byte in name.encode() + b"\0" + data + b"\0":
            value = (value ^ byte) * 1099511628211 & 0xFFFFFFFFFFFFFFFF
    return value


if __name__ == "__main__":
    files = catalog._sources()
    parts = catalog._index(catalog._parse(files))
    with Path(sys.argv[1]).open("w", encoding="utf-8") as out:
        emit(out, "parts", sorted((k, _part_json(v)) for k, v in parts.items()))
        supports = ", ".join(json.dumps(k) for k, v in parts.items() if v["kind"] in {"post", "post_holder"})
        print(f"static constexpr const char* support_parts[] = {{{supports}}};", file=out)
        emit(out, "materials", sorted((k, _material(v)) for k, v in materials._database()[1].items()))
        # Preserve catalog order for the public list, independently of the lookup tables.
        print(f"constexpr auto listing_fingerprint = {listing_fingerprint(files)}ULL;", file=out)
        glass = Path(materials.__file__).with_name("materials.yaml").read_bytes()
        print(f"constexpr auto glass_fingerprint = {listing_fingerprint({'materials.yaml': glass})}ULL;", file=out)
        vendors = ", ".join(sorted({p["vendor"] for p in parts.values()}))
        print(f"constexpr auto listing_vendors = {json.dumps(vendors)};", file=out)
        emit(out, "listing", ((p["vendor"].lower(), textwrap.indent(json.dumps(listing_row(p), indent=2), "    "))
                              for p in parts.values()))
        # Evaluate the production audit once per build, using exactly the same
        # parsed records as the embedded listing. Other tolerances need the driver.
        meta = audit_catalog_dimensions([])
        del meta["parts"], meta["summary"]
        rows = [_dimensions(p, meta["tolerance_mm"]) for p in parts.values()]
        emit(out, "dimensions", ((r["part_number"].upper(), json.dumps(r, separators=(",", ":"), allow_nan=False))
                                  for r in rows))
        statuses = ",\n".join(json.dumps(r["status"]) for r in rows)
        print(f"static constexpr const char* dimension_status[] = {{{statuses}}};", file=out)
        print(f'constexpr auto dimension_meta = R"omdata({json.dumps(meta)})omdata";', file=out)
