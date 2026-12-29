"""Compile validated production inputs into the optional standalone executable."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optomech.geometric import _material, _part_json
from optomech.parts import catalog, materials


def emit(out, name, rows):
    print(f"static const Entry {name}[] = {{", file=out)
    for key, text in sorted(rows):
        if ')omdata"' in text or len(text.encode()) >= 16380:
            raise ValueError(f"{key}: record cannot be represented as a C++ literal")
        print(f'    {{{json.dumps(key)}, R"omdata({text})omdata"}},', file=out)
    print("};", file=out)


if __name__ == "__main__":
    parts = catalog._index(catalog._parse(catalog._sources()))
    with Path(sys.argv[1]).open("w", encoding="utf-8") as out:
        emit(out, "parts", ((k, _part_json(v)) for k, v in parts.items()))
        emit(out, "materials", ((k, _material(v)) for k, v in materials._database()[1].items()))
