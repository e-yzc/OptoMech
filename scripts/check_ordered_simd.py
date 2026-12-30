"""Check the production ray loops after scripts/build_geometric.py --check-simd."""

import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from build_geometric import BUILD

# GNU and LLVM objdump spell ARM vector widths on the register and the
# mnemonic respectively. Ignore scalar double arithmetic and register moves.
PACKED = re.compile(
    r"^[ \t]*[\da-f]+:[ \t]+(?:v?(sqrt|div|mul)pd\b|f(sqrt|div|mul)(?:\.2d\b|[ \t]+v\d+\.2d\b))",
    re.MULTILINE,
)
# LLVM may print a bool template argument as an integer or leave the
# MSVC COFF symbol decorated ($0A@ for zero and $00 for one).
KERNEL = re.compile(
    r"om::ordered::transmit_dense<(false|true|0|1)>\("
    r"|^\?\?\$transmit_dense@\$0(A@|0)@ordered@om@@"
)


def check(disassembly: str) -> None:
    # Inspect the two named kernels independently. A few packed operations
    # can come from combining components of a single ray.
    symbols = re.split(r"^[\da-f]+ <(.+)>:$", disassembly, flags=re.MULTILINE)
    passed = set()
    for name, body in zip(symbols[1::2], symbols[2::2], strict=True):
        match = KERNEL.search(name)
        if not match:
            continue
        geometry = match[1] in {"true", "1"} or match[2] == "0"
        mode = "geometry only" if geometry else "full"
        count = Counter(x86 or arm for x86, arm in PACKED.findall(body))
        print(f"{mode} packed doubles: sqrt={count['sqrt']} div={count['div']} mul={count['mul']}")
        # One vector group includes the quadric, surface normal, refraction
        # and direction normalization. Fresnel power adds two divisions.
        if count["sqrt"] >= 4 and count["div"] >= (8 if geometry else 10) and count["mul"] >= 24:
            passed.add(mode)
    missing = {"full", "geometry only"} - passed
    if missing:
        raise SystemExit(f"Missing or scalar transmit_dense kernel: {', '.join(sorted(missing))}")


def main() -> None:
    windows = sys.platform == "win32"
    parity = BUILD / ("Release/ordered_simd.exe" if windows else "ordered_simd")
    if windows and not parity.exists():  # Single-configuration generator
        parity = BUILD / "ordered_simd.exe"
    subprocess.run([parity], check=True)
    # The production object retains function boundaries even on Windows,
    # where the executable has no private symbols.
    obj, = [p for p in BUILD.rglob("prescription*") if p.name in {
        "prescription.cpp.o", "prescription.cpp.obj", "prescription.obj",
    }]
    tool = "objdump"
    if windows:
        tool = shutil.which("llvm-objdump") or str(Path("C:/Program Files/LLVM/bin/llvm-objdump.exe"))
    print(f"Inspecting {obj} with {tool}")
    check(subprocess.check_output([tool, "-d", "--demangle", "--no-show-raw-insn", obj],
                                  encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    main()
