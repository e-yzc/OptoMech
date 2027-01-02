"""Check the production ray loops after scripts/packaging/cli/build_geometric.py --check-simd."""

import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from build_geometric import BUILD

# GNU and LLVM objdump spell ARM vector widths on the register and the
# mnemonic respectively. On x86, the mnemonic alone does not tell us the
# vector width. Read the operand registers, including masked AVX-512 forms.
PACKED = re.compile(
    r"^[ \t]*[\da-f]+:[ \t]+(?:v?(sqrt|div|mul)pd\b.*?\b([xyz])mm\d+\b"
    r"|f(sqrt|div|mul)(?:\.2d\b|[ \t]+v\d+\.2d\b))",
    re.MULTILINE,
)
WIDTH = {"x": 128, "y": 256, "z": 512, "": 128}
FUSED = re.compile(r"^[ \t]*[\da-f]+:[ \t]+vfn?m(?:add|sub)", re.MULTILINE)
AVX = re.compile(r"^[ \t]*[\da-f]+:[ \t]+v[a-z]", re.MULTILINE)


def check(disassembly: str, kernel: str = "transmit_dense", bits: int = 128) -> None:
    # LLVM may print a bool template argument as an integer or leave the
    # MSVC COFF symbol decorated ($0A@ for zero and $00 for one).
    symbol = re.compile(
        rf"om::ordered::{kernel}<(false|true|0|1)>\("
        rf"|^\?\?\${kernel}@\$0(A@|0)@ordered@om@@"
    )
    symbols = re.split(r"^[\da-f]+ <(.+)>:$", disassembly, flags=re.MULTILINE)
    passed = set()
    for name, body in zip(symbols[1::2], symbols[2::2], strict=True):
        match = symbol.search(name)
        if not match:
            continue
        geometry = match[1] in {"true", "1"} or match[2] == "0"
        mode = "geometry only" if geometry else "full"
        if FUSED.search(body):
            raise SystemExit(f"Unexpected fused operation in {kernel} ({mode})")
        if bits == 128 and AVX.search(body):
            raise SystemExit(f"Baseline {kernel} ({mode}) requires AVX")
        if bits == 256 and re.search(r"\bzmm\d+\b", body):
            raise SystemExit(f"AVX2 {kernel} ({mode}) uses ZMM registers")
        count = Counter(x86 or arm for x86, reg, arm in PACKED.findall(body) if WIDTH[reg] == bits)
        print(f"{mode} {bits}-bit packed doubles: sqrt={count['sqrt']} div={count['div']} mul={count['mul']}", flush=True)
        # One vector group includes the quadric, surface normal, refraction
        # and direction normalization. Fresnel power adds two divisions.
        if count["sqrt"] >= 4 and count["div"] >= (8 if geometry else 10) and count["mul"] >= 24:
            passed.add(mode)
    missing = {"full", "geometry only"} - passed
    if missing:
        raise SystemExit(f"Missing {bits}-bit arithmetic in {kernel}: {', '.join(sorted(missing))}")


def main() -> None:
    windows = sys.platform == "win32"
    parity = BUILD / ("Release/ordered_simd.exe" if windows else "ordered_simd")
    if windows and not parity.exists():  # Single-configuration generator
        parity = BUILD / "ordered_simd.exe"
    subprocess.run([parity.with_name("ordered_solver" + parity.suffix)], check=True)
    targets = {128: ("prescription_trace", "transmit_dense")}
    if sys.platform in {"linux", "win32"} and platform.machine().lower() in {"amd64", "x86_64"}:
        targets[256] = ("ordered_avx2", "transmit_avx2")
        targets[512] = ("ordered_avx512", "transmit_avx512")

    # Inspect every compiled width even when this host cannot execute it.
    # The object retains function boundaries on Windows too.
    tool = "objdump"
    if windows:
        tool = shutil.which("llvm-objdump") or str(Path("C:/Program Files/LLVM/bin/llvm-objdump.exe"))
    for bits, (source, kernel) in targets.items():
        names = {source + suffix for suffix in (".cpp.o", ".cpp.obj", ".obj")}
        obj, = [p for p in BUILD.rglob(source + "*") if p.name in names]
        print(f"Inspecting {obj} with {tool}", flush=True)
        check(subprocess.check_output([tool, "-d", "--demangle", "--no-show-raw-insn", obj],
                                      encoding="utf-8", errors="replace"), kernel, bits)

    # A fresh process exercises the cached production dispatch for each choice.
    env = os.environ.copy()
    env.pop("OPTOMECH_SIMD_WIDTH", None)
    subprocess.run([parity], env=env, check=True)
    if len(targets) > 1:
        for bits in targets:
            env["OPTOMECH_SIMD_WIDTH"] = str(bits)
            subprocess.run([parity, str(bits)], env=env, check=True)


if __name__ == "__main__":
    main()
