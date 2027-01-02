# /// script
# requires-python = ">=3.12"
# dependencies = ["cmake>=3.18", "pyyaml>=6"]
# ///
"""Build and install the Python-free geometric command from a checkout."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/geometric"
PREFIX = ROOT / "build/geometric-install"


def build(directory=BUILD, prefix=PREFIX, *, check_simd=False) -> None:
    # uv's interpreter and PyYAML must remain available until the catalog is embedded.
    subprocess.run([
        "cmake", "-S", ROOT / "native", "-B", directory, "-DOPTOMECH_STANDALONE=ON",
        f"-DOPTOMECH_CHECK_SIMD={'ON' if check_simd else 'OFF'}",
        "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
    ], check=True)
    subprocess.run(["cmake", "--build", directory, "--config", "Release", "--parallel"], check=True)
    subprocess.run(["cmake", "--install", directory, "--config", "Release", "--prefix", prefix], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-simd", action="store_true", help="Build the sequential ray parity test")
    build(check_simd=parser.parse_args().check_simd)
