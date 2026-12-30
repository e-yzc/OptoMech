# /// script
# requires-python = ">=3.12"
# dependencies = ["cmake>=3.18", "pyyaml>=6"]
# ///
"""Build and install the Python-free geometric command from a checkout."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/geometric"
PREFIX = ROOT / "build/geometric-install"


def build(directory=BUILD, prefix=PREFIX, *, complete=False) -> None:
    # uv's interpreter and PyYAML must remain available until the catalog is embedded.
    subprocess.run([
        "cmake", "-S", ROOT / "native", "-B", directory, "-DOPTOMECH_STANDALONE=ON",
        f"-DOPTOMECH_COMPLETE_CLI={'ON' if complete else 'OFF'}",
        "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
    ], check=True)
    subprocess.run(["cmake", "--build", directory, "--config", "Release", "--parallel"], check=True)
    subprocess.run(["cmake", "--install", directory, "--config", "Release", "--prefix", prefix], check=True)


if __name__ == "__main__":
    build()
