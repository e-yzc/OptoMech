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


def main() -> None:
    # uv's interpreter and PyYAML must remain available until the catalog is embedded.
    subprocess.run([
        "cmake", "-S", ROOT / "native", "-B", BUILD, "-DOPTOMECH_STANDALONE=ON",
        "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
    ], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--config", "Release", "--parallel"], check=True)
    subprocess.run(["cmake", "--install", BUILD, "--config", "Release", "--prefix", PREFIX], check=True)


if __name__ == "__main__":
    main()
