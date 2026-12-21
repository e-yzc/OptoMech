"""Build on the target platform with uv run --with pyinstaller==6.22.3 scripts/build_portable.py."""

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def build():
    mac = sys.platform == "darwin"
    flags = ["--windowed", "--onedir", "--osx-bundle-identifier", "org.optomech.viewer"] if mac else ["--onefile"]
    if sys.platform == "win32":
        flags.append("--windowed")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--name", "OptoMech", "--specpath", "build",
        "--paths", str(ROOT), "--add-data", f"{ROOT / 'optomech/view/static'}:optomech/view/static",
        "--add-data", f"{ROOT / 'optomech/parts/catalog'}:optomech/parts/catalog",
        "--add-data", f"{ROOT / 'optomech/parts/materials.yaml'}:optomech/parts",
        "--collect-binaries", "lib3mf",
        "--add-data", f"{ROOT / 'LICENSE'}:.",
        "--exclude-module", "optomech.mcp_server", "--exclude-module", "pytest",
        "--icon", str(ROOT / "scripts/optic.png"), "--exclude-module", "tkinter",
        "--collect-data", "build123d", "--collect-data", "ezdxf",
        *flags, "scripts/portable.py",
    ], cwd=ROOT, check=True)
    if mac:
        target = DIST / f"OptoMech-macOS-{platform.machine()}.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", DIST / "OptoMech.app", target], check=True)
    else:
        target = DIST / ("OptoMech.exe" if sys.platform == "win32" else "OptoMech")
    print(target)


if __name__ == "__main__":
    build()
