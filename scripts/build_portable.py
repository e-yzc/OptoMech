"""Build on the target platform with uv run --with ./native --with pyinstaller==6.22.3 scripts/build_portable.py."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def viewer_build_id(root: Path) -> str:
    """Distinguish a running viewer from a newer copy at the same location."""
    digest = hashlib.sha256(sys.version.encode())
    files = [root / "uv.lock", root / "scripts/portable.py"]
    files.extend(sorted((root / "optomech").rglob("*.py")))
    files.extend(sorted(p for p in (root / "native").iterdir() if p.suffix in {".cpp", ".h", ".toml", ".txt"}))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build():
    mac = sys.platform == "darwin"
    flags = ["--windowed", "--onedir", "--osx-bundle-identifier", "org.optomech.viewer"] if mac else ["--onefile"]
    if sys.platform == "win32":
        flags.append("--windowed")
    # Fail before replacing an existing distribution if the extension is missing or stale.
    subprocess.run([sys.executable, "-c", "from optomech._native import backend; backend()"],
                   cwd=ROOT, env=dict(os.environ, OPTOMECH_BACKEND="cpp"), check=True)
    stamp = ROOT / "build/viewer-build-id"
    stamp.parent.mkdir(exist_ok=True)
    stamp.write_text(viewer_build_id(ROOT), encoding="ascii")
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--name", "OptoMech", "--specpath", "build",
        "--paths", str(ROOT), "--add-data", f"{ROOT / 'optomech/view/static'}:optomech/view/static",
        "--add-data", f"{ROOT / 'optomech/parts/catalog'}:optomech/parts/catalog",
        "--add-data", f"{ROOT / 'optomech/parts/materials.yaml'}:optomech/parts",
        "--add-data", f"{stamp}:.",
        "--hidden-import", "_optomech_native", "--exclude-module", "numba", "--exclude-module", "llvmlite",
        "--collect-binaries", "lib3mf",
        "--add-data", f"{ROOT / 'LICENSE'}:.",
        "--exclude-module", "optomech.mcp_server", "--exclude-module", "pytest",
        "--icon", str(ROOT / "scripts/optic.png"), "--exclude-module", "tkinter",
        "--collect-data", "build123d", "--collect-data", "ezdxf", *flags,
    ]
    subprocess.run([*args, "scripts/portable.py"], cwd=ROOT, check=True)
    app = DIST / "OptoMech.app"
    if mac:
        subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
        target = DIST / f"OptoMech-macOS-{platform.machine()}.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", app, target], check=True)
    else:
        target = DIST / ("OptoMech.exe" if sys.platform == "win32" else "OptoMech")
    print(target)


if __name__ == "__main__":
    build()
