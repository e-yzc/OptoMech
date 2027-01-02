"""Build on the target platform with uv run --with pyinstaller==6.22.3 scripts/packaging/desktop/build_portable.py."""

import argparse
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from package_notices import write_notices

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "dist"

# Keep IPython.lib.pretty for CAD shape formatting. The viewer does not need
# notebook completion, type checkers, or the optional MCP server's dependencies.
EXCLUDED = (
    "numba", "llvmlite", "optomech.mcp_server", "optomech.mcp", "pytest", "tkinter",
    "jedi", "mypy", "ast_serialize", "notebook", "jupyter_core", "ipykernel",
    "cryptography", "pydantic", "pydantic_core", "ezdxf", "lib3mf", "sklearn",
)

# build123d imports these features eagerly. Keep exporters3d, STEP import,
# tessellation and all solid operations available in the standalone viewer.
UNUSED_CAD_IMPORTS = {
    "from build123d.exporters import *": ("Export2D", "ExportDXF", "ExportSVG", "LineType", "DotLength"),
    "from build123d.import_dxf import import_dxf": ("import_dxf",),
    "from build123d.mesher import *": ("Mesher",),
    "from build123d.brep_from_stl import detect_primitives": ("detect_primitives",),
}


def stage_cad(directory: Path) -> None:
    """Narrow the locked build123d entry point in a private packaging copy."""
    spec = importlib.util.find_spec("build123d")
    if spec is None or not spec.origin:
        raise RuntimeError("The portable viewer requires build123d. Run uv sync with the dev group.")
    package = directory / "build123d"
    shutil.copytree(Path(spec.origin).parent, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    narrow_cad(package)


def narrow_cad(package: Path) -> None:
    """Disable imports for unused CAD formats in a private build123d copy."""
    entry = package / "__init__.py"
    lines = entry.read_text(encoding="utf-8").splitlines()
    for statement, names in UNUSED_CAD_IMPORTS.items():
        for line in (statement, *(f'    "{name}",' for name in names)):
            if lines.count(line) != 1:
                raise RuntimeError(f"build123d entry point changed. Review portable CAD imports for {line.strip()}")
            lines.remove(line)
    lines.insert(0, "# Modified by OptoMech to omit unused CAD import and export features.")
    entry.write_text("\n".join(lines) + "\n", encoding="utf-8")


def viewer_build_id(root: Path) -> str:
    """Distinguish a running viewer from a newer copy at the same location."""
    digest = hashlib.sha256(sys.version.encode())
    files = [root / "uv.lock", root / "scripts/packaging/desktop/portable.py", root / "scripts/packaging/desktop/build_portable.py", root / "scripts/packaging/desktop/macos.m"]
    files.extend(sorted((root / "scripts/packaging/desktop/platform").glob("*.*")))
    files.extend(sorted((root / "optomech").rglob("*.py")))
    files.extend(sorted(p for p in (root / "optomech/view/static").rglob("*") if p.is_file() and not p.name.startswith(".")))
    files.extend(sorted((root / "optomech/parts/catalog").glob("*/*.yaml")))
    files.extend(sorted(p for p in (root / "native").rglob("*") if p.suffix in {".cpp", ".c", ".h", ".toml", ".txt"}))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def stage_windows(directory: Path) -> Path:
    """Compile the WebView2 host for the system .NET Framework, outside the checkout."""
    from PIL import Image

    project = directory / "desktop"
    shutil.copytree(ROOT / "scripts/packaging/desktop/platform", project)
    icon = directory / "optic.ico"
    Image.open(ROOT / "scripts/packaging/desktop/optic.png").save(icon)
    output = directory / "window"
    subprocess.run(["dotnet", "build", "Viewer.csproj", "-c", "Release", "-o", str(output),
                    f"-p:ViewerIcon={icon}"], cwd=project, check=True)
    return output


def build(*, with_cad=True):
    mac = sys.platform == "darwin"
    dist = DIST if with_cad else DIST / "optics"
    work = ROOT / "build" if with_cad else ROOT / "build/optics"
    identifier = "org.optomech.viewer" if with_cad else "org.optomech.viewer.optics"
    flags = ["--windowed", "--onedir", "--osx-bundle-identifier", identifier] if mac else ["--onefile"]
    if sys.platform == "win32":
        flags.append("--windowed")
    # Fail before replacing an existing distribution if the extension is missing or stale.
    subprocess.run([sys.executable, "-c", "import optomech._native"], cwd=ROOT, check=True)
    stamp = work / "viewer-build-id"
    work.mkdir(parents=True, exist_ok=True)
    stamp.write_text(viewer_build_id(ROOT) + ("" if with_cad else "-optics"), encoding="ascii")
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--name", "OptoMech",
        "--specpath", str(work), "--workpath", str(work), "--distpath", str(dist),
        "--paths", str(ROOT), "--add-data", f"{ROOT / 'optomech/view/static'}:optomech/view/static",
        "--add-data", f"{ROOT / 'optomech/parts/materials.yaml'}:optomech/parts",
        "--add-data", f"{stamp}:.",
        "--hidden-import", "_optomech_native",
        "--add-data", f"{ROOT / 'native/vendor/yaml/License'}:libyaml",
        "--add-data", f"{ROOT / 'LICENSE'}:.",
        "--add-data", f"{ROOT / 'native/LICENSE.nanobind'}:.",
        "--add-data", f"{ROOT / 'native/LICENSE.pocketfft'}:.",
        "--icon", str(ROOT / "scripts/packaging/desktop/optic.png"), *flags,
    ]
    for module in EXCLUDED:
        args.extend(["--exclude-module", module])
    with tempfile.TemporaryDirectory(prefix="viewer-cad-") as stage:
        notices = Path(stage) / "licenses.txt"
        write_notices(notices, cad=with_cad)
        args.extend(["--add-data", f"{notices}:optomech/view/static"])
        snapshot = Path(stage) / "snapshot.json"
        subprocess.run([sys.executable, "-m", "optomech.parts.catalog", str(snapshot)], cwd=ROOT, check=True)
        args.extend(["--add-data", f"{snapshot}:optomech/parts/catalog"])
        env = os.environ.copy()
        if mac:
            library = Path(stage) / "viewer.dylib"
            subprocess.run(["xcrun", "clang", "-dynamiclib", "-fobjc-arc", "-framework", "AppKit", "-framework", "WebKit",
                            "-mmacosx-version-min=11.0", str(ROOT / "scripts/packaging/desktop/macos.m"), "-o", str(library)], check=True)
            args.extend(["--add-binary", f"{library}:."])
        elif sys.platform == "win32":
            args.extend(["--add-data", f"{stage_windows(Path(stage))}:desktop"])
        else:
            args.extend(["--add-data", f"{ROOT / 'scripts/packaging/desktop/platform/gtk_viewer.py'}:desktop"])
        if with_cad:
            stage_cad(Path(stage))
            args.extend(["--collect-data", "build123d"])
            paths = [stage, *env.get("PYTHONPATH", "").split(os.pathsep)]
            env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        else:
            for module in ("build123d", "OCP", "IPython", "scipy"):
                args.extend(["--exclude-module", module])
        subprocess.run([*args, "scripts/packaging/desktop/portable.py"], cwd=ROOT, env=env, check=True)
    app = dist / "OptoMech.app"
    if mac:
        # Start as a menu bar accessory, including before Python finishes importing.
        subprocess.run(["plutil", "-replace", "LSUIElement", "-bool", "YES", app / "Contents/Info.plist"], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
        target = dist / f"OptoMech-macOS-{platform.machine()}.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", app, target], check=True)
    else:
        target = dist / ("OptoMech.exe" if sys.platform == "win32" else "OptoMech")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-cad", action="store_true", help="Build an optics-only viewer in dist/optics")
    build(with_cad=not parser.parse_args().without_cad)
