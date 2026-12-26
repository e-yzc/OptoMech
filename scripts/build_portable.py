"""Build on the target platform with uv run --with pyinstaller==6.22.3 scripts/build_portable.py."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def kernel_build_id(root: Path) -> str:
    """Invalidate the frozen cache on Python, kernel dependency or packaging changes.

    Numba separately checks the CPU, target features, signature and its own version.
    Signing the app changes its executable, so this stamp must survive re-signing.
    """
    digest = hashlib.sha256(sys.version.encode())
    files = [root / "uv.lock", root / "scripts/portable.py", root / "scripts/kernel_cache.py"]
    files.extend(sorted((root / "optomech").rglob("*.py")))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_seed(executable: Path, work: Path, build_id: str) -> Path:
    """Compile with the frozen runtime, never from the developer's cache or workspace."""
    home = work / "home"
    home.mkdir(mode=0o700)
    scene = home / "michelson_fringes.yaml"
    shutil.copyfile(ROOT / "examples" / scene.name, scene)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NUMBA_", "PYTHON", "OPTOMECH_"))}
    env.update(HOME=str(home), USERPROFILE=str(home), OPTOMECH_BUILD_SEED="1", OPTOMECH_SMOKE_TEST="1")
    # Seed the reference kernels even when the optional C++ module is bundled.
    env["OPTOMECH_BACKEND"] = "numba"
    for name in ("LOCALAPPDATA", "APPDATA", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        folder = home / name
        folder.mkdir()
        env[name] = str(folder)
    try:
        subprocess.run([executable, "--prepare-kernels", scene], cwd=home, env=env, check=True, timeout=600)
    except subprocess.SubprocessError:
        log = home / ".optomech/viewer.log"
        if log.exists():
            print(log.read_text(encoding="utf-8", errors="replace")[-3000:], file=sys.stderr)
        raise
    cache = home / ".optomech/jit" / build_id
    seed = work / "kernel-seed"
    count = 0
    for path in cache.glob("optomech.*/*"):
        if path.suffix not in {".nbc", ".nbi"} or path.is_symlink() or not path.is_file():
            continue
        dest = seed / build_id / path.relative_to(cache)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        count += path.suffix == ".nbc"
    if not count:
        raise RuntimeError("The frozen viewer produced no compiled OptoMech kernels")
    if not any((seed / build_id / "optomech.wave.field").glob("*.nbc")):
        raise RuntimeError("The confocal report did not compile the wave field kernel")
    print(f"Bundling {count} compiled kernels", flush=True)
    return seed


def build():
    mac = sys.platform == "darwin"
    flags = ["--windowed", "--onedir", "--osx-bundle-identifier", "org.optomech.viewer"] if mac else ["--onefile"]
    if sys.platform == "win32":
        flags.append("--windowed")
    build_id = kernel_build_id(ROOT)
    stamp = ROOT / "build/kernel-build-id"
    stamp.parent.mkdir(exist_ok=True)
    stamp.write_text(build_id, encoding="ascii")
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--name", "OptoMech", "--specpath", "build",
        "--paths", str(ROOT), "--add-data", f"{ROOT / 'optomech/view/static'}:optomech/view/static",
        "--add-data", f"{ROOT / 'optomech/parts/catalog'}:optomech/parts/catalog",
        "--add-data", f"{ROOT / 'optomech/parts/materials.yaml'}:optomech/parts",
        "--add-data", f"{stamp}:.",
        "--collect-binaries", "lib3mf",
        "--add-data", f"{ROOT / 'LICENSE'}:.",
        "--exclude-module", "optomech.mcp_server", "--exclude-module", "pytest",
        "--icon", str(ROOT / "scripts/optic.png"), "--exclude-module", "tkinter",
        "--collect-data", "build123d", "--collect-data", "ezdxf", *flags,
    ]
    subprocess.run([*args, "scripts/portable.py"], cwd=ROOT, check=True)
    app = DIST / "OptoMech.app"
    executable = app / "Contents/MacOS/OptoMech" if mac else DIST / ("OptoMech.exe" if sys.platform == "win32" else "OptoMech")
    with tempfile.TemporaryDirectory() as tmp:
        seed = prepare_seed(executable, Path(tmp), build_id)
        if mac:
            shutil.copytree(seed, app / "Contents/Resources/kernel-seed")
            subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
            subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
        else:
            # A one-file application must carry the seed inside the final executable.
            subprocess.run([*args, "--add-data", f"{seed}:kernel-seed", "scripts/portable.py"], cwd=ROOT, check=True)
    if mac:
        target = DIST / f"OptoMech-macOS-{platform.machine()}.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", app, target], check=True)
    else:
        target = executable
    print(target)


if __name__ == "__main__":
    build()
