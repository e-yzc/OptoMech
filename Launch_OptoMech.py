#!/usr/bin/env python3
"""Start the workspace from a checkout or the portable OptoMech.pyz."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def find_uv():
    # File managers often supply a shorter PATH than interactive terminals.
    folders = [Path.home() / ".local/bin", Path.home() / ".cargo/bin"]
    if os.name != "nt":
        folders.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin")])
    path = os.pathsep.join([os.environ.get("PATH", os.defpath), *map(str, folders)])
    uv = shutil.which("uv", path=path)
    if not uv:
        raise RuntimeError("Install uv from https://docs.astral.sh/uv/ and open OptoMech again.")
    return uv


def unpack(archive, cache):
    # Publish only complete releases. A simultaneous launch can win the rename.
    release = cache / hashlib.sha256(archive.read_bytes()).hexdigest()[:20]
    if not release.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(tmp)
            try:
                (Path(tmp) / "project").rename(release)
            except OSError:
                if not release.is_dir():
                    raise
    return release


def main():
    uv = find_uv()
    root = Path(__file__).resolve().parent
    options = ["--frozen"]
    if root.is_file():  # __file__ is OptoMech.pyz/__main__.py
        root = unpack(root, Path.home() / ".optomech" / "releases")
        options.extend(["--no-dev", "--extra", "cad"])
    env = os.environ.copy()
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("PYTHONPATH", None)
    cmd = [uv, "run", "--project", str(root), *options, "optomech", "gui", *sys.argv[1:]]
    print("Starting OptoMech. First launch may take a few minutes. Keep this window open.", flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    try:
        result = main()
        if result:
            raise RuntimeError(f"Workspace exited with code {result}. See the launcher output for details.")
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        if len(sys.argv) == 1:
            try:
                from tkinter import messagebox

                messagebox.showerror("OptoMech", str(error))
            except Exception:
                if sys.stdin and sys.stdin.isatty():
                    input("Press Enter to close.")
        sys.exit(1)
