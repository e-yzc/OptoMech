"""Build a portable workspace from the same source distribution as the Python package."""

import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    target = ROOT / "dist/OptoMech.pyz"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "launcher"
        stage.mkdir()
        subprocess.run(["uv", "build", "--sdist", "--out-dir", tmp], cwd=ROOT, check=True)
        with tarfile.open(next(Path(tmp).glob("*.tar.gz"))) as archive:
            archive.extractall(tmp, filter="data")
        project = stage / "project"
        next(Path(tmp).glob("optomech-*/pyproject.toml")).parent.rename(project)
        for name in ("uv.lock", ".python-version"):
            shutil.copyfile(ROOT / name, project / name)
        shutil.copyfile(ROOT / "Launch_OptoMech.py", stage / "__main__.py")
        # Source distributions use epoch timestamps, which predate the ZIP format.
        with target.open("wb") as output:
            output.write(b"#!/usr/bin/env python3\n")
            with zipfile.ZipFile(output, "w") as bundle:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        entry = zipfile.ZipInfo(path.relative_to(stage).as_posix())
                        bundle.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        target.chmod(0o755)
    return target


if __name__ == "__main__":
    print(build())
