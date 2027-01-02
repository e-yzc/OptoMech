"""Build a release companion from the exact CAD wheel used for this platform."""

import argparse
import hashlib
import platform
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from package_notices import CAD_FILES, ROOT

# Review the wheel's source manifest and patch list on each upgrade.
BUILD = "787f710d0b701fecf2676abc0bd71386e5db8796"
ARCHIVES = {
    "occt.tar.gz": ("https://github.com/Open-Cascade-SAS/OCCT/archive/refs/tags/V8_0_1.tar.gz",
                    "0d6913eae4bcc09a3653ceced6dda1aec11c35a1513d4c06762c9b002092c68a"),
    "ocp-build.tar.gz": (f"https://github.com/CadQuery/ocp-build-system/archive/{BUILD}.tar.gz",
                         "88ec775a175bdc2431b36f103a99903070e3616941f6ab1356513a0122271ba4"),
}


def fetch(cache, name, url, digest):
    dest = cache / name
    if not dest.exists():
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--proto", "=https", url, "-o", dest], check=True)
    with dest.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Source hash mismatch for {url}")
    return dest


def build(licenses, output, cache):
    manifest = (licenses / "BUILD-MANIFEST.txt").read_text(encoding="utf8")
    if f"Source commit: {BUILD}" not in manifest or "@ V8_0_1)" not in manifest:
        raise ValueError("Review OCCT patches and source archives for this new build")
    sources = (licenses / "CORRESPONDING-SOURCE.txt").read_text(encoding="utf8")
    cache.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        name = f"OptoMech-CAD-sources-{platform.system()}-{platform.machine()}"
        with zipfile.ZipFile(tmp / "sources.zip", "w") as archive:
            for path in CAD_FILES:
                archive.write(licenses / path, path)
            archive.write(ROOT / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")
            for filename, (url, digest) in ARCHIVES.items():
                archive.write(fetch(cache, filename, url, digest), filename)
            # Preserve the exact conda recipe and any patches without repackaging library binaries.
            if "libraw" in (licenses / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf8").lower():
                block = sources.split("  - libraw ", 1)[1].split("\n  - ", 1)[0]
                package = block.splitlines()[0].split()[-1]
                if not package.startswith("https://conda.anaconda.org/conda-forge/"):
                    raise ValueError("Review LibRaw recipe URL")
                inputs = re.findall(r"(https://\S+)\s+sha256 ([0-9a-f]{64})", block)
                if not inputs:
                    raise ValueError("Missing LibRaw source hashes")
                for i, (url, digest) in enumerate(inputs):
                    filename = f"libraw-{i}-{url.rsplit('/', 1)[-1]}"
                    archive.write(fetch(cache, filename, url, digest), filename)
                subprocess.run(["curl", "-fsSL", "--retry", "3", "--proto", "=https", package,
                                "-o", tmp / "libraw.conda"], check=True)
                with zipfile.ZipFile(tmp / "libraw.conda") as conda:
                    recipe, = [s for s in conda.namelist() if s.startswith("info-") and s.endswith(".tar.zst")]
                    archive.writestr("libraw-recipe.tar.zst", conda.read(recipe))
            # Include the material needed to rebuild a frozen application with modified libraries.
            subprocess.run(["git", "archive", "--format=tar.gz", "-o", tmp / "optomech.tar.gz", "HEAD",
                            "optomech", "scripts", "native", "docs/pypi.md", "pyproject.toml", "uv.lock",
                            "LICENSE", "THIRD_PARTY_NOTICES.md"], cwd=ROOT, check=True)
            archive.write(tmp / "optomech.tar.gz", "optomech.tar.gz")
        with (tmp / "sources.zip").open("rb") as bundle:
            digest = hashlib.file_digest(bundle, "sha256").hexdigest()
        target = output / f"{name}-{digest[:16]}.zip"
        (tmp / "sources.zip").replace(target)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--licenses", type=Path)
    args = parser.parse_args()
    if args.licenses is None:
        from importlib.metadata import distribution

        wheel = distribution("cadquery-ocp-novtk")
        entry, = [p for p in wheel.files if str(p).endswith(".dist-info/licenses/BUILD-MANIFEST.txt")]
        args.licenses = entry.locate().parent
    build(args.licenses, args.output, ROOT / "build/license-sources")
