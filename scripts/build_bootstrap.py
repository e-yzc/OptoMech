"""Build the native launcher and its signed, platform-specific update manifest."""

import argparse
import base64
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from check_portable import check
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BASE = "https://github.com/e-yzc/OptoMech/releases/download/viewer"


def preview_key():
    """Keep local builds on the same update channel without a production credential."""
    path = ROOT / ".cache/launcher/preview.key"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    except FileExistsError:
        return Ed25519PrivateKey.from_private_bytes(path.read_bytes())
    key = Ed25519PrivateKey.generate()
    with os.fdopen(fd, "wb") as stream:
        stream.write(key.private_bytes_raw())
    return key


def release_key():
    encoded = os.environ.pop("OPTOMECH_UPDATE_KEY", "")
    try:
        return Ed25519PrivateKey.from_private_bytes(base64.b64decode(encoded, validate=True))
    except ValueError:
        raise SystemExit("OPTOMECH_UPDATE_KEY must be a base64-encoded 32-byte Ed25519 private seed") from None


def encode(data):
    return base64.b64encode(data).decode("ascii")


def sign_update(output, key, platform, sequence, digest):
    payload = json.dumps(dict(platform=platform, sequence=sequence, digest=digest)).encode()
    envelope = dict(payload=encode(payload), signature=encode(key.sign(payload)))
    (output / f"update-{platform}.json").write_text(json.dumps(envelope), encoding="ascii")


def build(output, base, key):
    system, arch = subprocess.check_output(["go", "env", "GOOS", "GOARCH"], text=True).split()
    mac, windows = system == "darwin", system == "windows"
    name = f"OptoMech-{'macos' if mac else system}-{arch}"
    if mac:
        runtime = DIST / f"OptoMech-macOS-{'arm64' if arch == 'arm64' else 'x86_64'}.zip"
    else:
        runtime = DIST / ("OptoMech.exe" if windows else "OptoMech")
    output.mkdir(exist_ok=True, parents=True)
    with runtime.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    asset = output / f"runtime-{digest}.bin"
    shutil.copyfile(runtime, asset)
    sequence = int(time.time())
    public = encode(key.public_key().public_bytes_raw())
    flags = f"-s -w -X main.source={base}/{asset.name} -X main.digest={digest}"
    flags += f" -X main.updateKey={public} -X main.initialSequence={sequence}"
    with tempfile.TemporaryDirectory() as tmp:
        executable = Path(tmp) / "OptoMech"
        if mac:
            app = Path(tmp) / "OptoMech.app"
            contents = app / "Contents"
            executable = contents / "MacOS/OptoMech"
            executable.parent.mkdir(parents=True)
            (contents / "Resources").mkdir()
            icon = next((DIST / "OptoMech.app/Contents/Resources").glob("*.icns"))
            shutil.copyfile(icon, contents / "Resources/optic.icns")
            info = dict(CFBundleIdentifier="org.optomech.launcher", CFBundleExecutable="OptoMech",
                        CFBundleName="OptoMech", CFBundlePackageType="APPL", CFBundleIconFile="optic.icns",
                        CFBundleVersion="1", CFBundleShortVersionString="1.0")
            (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        if windows:
            flags += " -H=windowsgui"
            executable = output / (name + ".exe")
        subprocess.run(["go", "build", "-trimpath", "-ldflags", flags, "-o", executable, "."],
                       check=True, cwd=ROOT / "launcher")
        if mac:
            subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
            target = output / (name + ".zip")
            subprocess.run(["ditto", "-c", "-k", "--keepParent", app, target], check=True)
        elif not windows:
            target = output / (name + ".tar.gz")
            with tarfile.open(target, "w:gz") as archive:
                archive.add(executable, arcname="OptoMech")
        else:
            target = executable
    sign_update(output, key, f"{system}-{arch}", sequence, digest)
    print(target, flush=True)
    return target


def stage_test_update(public, key):
    # A different ZIP comment changes the download hash without modifying the signed app.
    manifest = next(public.glob("update-*.json"))
    initial = json.loads(base64.b64decode(json.loads(manifest.read_bytes())["payload"]))
    new = public / "next.zip"
    shutil.copyfile(public / f"runtime-{initial['digest']}.bin", new)
    with zipfile.ZipFile(new, "a") as archive:
        archive.comment = b"OptoMech smoke update"
    with new.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    new.rename(public / f"runtime-{digest}.bin")
    sign_update(public, key, initial["platform"], initial["sequence"] + 1, digest)
    return initial["digest"], digest


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        public = root / "public"
        handler = partial(SimpleHTTPRequestHandler, directory=str(public))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            key = Ed25519PrivateKey.generate()
            package = build(public, f"http://127.0.0.1:{server.server_port}", key)
            if package.suffix == ".zip":
                original, update = stage_test_update(public, key)
                subprocess.run(["ditto", "-x", "-k", package, root], check=True)
                executable = root / "OptoMech.app/Contents/MacOS/OptoMech"
            elif package.suffix == ".gz":
                with tarfile.open(package) as archive:
                    archive.extractall(root, filter="data")
                executable = root / "OptoMech"
            else:
                executable = package
            threading.Thread(target=server.serve_forever, daemon=True).start()
            home = root / "user"
            home.mkdir()
            try:
                check(executable, home, expect_update=package.suffix == ".zip")
            finally:
                server.shutdown()
        cache = home / ".optomech/runtimes"
        if package.suffix == ".zip":
            assert (cache / update).is_dir(), "Update was not staged"
            # Only the updated runtime is available for the offline launch in this temporary home.
            (cache / original).rename(root / "old-runtime")
        else:
            assert list(cache.iterdir())
        print("Release server stopped. Launching again from cache.", flush=True)
        check(executable, home)


def preview(port):
    """Serve a host-specific rehearsal locally. Never mix preview and release assets."""
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "site"
        shutil.copytree(ROOT / "build/site", site)
        handler = partial(SimpleHTTPRequestHandler, directory=str(site))
        with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
            base = f"http://127.0.0.1:{server.server_port}"
            package = build(site, base, preview_key())
            index = site / "download/index.html"
            index.parent.mkdir(exist_ok=True)
            page = (ROOT / "docs/site/download.html").read_text(encoding="utf-8").replace(BASE, base)
            lines = [line for line in page.splitlines() if base not in line or package.name in line]
            index.write_text("\n".join(lines).replace("Download OptoMech", "Download OptoMech · Local preview"),
                             encoding="utf-8")
            print(f"{base}/download/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="verify the package using a temporary local release server")
    mode.add_argument("--local", action="store_true", help="serve the download page and this platform's build locally")
    mode.add_argument("--release", action="store_true", help="require the release signing key in OPTOMECH_UPDATE_KEY")
    parser.add_argument("--port", type=int, default=8896, help="local preview port")
    args = parser.parse_args()
    if args.test:
        smoke()
    elif args.local:
        preview(args.port)
    else:
        build(DIST / "release", BASE, release_key() if args.release else preview_key())
