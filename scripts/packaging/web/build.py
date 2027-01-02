"""Build the self-contained browser workspace with uv run scripts/packaging/web/build.py."""

import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path

import yaml
from runtime import VERSION, assets, notices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATIC = ROOT / "optomech/view/static"


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def add_engine(archive):
    """Cross-compile the same extension as the desktop wheel for the bundled Python runtime."""
    pyodide = ["uv", "run", "--no-project", "--python", "3.14", "--with", "pyodide-build==0.39.4", "pyodide"]
    with tempfile.TemporaryDirectory() as build:
        # Give the cross builder just the sources for the extension. The Python
        # package and catalog go into the worker archive separately below.
        src = Path(build) / "src"
        (src / "docs").mkdir(parents=True)
        for name in ("pyproject.toml", "LICENSE", "THIRD_PARTY_NOTICES.md", "docs/pypi.md"):
            shutil.copy(ROOT / name, src / name)
        shutil.copytree(ROOT / "native", src / "native")
        # The two uv invocations can resolve to different temporary interpreters.
        # Share the pinned cross-build environment instead of selecting the latest SDK.
        env = os.environ.copy()
        env.setdefault("PYODIDE_XBUILDENV_PATH", str(ROOT / ".cache/web/xbuildenv"))
        subprocess.run([*pyodide, "xbuildenv", "install", VERSION], env=env, check=True)
        subprocess.run([*pyodide, "build", str(src), "-o", build, "-Cwheel.py-api="], env=env, check=True)
        wheel, = Path(build).glob("*wasm32.whl")
        with zipfile.ZipFile(wheel) as package:
            module, = [p for p in package.namelist() if p.startswith("_optomech_native.") and p.endswith(".so")]
            archive.writestr(module, package.read(module))


def project():
    from optomech.parts.catalog import snapshot_bytes

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add_engine(archive)
        archive.writestr("optomech/parts/catalog/snapshot.json", snapshot_bytes())
        for path in sorted((ROOT / "optomech").rglob("*")):
            if (ROOT / "optomech/parts/catalog") in path.parents:
                continue  # The checked, immutable snapshot above contains every record.
            if path.suffix in (".yaml", ".py"):
                archive.write(path, path.relative_to(ROOT))
        for path in Path(yaml.__file__).parent.glob("*.py"):
            archive.write(path, "yaml/" + path.name)
        archive.write(HERE / "backend.py", "backend.py")
        lens = styled_page("lens.html")
        for src in re.findall(r'<script src="\./([\w-]+\.js)"></script>', lens):
            script = (STATIC / "lens" / src).read_text(encoding="utf8")
            lens = lens.replace(f'<script src="./{src}"></script>', f"<script>{script}</script>")
        archive.writestr("optomech/view/static/lens/lens.html", lens)
    return encoded(stream.getvalue())


def styled_page(name):
    from optomech.view.assets import interface_files, page_source

    page = page_source(name)
    for stylesheet in interface_files().values():
        if stylesheet.suffix != ".css":
            continue
        css = stylesheet.read_text(encoding="utf8")
        page = page.replace(f'<link rel="stylesheet" href="./{stylesheet.name}">', f"<style>{css}</style>")
    studio = (STATIC / "shared/studio.js").read_text(encoding="utf8")
    return page.replace('<script src="./studio.js"></script>', f"<script>{studio}</script>")


def editor():
    from optomech.view.assets import interface_files

    def modules(text):
        return re.sub(r"""\bfrom\s+(['"])\./""", r"from \1optomech/", text)

    page = modules(styled_page("index.html"))
    page = page.replace("</head>", "<style>#preview{display:none}</style></head>")
    match = re.search('<script type="importmap">(.*?)</script>', page, re.S)
    paths = {key: STATIC / name for key, name in json.loads(match[1])["imports"].items()}
    paths.update({"optomech/" + path.name: path for path in interface_files().values()
                  if path.suffix == ".js" and path.parent.name in ("bench", "shared")})
    imports = {key: "data:text/javascript;base64," + encoded(modules(path.read_text(encoding="utf8")).encode())
               for key, path in paths.items()}
    return page.replace(match[1], json.dumps({"imports": imports})).replace(
        "<head>", "<head><script>window.browserWorkspace=true;window.fetch=(url,options)=>parent.bench.request("
        "frameElement.dataset.base+url.replace(/^\\.\\//,''),options)</script>")


def build():
    licenses = [(ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf8"),
                (ROOT / "native/LICENSE.buchdahl").read_text(encoding="utf8"), notices(), (ROOT / "LICENSE").read_text(encoding="utf8"),
                (ROOT / "native/LICENSE.nanobind").read_text(encoding="utf8"),
                (ROOT / "native/LICENSE.pocketfft").read_text(encoding="utf8"),
                (ROOT / "native/vendor/yaml/License").read_text(encoding="utf8"),
                (STATIC / "three/LICENSE").read_text(encoding="utf8"),
                distribution("PyYAML").read_text("licenses/LICENSE")]
    payload = dict(runtime=assets(), project=project(), worker=(HERE / "worker.js").read_text(encoding="utf8"),
                   editor=encoded(gzip.compress(editor().encode(), mtime=0)), notices="\n".join(licenses))
    home = styled_page("home.html")
    data = json.dumps(payload).replace("<", r"\u003c")
    script = f'<script id="bundle" type="application/json">{data}</script>\n'
    script += "<script>\n" + (HERE / "browser.js").read_text(encoding="utf8") + "\n</script>"
    output = ROOT / "dist/OptoMech.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(home.replace('<script type="module">', script + '<script type="module">'), encoding="utf8")
    print(output)


if __name__ == "__main__":
    build()
