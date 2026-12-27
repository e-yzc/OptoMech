"""Build the self-contained browser workspace with uv run scripts/web/build.py."""

import base64
import io
import json
import re
import zipfile
from importlib.metadata import distribution
from pathlib import Path

import yaml
from runtime import assets, notices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATIC = ROOT / "optomech/view/static"


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def project():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "optomech").rglob("*")):
            if path.suffix in (".yaml", ".py") and "frozen" not in path.parts:
                archive.write(path, path.relative_to(ROOT))
        for path in Path(yaml.__file__).parent.glob("*.py"):
            archive.write(path, "yaml/" + path.name)
        archive.write(HERE / "backend.py", "backend.py")
    return encoded(stream.getvalue())


def styled_page(name):
    page = (STATIC / name).read_text(encoding="utf8")
    for stylesheet in STATIC.glob("*.css"):
        css = stylesheet.read_text(encoding="utf8")
        page = page.replace(f'<link rel="stylesheet" href="./{stylesheet.name}">', f"<style>{css}</style>")
    return page


def editor():
    def modules(text):
        return text.replace("from './", "from 'optomech/")

    page = modules(styled_page("index.html"))
    page = page.replace("</head>", "<style>#preview{display:none}</style></head>")
    match = re.search('<script type="importmap">(.*?)</script>', page, re.S)
    paths = {key: STATIC / name for key, name in json.loads(match[1])["imports"].items()}
    paths.update({"optomech/" + path.name: path for path in STATIC.glob("*.js")})
    imports = {key: "data:text/javascript;base64," + encoded(modules(path.read_text(encoding="utf8")).encode())
               for key, path in paths.items()}
    return page.replace(match[1], json.dumps({"imports": imports})).replace(
        "<head>", "<head><script>window.browserWorkspace=true;window.fetch=(url,options)=>parent.bench.request("
        "frameElement.dataset.base+url.replace(/^\\.\\//,''),options)</script>")


def build():
    licenses = [notices(), (ROOT / "LICENSE").read_text(encoding="utf8"),
                (STATIC / "three/LICENSE").read_text(encoding="utf8"),
                distribution("PyYAML").read_text("licenses/LICENSE")]
    payload = dict(runtime=assets(), project=project(), worker=(HERE / "worker.js").read_text(encoding="utf8"),
                   editor=editor(), notices="\n".join(licenses))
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
