# /// script
# requires-python = ">=3.12"
# dependencies = ["cmake>=3.18", "pyyaml>=6", "ninja"]
# ///
"""Build a single-file native optical inspector with an activated Emscripten SDK."""
import base64
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

from runtime import notices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATIC = ROOT / "optomech/view/static"
BUILD = ROOT / "build/inspector"


def encode(data):
    return base64.b64encode(data).decode("ascii")


def build():
    subprocess.run(["emcmake", "cmake", "-S", ROOT / "native", "-B", BUILD, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=MinSizeRel", "-DOPTOMECH_STANDALONE=ON",
                    f"-DPython_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--parallel", os.getenv("CMAKE_BUILD_PARALLEL_LEVEL", "4")], check=True)
    worker = (BUILD / "inspector.js").read_bytes() + b"\n" + (HERE / "inspect_worker.js").read_bytes()
    data = {"worker": encode(gzip.compress(worker, mtime=0)),
            "source": (ROOT / "examples/beam_expander.yaml").read_text(encoding="utf8")}
    page = (STATIC / "inspector/inspect.html").read_text(encoding="utf8")
    studio = (STATIC / "shared/studio.js").read_text(encoding="utf8")
    css = (STATIC / "shared/studio.css").read_text(encoding="utf8")
    page = page.replace('<script src="./studio.js"></script>', f"<script>{studio}</script>")
    page = page.replace('<link rel="stylesheet" href="./studio.css">', f"<style>{css}</style>")
    ui = (STATIC / "inspector/inspect.js").read_text(encoding="utf8")
    for name, file in [("three.module.min.js", "three/three.module.min.js"),
                       ("OrbitControls.js", "three/OrbitControls.js"), ("lighting.js", "shared/lighting.js")]:
        url = "data:text/javascript;base64,"+encode((STATIC / file).read_bytes())
        page = page.replace("./"+name, url)
        ui = ui.replace("./"+name, url)
    files = (ROOT / "THIRD_PARTY_NOTICES.md", ROOT / "LICENSE", ROOT / "native/LICENSE.buchdahl",
             ROOT / "native/LICENSE.pocketfft", ROOT / "native/vendor/yaml/License", STATIC / "three/LICENSE")
    emscripten = notices().split("emscripten-core — ", 1)[1].split("NumPy — ", 1)[0]
    text = "\n".join(file.read_text(encoding="utf8") for file in files) + "\nemscripten-core — " + emscripten
    link = f'<a download="OptoMech-licenses.txt" style="color:inherit" href="data:text/plain;charset=utf-8;base64,{encode(text.encode())}">Licenses</a>'
    page = page.replace("</header>", link + "</header>")
    script = (HERE / "inspect_offline.js").read_text(encoding="utf8")
    data_json = json.dumps(data).replace("<", r"\u003c")
    page = page.replace('<script type="module" src="./inspect.js"></script>',
                        f'<script type="module">\nconst bundle={data_json};\n{script}\n{ui}\n</script>')
    target = ROOT / "dist/OptoMech-Optics.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(page, encoding="utf8")
    print(target)


if __name__ == "__main__":
    build()
