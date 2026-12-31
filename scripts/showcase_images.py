"""Render the README and documentation scenes to PNG images by driving the viewer in Chrome.

    uv run --no-project --with playwright --with pillow python scripts/showcase_images.py [NAME ...]

Use --screenshots-only to leave the scientific plots unchanged. The beam expander
only needs the full viewer image. The spectrometer has additional views.
Output in examples/showcase/images/:

    NAME_3d.png          the viewer with Properties and Analysis open
    NAME_bench.png       the bench alone in perspective, without the viewer's panels
    NAME_iso.png         the bench alone without perspective (the viewer's Iso view), grid and labels off
    NAME_schematic.png   the schematic alone: the optics and each source's chief and edge rays on the table plane
    NAME_<figure>.png    the measurements the scene is about, by the commands its header gives

It starts `optomech view SCENE` on a free port and steps through it in headless Chrome (the installed one:
Playwright's `channel="chrome"`, so nothing is downloaded). The viewer's "Vendor bodies" switch stays on, so the
hardware is drawn from the vendor's CAD files where the cache has them (`optomech fetch`; the committed pictures
were made with every file there) and from the engine's own part models where it does not. `--models` turns the
switch off: the bench is then drawn from the part models alone, the same on any machine, and written beside the
others as NAME_3d_models.png and NAME_bench_models.png (no Iso or schematic picture then).

Playwright and Pillow are not dependencies of the package (`--with` brings them for this run only), which is why this
lives in scripts/ and not in optomech/.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOWCASE = ROOT / "examples" / "showcase"
W, H, SCALE = 1280, 1024, 2

SCENES: dict[str, dict] = {
    "beam_expander": {"scene": ROOT / "examples/beam_expander.yaml", "select": "M1", "view": "iso"},
    "confocal_spectrometer": {"scene": SHOWCASE / "confocal_spectrometer.yaml",
                              "select": "grating", "view": "persp", "figures": {
        "lines": ["optomech", "irradiance", "{scene}", "spectrum", "--rays", "20000", "--size-mm", "14.131", "1.38",
                  "--bins", "1024", "100", "--png", "{png}"]}},
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def viewer(scene: Path, port: int) -> subprocess.Popen:
    proc = subprocess.Popen(["uv", "run", "optomech", "view", str(scene), "--no-browser", "--port", str(port)], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"the viewer did not start: {proc.stderr.read().decode()[-500:]}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc
        time.sleep(0.3)
    proc.terminate()
    raise SystemExit(f"the viewer did not open port {port} in 120 s")


def settle(page) -> None:
    # Mesh loading continues even while the Layers tab is hidden.
    page.wait_for_function("""() => document.querySelector('#tree .tree-i')
        && document.getElementById('busy').hidden
        && !document.getElementById('bodyNote').textContent.includes('loading')
        && document.getElementById('collisionStatus').hidden""", timeout=600000)
    page.mouse.move(2, 2)
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def zoom_perspective(page) -> None:
    # The default perspective leaves a wide margin around the breadboard.
    stage = page.locator("#stage").bounding_box()
    page.mouse.move(stage["x"] + stage["width"] / 2, stage["y"] + stage["height"] / 2)
    for _ in range(2):
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(100)
    settle(page)


def shoot(name: str, cfg: dict, out: Path, port: int, models: bool) -> list[Path]:
    written = []
    tag = "_models" if models else ""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        page.goto(f"http://localhost:{port}/")
        settle(page)
        # Hardware and ghost controls are available in physical views.
        page.evaluate("window.__viewer.setView('persp')")
        page.click('[data-tab="layers"]')
        if models:
            page.uncheck("#vendorBodies")
        page.uncheck("#ghostRays")
        if name == "beam_expander":
            page.check("#labelsOn")
        page.click('[data-tab="scene"]')
        page.evaluate("view => window.__viewer.setView(view)", cfg["view"])
        page.evaluate("name => window.__viewer.select({kind:'element', name})", cfg["select"])
        page.click('[data-tab="inspect"]')
        # Expose the angle field and both camera centroids in the walkthrough.
        handle = page.locator('.bottomDock [data-side="bottom"] .splitter').bounding_box()
        x, y = handle["x"] + 40, handle["y"] + 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y - 155, steps=4)
        page.mouse.up()
        page.locator("#readouts").evaluate("el => el.scrollIntoView({block:'start'})")
        settle(page)
        if cfg["view"] == "persp":
            zoom_perspective(page)
        print(name, page.locator("#bodyNote").text_content(), file=sys.stderr)
        path = out / f"{name}_3d{tag}.png"
        page.screenshot(path=str(path))
        written.append(path)

        if name == "confocal_spectrometer":
            page.evaluate("window.__viewer.select(null)")
            page.click('[data-tab="layers"]')
            page.uncheck("#sourcesOn")
            # Give both README images the same canvas, independent of the dock layout.
            page.add_style_tag(content="""
                #stage { position:fixed; inset:0; z-index:100; }
                #hint, #stage #axisKey, #scalebar { display:none; }
            """)
            page.set_viewport_size({"width": 1320, "height": 840})
            views = [("persp", "bench")]
            if not models:
                views.extend([("iso", "iso"), ("schematic", "schematic")])
            for view, suffix in views:
                page.evaluate("view => window.__viewer.setView(view)", view)
                settle(page)
                if view == "persp":
                    zoom_perspective(page)
                path = out / f"{name}_{suffix}{tag}.png"
                page.locator("#stage").screenshot(path=str(path))
                written.append(path)
        browser.close()
    return written


def figures(name: str, cfg: dict, out: Path) -> list[Path]:
    written = []
    scene = cfg["scene"].relative_to(ROOT)
    for what, args in cfg.get("figures", {}).items():
        path = out / f"{name}_{what}.png"
        path.unlink(missing_ok=True)  # the commands write a new file only
        cmd = ["uv", "run", *(a.format(scene=scene, png=path) for a in args)]
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if done.returncode or not path.exists():
            raise SystemExit(f"{' '.join(cmd)} failed: {(done.stdout or done.stderr)[-500:]}")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="*", help=f"scenes to render (default all: {', '.join(SCENES)})")
    p.add_argument("--screenshots-only", action="store_true", help="skip measurement plots")
    p.add_argument("--models", action="store_true", help="draw the engine's part models instead of the vendor's "
                   "CAD bodies, as NAME_3d_models.png and NAME_bench_models.png")
    p.add_argument("-o", "--out", type=Path, default=SHOWCASE / "images")
    a = p.parse_args(argv)
    unknown = set(a.names) - set(SCENES)
    if unknown:
        raise SystemExit(f"no showcase scene named {sorted(unknown)}: there are {sorted(SCENES)}")
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in a.names or SCENES:
        cfg = SCENES[name]
        port = free_port()
        proc = viewer(cfg["scene"], port)
        try:
            written = shoot(name, cfg, a.out, port, a.models)
        finally:
            proc.terminate()
            proc.wait(10)
        if not a.models and not a.screenshots_only:
            written += figures(name, cfg, a.out)
        for path in written:  # the same pixels in a smaller file
            Image.open(path).save(path, optimize=True)
        report[name] = [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in written]
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
