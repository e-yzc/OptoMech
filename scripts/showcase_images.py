"""Render the showcase scenes (examples/showcase/*.yaml) to PNG images by driving the viewer in Chrome.

    uv run --no-project --with playwright --with pillow python scripts/showcase_images.py [NAME ...]

For each scene it writes, to examples/showcase/images/:

    NAME_3d.png          the viewer with the bench in perspective and one element in the inspector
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
W, H, SCALE = 1600, 900, 2

# Per scene: what the inspector shows, how far the perspective view is turned from the viewer's own (pixels of a
# drag on the bench, right and down) and zoomed (wheel notches, in is negative), how far the bench is then moved
# clear of the viewer's switches for the picture that shows them (`pan`, pixels), and each figure's command (run with `uv run`, as the scene's header gives it).
# The pictures leave out the ghost reflections (the viewer's "Ghost rays" switch): faint fans off every lens face.
HIDE = ("#ghostRays",)
SCENES: dict[str, dict] = {
    "confocal_spectrometer": {"select": {"kind": "element", "name": "grating"}, "orbit": (0, 0), "zoom": -2,
                              "pan": (-30, 20), "figures": {
        "lines": ["optomech", "irradiance", "{scene}", "spectrum", "--rays", "20000", "--size-mm", "14.131", "1.38",
                  "--bins", "1024", "100", "--png", "{png}"]}},
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def viewer(scene: Path, port: int) -> subprocess.Popen:
    proc = subprocess.Popen(["uv", "run", "optomech", "view", str(scene), "--port", str(port)], cwd=ROOT,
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
    page.wait_for_function("() => getComputedStyle(document.getElementById('busy')).display === 'none'"
                           " && document.querySelectorAll('#tree .tree-i').length > 0"
                           " && !document.getElementById('toggles').innerText.includes('loading')", timeout=600000)
    page.wait_for_timeout(1500)  # meshes and labels


def shoot(name: str, cfg: dict, out: Path, port: int, models: bool) -> list[Path]:
    written = []
    tag = "_models" if models else ""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        page.goto(f"http://localhost:{port}/")
        settle(page)
        if models and page.is_checked("#vendorBodies"):
            page.uncheck("#vendorBodies")
            settle(page)
        for switch in HIDE:
            page.uncheck(switch)
        page.add_style_tag(content="#hint { display: none !important; }"
                                   " .bare #toolbar, .bare #toggles, .bare #scalebar { visibility: hidden !important; }")
        stage = page.evaluate("(() => { const r = document.getElementById('stage').getBoundingClientRect();"
                              " return [r.left, r.top, r.width, r.height]; })()")
        cx, cy = stage[0] + stage[2] / 2, stage[1] + stage[3] / 2

        def drag(by: tuple[int, int], button: str) -> None:
            if by[0] or by[1]:
                page.mouse.move(cx, cy)
                page.mouse.down(button=button)
                page.mouse.move(cx + by[0], cy + by[1], steps=12)
                page.mouse.up(button=button)

        def frame(orbit: tuple[int, int], zoom: int, pan: tuple[int, int]) -> None:
            drag(orbit, "left")
            page.mouse.move(cx, cy)
            for _ in range(abs(zoom)):
                page.mouse.wheel(0, 120 if zoom > 0 else -120)
                page.wait_for_timeout(60)
            drag(pan, "right")
            page.mouse.move(2, 2)  # no hover highlight
            page.wait_for_timeout(600)

        page.evaluate("window.__viewer.setView('persp')")
        page.wait_for_timeout(400)
        frame(cfg.get("orbit", (0, 0)), cfg.get("zoom", 0), (0, 0))

        page.evaluate("document.body.classList.add('bare')")
        path = out / f"{name}_bench{tag}.png"
        page.screenshot(path=str(path), clip={"x": stage[0], "y": stage[1], "width": stage[2], "height": stage[3]})
        written.append(path)
        page.evaluate("document.body.classList.remove('bare')")

        frame((0, 0), 0, cfg.get("pan", (0, 0)))
        if cfg.get("select"):
            page.evaluate(f"window.__viewer.select({json.dumps(cfg['select'])})")
            page.wait_for_timeout(500)
            settle(page)
        path = out / f"{name}_3d{tag}.png"
        page.screenshot(path=str(path))
        written.append(path)

        if not models:  # the two plain pictures: no panels, grid or labels
            page.evaluate("window.__viewer.select(null)")
            for switch in ("#gridOn", "#labelsOn", "#sourcesOn"):
                page.uncheck(switch)
                settle(page)
            page.evaluate("document.body.classList.add('bare')")
            for view in ("iso", "schematic"):
                page.evaluate(f"window.__viewer.setView('{view}')")
                page.wait_for_timeout(2500)
                page.mouse.move(2, 2)
                path = out / f"{name}_{view}.png"
                page.screenshot(path=str(path), clip={"x": stage[0], "y": stage[1], "width": stage[2],
                                                      "height": stage[3]})
                written.append(path)
        browser.close()
    return written


def figures(name: str, cfg: dict, out: Path) -> list[Path]:
    written = []
    scene = (SHOWCASE / f"{name}.yaml").relative_to(ROOT)
    for what, args in cfg["figures"].items():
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
        proc = viewer(SHOWCASE / f"{name}.yaml", port)
        try:
            written = shoot(name, cfg, a.out, port, a.models)
        finally:
            proc.terminate()
            proc.wait(10)
        if not a.models:
            written += figures(name, cfg, a.out)
        for path in written:  # the same pixels in a smaller file
            Image.open(path).save(path, optimize=True)
        report[name] = [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in written]
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
