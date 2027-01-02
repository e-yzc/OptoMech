"""Capture the README and wiki screenshots from the current workspace.

    uv run --locked --with playwright==1.58.0 python scripts/docs/showcase_images.py

Requires Google Chrome.
Pass design names to capture a subset, or --out DIRECTORY to preview changes.
"""

import argparse
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import Page, expect, sync_playwright

from optomech.view.routes import _handler
from optomech.view.server import _LoopbackServer
from optomech.view.workspace import Workspace

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SHOWCASE = EXAMPLES / "showcase"
SHOTS = {
    "confocal_spectrometer": (SHOWCASE / "confocal_spectrometer.yaml", "confocal_workspace.png"),
    "cooke_triplet": (SHOWCASE / "cooke_triplet.yaml", "cooke_triplet.png"),
    "beam_expander": (EXAMPLES / "beam_expander.yaml", "beam_expander_3d.png"),
}


@contextmanager
def workspace(names):
    with TemporaryDirectory() as folder:
        for name in names:
            shutil.copy2(SHOTS[name][0], folder)
        handler = _handler(Workspace(Path(folder).resolve()), None, "auto", None, False)
        with _LoopbackServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()


def capture(page: Page, url: str, name: str, output: Path):
    page.add_init_script("localStorage.setItem('optomech.colors.1', JSON.stringify('Modern'))")
    page.goto(url)
    page.locator(".design").filter(has_text=f"{name}.yaml").first.click()
    editor = page.frame_locator("iframe")
    if name == "cooke_triplet":
        editor.get_by_text("Verify", exact=True).first.click()
        editor.get_by_text("Return to preview", exact=True).first.wait_for()
        editor.locator(".sectionTools select").last.select_option(label="Active only")
        expect(editor.locator(".spot svg")).to_have_count(9)
    else:
        beam = name == "beam_expander"
        editor.locator("#tree .tree-i").first.wait_for()
        editor.locator('#viewGroup [data-view="persp"]').click()
        editor.locator("#profileTarget").select_option(label="cam_transmitted" if beam else "spectrum")
        editor.locator("#profilePlots").wait_for()
        if beam:
            editor.locator('.tree-i[data-name="M1"]').dblclick()
        editor.locator("#busy").wait_for(state="hidden")
        editor.locator("#collisionStatus").wait_for(state="hidden")
        page.mouse.move(520, 365)
        page.mouse.wheel(0, -110 if beam else -120)
    page.mouse.move(920, 15)
    # Allow the camera and panel transitions to finish before capturing the WebGL canvas.
    page.wait_for_timeout(900)
    page.screenshot(path=output, animations="disabled")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=", ".join(SHOTS))
    parser.add_argument("-o", "--out", type=Path, default=SHOWCASE / "images")
    args = parser.parse_args()
    names = args.names or list(SHOTS)
    for name in names:
        if name not in SHOTS:
            parser.error(f"Unknown design {name!r}. Choose from {', '.join(SHOTS)}.")
    with workspace(names) as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for name in names:
            height = 900 if name == "confocal_spectrometer" else 990
            page = browser.new_page(viewport={"width": 1440, "height": height}, device_scale_factor=1.5)
            capture(page, url, name, args.out / SHOTS[name][1])
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
