"""Offline file smoke test. Run with uv run --with playwright scripts/web/check.py chrome."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(engine):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome") if engine == "chrome" else getattr(pw, engine).launch()
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # WebKit's offline emulation also blocks file navigation. Block just network requests.
        page.route("http**://**", lambda route: route.abort())
        page.set_default_timeout(120_000)
        page.goto((Path(__file__).resolve().parents[2] / "dist/OptoMech.html").as_uri())
        page.locator("#focus").click()
        page.locator("#name").fill("Focus")
        page.locator("#submit").click()
        viewer = page.frame_locator("iframe")
        viewer.locator("#readouts button").first.wait_for()
        assert "99%" in viewer.locator("#readouts").inner_text()
        result = page.evaluate("""async () => {
            const call = async (path, body) => {
                const r = await fetch('/design/Focus.yaml/api/' + path,
                    body ? {method:'POST',body:JSON.stringify(body)} : {});
                const data = await r.json();
                if (!r.ok || data.error) throw Error(data.error);
                return data;
            };
            const {version} = await call('scene');
            const edit = {group:'elements', name:'Camera', changes:{position:[200,50,75]}};
            const preview = await call('preview?version='+version,{entries:[edit],ray_quality:'quick'});
            const changed = await call('edit?version='+version, {op:'edit',...edit});
            const undo = await call('edit?version='+changed.version, {op:'undo'});
            await call('edit?version='+undo.version, {op:'redo'});
            return preview.readouts.detectors.Camera.power;
        }""")
        assert result == 0
        page.reload()
        page.get_by_text("Focus.yaml", exact=True).click()
        viewer.locator("#readouts button").first.wait_for()
        assert "99%" not in viewer.locator("#readouts").inner_text()
        with page.expect_download() as saved:
            page.get_by_text("Export YAML", exact=True).click()
        assert saved.value.suggested_filename == "Focus.yaml"
        assert "Camera" in saved.value.path().read_text()
        assert not errors, errors
        print(engine, "passed offline trace, preview, edit, undo/redo, reload and export")
        browser.close()


if __name__ == "__main__":
    check(sys.argv[1] if sys.argv[1:] else "chromium")
