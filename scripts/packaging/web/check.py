"""Offline file smoke test. Run with uv run --with playwright scripts/packaging/web/check.py chrome."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(engine):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome") if engine == "chrome" else getattr(pw, engine).launch()
        page = browser.new_page(color_scheme="light")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # WebKit's offline emulation also blocks file navigation. Block just network requests.
        page.route("http**://**", lambda route: route.abort())
        page.set_default_timeout(120_000)
        page.goto((Path(__file__).resolve().parents[3] / "dist/OptoMech.html").as_uri())
        assert page.locator("#brand").evaluate("e => getComputedStyle(e).fontFamily.includes('monospace')")
        assert page.locator("html").get_attribute("data-theme") == "Chicago95"
        page.emulate_media(color_scheme="dark")
        page.locator('html[data-theme="Carbon"]').wait_for()
        panel_color = page.locator("nav").evaluate("e => getComputedStyle(e).backgroundColor")
        assert panel_color == "rgb(24, 27, 31)"
        page.locator("#blank").click()
        page.locator("#browse").click()
        assert not page.locator("#examples").get_by_text("Cooke triplet").count()
        page.locator("#examples button").filter(has_text="Beam expander").click()
        copy = page.get_by_role("dialog", name="Beam expander")
        assert not copy.locator("select").count()
        assert copy.get_by_label("Design name").input_value() == "beam_expander"
        assert copy.get_by_role("button", name="Create copy").is_visible()
        copy.get_by_role("button", name="Cancel").click()
        page.locator("#blank").click()
        page.locator("#start").select_option("focus")
        page.locator("#name").fill("Focus")
        page.locator("#submit").click()
        viewer = page.frame_locator("iframe")
        viewer.locator('[data-side="right"] [data-tab="scene"].on').wait_for()
        assert viewer.locator("#tab-scene").evaluate("e => getComputedStyle(e.parentNode).backgroundColor") == panel_color
        viewer.locator('[data-side="right2"] [data-tab="monitors"].on').wait_for()
        assert viewer.locator('[data-side="right2"] [data-tab="analysis"]').is_visible()
        viewer.locator('[data-tab="tolerance"]').click()
        study = viewer.locator("#tab-tolerance")
        study.get_by_role("button", name="Run study").click()
        study.get_by_role("cell", name="2 / 2", exact=True).wait_for()
        viewer.locator('[data-tab="optimizer"]').click()
        active_view = viewer.locator('button[data-view][aria-pressed="true"]')
        assert active_view.get_attribute("data-view") == "schematic"
        viewer.locator("#openParts").click()
        assert "Saved scene" in viewer.locator("#partsReport").inner_text()
        viewer.locator("#partsReport button").click()
        lens = viewer.locator('.tree-i[data-name="L1"]')
        lens.hover()
        viewer.get_by_role("button", name="Hide L1", exact=True).click()
        viewer.locator("#sceneCategory").select_option("Hidden")
        assert lens.is_visible() and not viewer.locator('.tree-i[data-name="Camera"]').is_visible()
        viewer.get_by_role("button", name="Show L1", exact=True).click()
        viewer.locator("#sceneCategory").select_option("")
        lens.dblclick()
        viewer.locator('[data-tab="inspect"].on').wait_for()
        viewer.locator('[data-tab="layers"]').click()
        assert viewer.locator("#realSizes").is_visible()
        assert not viewer.locator("#hardwareOn").is_visible()
        viewer.locator('#viewGroup [data-view="persp"]').click()
        assert active_view.get_attribute("data-view") == "persp"
        assert not viewer.locator("#realSizes").is_visible()
        viewer.locator('[data-tab="scene"]').click()
        assert viewer.locator("#sourcesOn").is_checked() and not viewer.locator("#labelsOn").is_checked()
        source = viewer.locator(".label.src").first
        source.wait_for()
        assert source.evaluate("""e => getComputedStyle(e).color === getComputedStyle(
            document.querySelector('#tree [data-group="sources"] .tree-name')).color""")
        viewer.locator('[data-tab="analysis"]').click()
        viewer.locator("#powerResults .plane").first.wait_for()
        assert "Camera" in viewer.locator("#powerResults").inner_text()
        assert "Saved trace" in viewer.locator("#powerDraft").inner_text()
        viewer.locator("#readouts button").first.wait_for()
        assert "99%" in viewer.locator("#readouts").inner_text()
        assert not viewer.locator("#traceBar #readouts").count()
        viewer.locator("#metricOptions summary").click()
        viewer.locator('#metricChoices input[value="centroid"]').uncheck()
        assert "Centroid" not in viewer.locator("#readingDetails").inner_text()
        snap = viewer.locator("#snapBtn")
        assert snap.get_attribute("aria-pressed") == "true"
        page.keyboard.press("s")
        assert snap.get_attribute("aria-pressed") == "false"
        budget = viewer.locator("#rayCount")
        original = budget.inner_text()
        budget.click()
        viewer.locator("#budgetFields input").first.fill("840")
        viewer.locator("#rayBudget button[type=submit]").click()
        assert budget.inner_text() == "840 rays"
        viewer.locator("#undo").click()
        assert budget.inner_text() == original
        viewer.locator('[data-tab="scene"]').click()
        viewer.locator(".tree-i").filter(has_text="L1").first.click()
        viewer.locator('[data-tab="inspect"]').click()
        x = viewer.locator('#editor input[data-prop="position"]').first
        page.keyboard.press("Shift+m")
        viewer.locator("#moveX").fill("2.5")
        viewer.locator("#nudgeStep").fill("0.25")
        viewer.locator("#moveApply").click()
        assert x.input_value() == "52.5"
        # Mounting stays open for live checks. Only focused panel controls
        # should consume their own keys.
        viewer.locator("#mountTools").click()
        panel = viewer.get_by_role("dialog", name="Mounting")
        panel.get_by_role("button", name="Close mounting").press("ArrowRight")
        assert x.input_value() == "52.5"
        viewer.locator("#lockComponent").press("ArrowRight")
        assert x.input_value() == "52.75"
        viewer.locator("#lockComponent").press("l")
        assert x.is_disabled()
        panel.get_by_role("button", name="Close mounting").click()
        viewer.locator("#lockComponent").focus()
        page.keyboard.press("Delete")
        assert not viewer.locator("#deleteDialog").is_visible()
        page.keyboard.press("ArrowRight")
        assert x.input_value() == "52.75"
        viewer.locator("#undo").click()
        assert x.is_enabled()
        viewer.locator("#undo").click()
        viewer.locator("#undo").click()
        assert x.input_value() == "50"
        x.fill("60")
        viewer.locator("#add").click()
        viewer.locator("#partX").wait_for()
        assert viewer.locator("#partX").input_value() == "85", viewer.locator("#partX").input_value()
        viewer.locator("#partQuery").press("s")
        assert snap.get_attribute("aria-pressed") == "false"
        snap.click()
        assert snap.get_attribute("aria-pressed") == "true"
        viewer.locator("#partCancel").click()
        # The saved deletion is newer than the lens draft. Undo and redo must
        # cross that boundary without silently dropping the draft.
        def check_lens(x):
            viewer.locator('[data-tab="scene"]').click()
            viewer.locator('.tree-i[data-name="L1"]').click()
            viewer.locator('[data-tab="inspect"]').click()
            assert viewer.locator('#editor input[data-prop="position"]').first.input_value() == str(x)

        viewer.locator('[data-tab="scene"]').click()
        camera = viewer.locator('.tree-i[data-name="Camera"]')
        camera.click(button="right")
        viewer.locator("#componentMenu .danger").click()
        viewer.locator("#deleteConfirm").click()
        camera.wait_for(state="detached")
        check_lens(60)
        viewer.locator("#undo").click()
        camera.wait_for(state="attached")
        check_lens(60)
        viewer.locator("#undo").click()
        check_lens(50)
        viewer.locator("#redo").click()
        check_lens(60)
        viewer.locator("#redo").click()
        camera.wait_for(state="detached")
        check_lens(60)
        viewer.locator("#undo").click()
        camera.wait_for(state="attached")
        viewer.locator("#undo").click()
        check_lens(50)
        viewer.locator('[data-tab="scene"]').click()
        viewer.locator('.tree-i[data-name="Laser"]').click()
        page.keyboard.press("Backspace")
        viewer.get_by_text("Keep at least one source", exact=False).wait_for()
        assert viewer.locator("#deleteConfirm").is_disabled()
        viewer.locator("#deleteCancel").click()
        viewer.locator('[data-tab="layers"]').click()
        viewer.locator('[data-tab="analysis"]').click()
        viewer.locator('[data-tab="notes"]').click()
        for width in (1440, 1024, 801, 800, 650, 1024):
            page.set_viewport_size({"width": width, "height": 800})
            # Let the editor iframe process its media query and resize observers before measuring the docks.
            viewer.locator("#toolbar").evaluate(
                "el => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))"
            )
            for side, tab in (("right", "layers"), ("right2", "analysis"), ("bottom", "notes")):
                assert viewer.locator(f'[data-side="{side}"] [data-tab="{tab}"].on').is_visible()
            for selector in ("#toolbar", "#traceBar", ".dockTabs:visible"):
                bar = viewer.locator(selector).first
                assert bar.evaluate("e => e.scrollWidth <= e.clientWidth && e.clientHeight < 44")
        page.set_viewport_size({"width": 1280, "height": 800})
        viewer.locator("#moreTools").click()
        viewer.locator("#keys").click()
        search = viewer.get_by_role("searchbox", name="Find a command")
        search.fill("schematic")
        search.press("Enter")
        assert not viewer.locator("#commands").is_visible()
        assert active_view.get_attribute("data-view") == "schematic"
        viewer.locator('#axisKey [data-plane="top"]:visible').click()
        viewer.locator('#axisKey .cubeFace.active[data-plane="bottom"]').wait_for()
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
        viewer.locator('[data-tab="analysis"]').click()
        viewer.locator("#readouts button").first.wait_for()
        assert "99%" not in viewer.locator("#readouts").inner_text()
        assert not viewer.locator('#metricChoices input[value="centroid"]').is_checked()
        with page.expect_download() as saved:
            page.get_by_role("button", name="Export YAML", exact=True).click()
        assert saved.value.suggested_filename == "Focus.yaml"
        assert "Camera" in saved.value.path().read_text()
        close = page.get_by_role("button", name="Close Focus.yaml")
        check_lens(50)
        x.fill("55")
        close.click()
        page.locator("#cancelExit").click()
        assert x.input_value() == "55"
        x.fill("")
        close.click()
        page.locator("#saveExit").click()
        page.locator("#closeError").wait_for()
        assert x.input_value() == ""
        page.locator("#discardExit").click()
        design = page.locator(".design").filter(has_text="Focus.yaml")
        design.click()
        check_lens(50)
        x.fill("65")
        close.click()
        page.locator("#saveExit").click()
        close.wait_for(state="detached")
        design.click()
        check_lens(65)
        page.locator("#lensDesign").click()
        page.locator("#name").fill("Objective")
        page.locator("#submit").click()
        lens = page.frame_locator('iframe[title="Objective.yaml"]')

        def insert_rows(rows):
            lens.get_by_role("button", name="Insert rows…", exact=True).click()
            for i, values in enumerate(rows, 1):
                for column, value in zip(("Radius", "Thickness", "Medium"), values, strict=True):
                    lens.get_by_label(f"{column} row {i}", exact=True).fill(value)
            lens.get_by_role("button", name="Insert rows", exact=True).click()

        insert_rows([("50", "4", "N-BK7"), ("-25", "2", "N-SF5"), ("-80", "78", "Air")])
        lens.locator(".grid").get_by_text("N-SF5", exact=False).wait_for()
        page.locator("#benchBuilder").click()
        page.locator('iframe[title="Focus.yaml"]:not([inert])').wait_for()
        page.locator("#lensDesign").click()
        lens.locator(".grid").get_by_text("N-SF5", exact=False).wait_for()
        picker = page.locator("#studioDialog")
        bench = page.frame_locator('iframe[title="Focus.yaml"]')
        page.locator("#designStudio").click()
        for theme in ("Chicago95", "Modern", "Solarized Light", "Everforest", "Gruvbox Light", "Rosé Pine Dawn", "Carbon"):
            picker.get_by_role("button", name=theme, exact=True).click()
            for document in (page, bench, lens):
                assert document.locator("html").get_attribute("data-theme") == theme
        picker.get_by_role("button", name="Modern", exact=True).click()
        picker.get_by_role("button", name="Apply").click()
        lens.get_by_label("Surface type S1", exact=True).select_option("Conic")
        lens.locator(".grid tbody tr").nth(1).locator("td").nth(7).get_by_text("-1.0000").wait_for()
        optimize = lens.get_by_role("button", name="Optimize", exact=True).first
        optimize.click()
        lens.get_by_role("button", name="+ Variables", exact=True).click()
        lens.get_by_label("Vary R1", exact=True).check()
        lens.get_by_role("button", name="Apply variables", exact=True).click()
        lens.get_by_label("R1 lower").fill("39")
        lens.get_by_label("Solver", exact=True).select_option("projected")
        lens.get_by_label("Weight 1", exact=True).fill("27")
        lens.get_by_label("Merit function", exact=True).select_option("1")
        lens.get_by_label("Custom expression", exact=True).fill("worst + 0.01 * track")
        page.get_by_role("button", name="Close Objective.yaml").click()
        page.locator("#saveExit").click()
        page.locator('iframe[title="Objective.yaml"]').wait_for(state="detached")
        page.reload()
        assert page.locator("html").get_attribute("data-theme") == "Modern"
        page.locator(".design").filter(has_text="Objective.yaml").click()
        lens.locator(".grid").get_by_text("N-SF5", exact=False).wait_for()
        assert lens.get_by_label("Surface type S1", exact=True).input_value() == "Conic"
        optimize.click()
        assert lens.get_by_label("Solver", exact=True).input_value() == "projected"
        assert lens.get_by_label("R1 lower").input_value() == "39"
        assert lens.get_by_label("Custom expression", exact=True).input_value() == "worst + 0.01 * track"
        lens.get_by_label("Merit function", exact=True).select_option("0")
        assert lens.get_by_label("Weight 1", exact=True).input_value() == "27"
        lens.locator(".grid tbody tr").nth(3).locator("td").nth(3).locator("button").click()
        insert_rows([("50", "3", "N-BK7"), ("", "45", "Air")])
        lens.get_by_label("Surface type S5", exact=True).wait_for()
        lens.get_by_role("button", name="+ Surface", exact=True).click()
        lens.get_by_label("Surface type S6", exact=True).wait_for()
        assert lens.locator(".grid td:nth-child(7) .tag").all_text_contents() == ["A1", "A1", "A1", "A4", "A4", "A6"]
        page.locator("#library").click()
        page.locator("#lens").click()
        page.locator("#browse").click()
        page.locator("#examples button").filter(has_text="Cooke triplet").click()
        assert not page.locator("#examples").get_by_text("Beam expander").count()
        page.locator("#submit").click()
        triplet = page.frame_locator('iframe[title="cooke_triplet.yaml"]')
        triplet.get_by_label("Surface type S6", exact=True).wait_for()
        # Hit counts alone do not detect a webview dropping the painted points.
        plot = triplet.locator(".spot.on svg")
        plot.locator('path:last-child:not([d=""])').wait_for(state="attached")
        assert triplet.locator(".spot svg").count() == 9
        assert plot.screenshot() != plot.screenshot(style=".spot svg path:last-child { visibility:hidden }")
        assert not errors, errors
        print(engine, "passed offline trace, preview, edit, undo/redo, reload and export")
        browser.close()


if __name__ == "__main__":
    check(sys.argv[1] if sys.argv[1:] else "chromium")
