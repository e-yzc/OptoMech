"""Viewer code revisions and document revisions have independent lifetimes."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from optomech.view import assets, reload
from optomech.view.workspace import Workspace


def test_module_discovery_and_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "STATIC", tmp_path)
    (tmp_path / "index.html").write_text("first")
    (tmp_path / "bench").mkdir()
    before = assets.revision()
    (tmp_path / "unrelated.yaml").write_text("private")
    (tmp_path / "bench/link.js").symlink_to(tmp_path / "unrelated.yaml")
    assert assets.revision() == before
    (tmp_path / "bench/component.js").write_text("export const component = true")
    assert assets.revision() != before
    assert list(assets.interface_files()) == ["/component.js"]
    (tmp_path / "lens").mkdir()
    (tmp_path / "lens/component.js").touch()
    with pytest.raises(ValueError, match="Duplicate viewer asset"):
        assets.interface_files()
    (tmp_path / "lens/component.js").unlink()
    (tmp_path / "inline").mkdir()
    (tmp_path / "index.html").write_text("<!-- @include panel.html -->\n// @include events.js")
    (tmp_path / "inline/panel.html").write_text("<button></button>")
    before = assets.revision()
    (tmp_path / "inline/events.js").write_text("start();")
    assert assets.revision() != before
    assert assets.page_source("index.html") == "<button></button>\nstart();"


def test_worker_handoff_keeps_both_stacks_until_external_change(tmp_path):
    library = Workspace(tmp_path)
    file = library.create({"name": "Lens"})["file"]
    doc = library.document(file)
    version = doc.current()["version"]
    for diameter in [3, 4]:
        version = doc.edit({"op": "edit", "group": "sources", "name": "Laser",
                            "changes": {"diameter": diameter}}, version)
    version = doc.edit({"op": "undo"}, version)
    saved = reload.histories([doc])[str(doc.path)]
    fresh = Workspace(tmp_path).document(file)
    reload.restore(fresh, saved)
    assert fresh.current()["version"] == version
    assert fresh.undo == doc.undo and fresh.redo == doc.redo
    fresh.edit({"op": "redo"}, version)
    assert fresh.current()["sources"][0]["diameter"] == 4
    other = Workspace(tmp_path).document(file)
    reload.restore(other, saved)
    assert not other.undo and not other.redo


def test_measurement_identity_and_deletion_history_across_reopen(tmp_path):
    library = Workspace(tmp_path)
    file = library.create({"name": "Focus", "template": "focus"})["file"]
    doc = library.document(file)
    data = doc.current()
    nested = tmp_path / "another"
    nested.mkdir()
    shutil.copy(doc.path, nested / file)
    assert Workspace(nested).document(file).current()["editor"]["design_id"] != data["editor"]["design_id"]
    version = doc.edit({"op": "delete", "names": ["L1"]}, data["version"])
    doc.release_trace()
    entry = {"id": version, "names": ["L1"]}
    assert library.document(file).current()["editor"]["deletions"] == [entry]
    version = doc.edit({"op": "undo"}, version)
    saved = json.loads(json.dumps(reload.histories([doc])))[str(doc.path)]
    fresh = Workspace(tmp_path).document(file)
    reload.restore(fresh, saved)
    editor = fresh.current()["editor"]
    assert editor["design_id"] == data["editor"]["design_id"]
    assert editor["restored"] == [entry["id"]] and not editor["deletions"]
    fresh.edit({"op": "redo"}, version)
    editor = fresh.current()["editor"]
    assert editor["deletions"] == [entry] and not editor["restored"]


def test_wait_for_stable_python_and_keep_last_working_server(monkeypatch):
    code = {"server.py": 1}
    monkeypatch.setattr(reload, "_sources", lambda: code.copy())
    watcher = reload.Watcher()
    results = iter((1, 0))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], next(results)))
    code["server.py"] = 2
    assert not watcher.ready() and not watcher.ready() and not watcher.ready()
    code["server.py"] = 3
    assert not watcher.ready() and watcher.ready()


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer module checks")
def test_interface_watcher_waits_for_stable_assets_and_retries_deferred_reload():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
let attempts = 0;
const check = interfaceWatcher(() => attempts++);
for (const token of ['initial','initial','','temporary','initial','new']) await check(token);
assert.equal(attempts,0);
await check('new');
assert.equal(attempts,1);
await check('new');
assert.equal(attempts,2);
"""
    subprocess.run(["node", "--input-type=module"], input=script, text=True, check=True)


def test_pages_and_modules_resolve_local_assets():
    published = assets.interface_files()
    sources = {name: assets.page_source(name) for name in ("index.html", "home.html", "lens.html")}
    sources.update({url: path.read_text(encoding="utf8") for url, path in published.items() if url.endswith(".js")})
    for source, text in sources.items():
        for filename in re.findall(r"""['"]\./([\w-]+\.(?:js|css))['"]""", text):
            assert "/" + filename in published, (source, filename)
