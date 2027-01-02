import io
import json
import urllib.request
import webbrowser
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from optomech import cli
from optomech.scene import SceneError
from optomech.view import workspace
from optomech.view.bench.editing import patch_scene
from optomech.view.documents import _SceneDoc


def test_packaged_workspace_reuse(tmp_path, monkeypatch):
    args = SimpleNamespace(port=8765, device="auto", rays=None, allow_large=False, no_browser=False, field_quality=None)
    config = dict(optomech=str(tmp_path.resolve()), device="auto", rays=None, allow_large=False)
    opened = []
    monkeypatch.setattr(cli, "sys", SimpleNamespace(frozen=True, stderr=io.StringIO()))
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open",
                        lambda *a, **kw: io.BytesIO(json.dumps(config).encode()))
    assert cli._workspace_port(args, tmp_path) == 0  # pre-build-ID server
    config["build"] = "previous"
    assert cli._workspace_port(args, tmp_path) == 0
    args.port = 9001
    assert cli._workspace_port(args, tmp_path) == 9001
    assert not opened
    config["build"] = workspace.BUILD_ID
    assert cli._workspace_port(args, tmp_path) is None
    assert opened == ["http://localhost:9001"]
    args.field_quality = "fast"
    assert cli._workspace_port(args, tmp_path) is None
    assert opened[-1] == "http://localhost:9001/?field_quality=fast"


def test_change_home(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "_home_file", lambda: tmp_path / "config" / "designs-home")
    library = workspace.Workspace(tmp_path / "old")
    folder = tmp_path / "new home"
    folder.mkdir()
    (folder / "test.yaml").touch()
    library.set_home(str(folder))
    assert workspace.default_workspace() == folder
    assert library.listing()["designs"][0]["file"] == "test.yaml"
    with pytest.raises(SceneError):
        library.set_home(str(tmp_path / "missing"))
    assert library.root == workspace.default_workspace() == folder


def test_spectral_source_roundtrip(tmp_path):
    text = (Path(__file__).parents[2] / "examples/clipped_beam.yaml").read_text()

    def change(scene, value):
        return patch_scene(scene, dict(group="sources", name="lamp", changes={"wavelength_nm": value}))

    lines = [488, 532, 640]
    path = tmp_path / "source.yaml"
    path.write_text(change(text, lines))
    data = _SceneDoc(path, None, "cpu").current()
    assert len(data["sources"]) == 1
    assert data["sources"][0]["wavelength_nm"] == lines
    assert data["sources"][0]["power"] == pytest.approx(1)
    assert {row[7] for row in data["schematic_rays"]} == {0}
    assert {row[6] for row in data["schematic_rays"]} == set(lines)
    assert yaml.safe_load(change(path.read_text(), 532)) == yaml.safe_load(text)
