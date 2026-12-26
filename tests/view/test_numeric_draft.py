"""Interactive numeric edits reuse the versioned parse and still agree with saving YAML."""

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.view import documents
from optomech.view.documents import _SceneDoc

SCENE = """# A * in a comment is not an alias.
sources:
  - {name: S, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 1, wavelength_nm: 633, rays: 24}
elements:
  - {name: D, type: monitor, position: [50, 0, 0], yaw_deg: 0, diameter: 4}
"""
MOVE = {"group": "elements", "name": "D", "changes": {"position": [55, 0, 0]}}


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "design.yaml"
    path.write_text(SCENE)
    return _SceneDoc(path, None, "cpu")


def test_multiple_edits_without_yaml_round_trip(doc, monkeypatch):
    version = doc.current()["version"]
    edits = {"op": "save", "entries": [
        MOVE,
        {"group": "sources", "name": "S", "changes": {"wavelength_nm": [532, 633], "diameter": 2, "rays": 24.0}},
        {**MOVE, "changes": {"yaw_deg": 0.01}},
    ]}

    def unexpected(*args):
        pytest.fail("a numeric preview parsed or patched YAML")

    with monkeypatch.context() as m:
        m.setattr(documents, "patch_scene", unexpected)
        m.setattr(documents, "load_yaml", unexpected)
        quick = doc.preview(edits, version, draw_rays=True, ray_budget=9)
        assert quick.res.rays_launched == 18
        full = doc.preview(edits, version, draw_rays=True)
        assert full.res.rays_launched == 48
        independent = doc.preview({"op": "save", "entries": [MOVE]}, version)
        assert independent.res.rays_launched == 24
        assert independent.scene.sources[0].diameter == 1
    assert doc.path.read_text() == SCENE
    assert doc.traced_at().scene.elements[0].position[0] == 50
    saved = doc.edit(edits, version)
    np.testing.assert_array_equal(doc.traced_at().res.seg_end, full.res.seg_end)
    assert doc.path.read_text().startswith("# A *")
    assert doc.preview({"op": "save", "entries": [MOVE]}, saved).res.rays_launched == 48


@pytest.mark.parametrize("changes", [
    {"position": [50, False, 0]}, {"yaw_deg": float("inf")}, {"name": "other"}, {"power": 2},
])
def test_bad_edits_keep_text_editor_validation(doc, changes):
    version = doc.current()["version"]
    request = {"op": "save", "entries": [{**MOVE, "changes": changes}]}
    with pytest.raises(SceneError) as preview:
        doc.preview(request, version)
    with pytest.raises(SceneError) as save:
        doc.edit(request, version)
    assert str(preview.value) == str(save.value)


def test_aliased_scene_remains_read_only(doc):
    doc.path.write_text(SCENE.replace("position: [0, 0, 0]", "position: &origin [0, 0, 0]")
                        .replace("position: [50, 0, 0]", "position: *origin"))
    version = doc.current()["version"]
    with pytest.raises(SceneError, match="aliases"):
        doc.preview({"op": "save", "entries": [MOVE]}, version, draw_rays=True, ray_budget=9)
