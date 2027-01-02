"""Moving an optic can reuse geometry while keeping the saved bench and other drafts isolated."""

from pathlib import Path

import numpy as np
import pytest

from optomech.engine.trace import ghost_orders, trace
from optomech.scene import SceneError, scene_from_dict, set_rays
from optomech.scene.yaml_input import load_yaml
from optomech.view.bench import document_trace
from optomech.view.documents import _SceneDoc

EXAMPLES = Path(__file__).parents[2] / "examples"


def move(name, **changes):
    return {"group": "elements", "name": name, "changes": changes}


def test_prepared_poses_match_full_build_and_do_not_share_mutable_geometry(tmp_path, monkeypatch):
    path = tmp_path / "test.yaml"
    path.write_text("fresnel: {ghost_order: 1}\n" + (EXAMPLES / "beam_expander.yaml").read_text())
    doc = _SceneDoc(path, 50, "cpu")
    version = doc.current()["version"]
    saved = doc.traced_at()
    quick = doc.preview({"op": "save", "entries": [move("L1", position=[52, 0, 75])]}, version,
                        draw_rays=True, ray_budget=9)
    assert quick.res.rays_launched == 9
    quick.scene.elements[1].mount.clear()
    quick.scene.elements[1].surfaces[0].curvature = 0
    quick.scene.elements[0].edge.origin = (1, 2, 3)
    quick.scene.table["corner"][0] = 1
    edits = [move("L1", position=[51, 0, 75]), move("L1", axis=[1, .001, 0]), move("M1", yaw_deg=135.1)]
    raw = load_yaml(path.read_text())
    for edit in edits:
        next(e for e in raw["elements"] if e["name"] == edit["name"]).update(edit["changes"])
    expected = scene_from_dict(raw)
    set_rays(expected, 50)
    full = trace(expected, device="cpu", ghost_order=ghost_orders(expected))
    with monkeypatch.context() as patch:
        def unexpected(*args):
            pytest.fail("rebuilt the bench during a pose-only preview")

        patch.setattr(document_trace, "scene_from_dict", unexpected)
        patch.setattr("optomech.scene.derive.scene_from_dict", unexpected)
        draft = doc.preview({"op": "save", "entries": edits}, version, draw_rays=True)
    assert draft.scene == expected
    assert draft.scene.sources[0].preview_pupil is None
    assert draft.res.rays_launched == 50
    np.testing.assert_array_equal(draft.res.seg_end, full.seg_end)
    np.testing.assert_array_equal(draft.res.ghost_segments["end"], full.ghost_segments["end"])
    assert saved.scene.elements[0].position == (50, 0, 75)
    assert saved.scene.table == expected.table
    assert saved.draft_base == load_yaml(path.read_text())


def test_mixed_edits_and_new_versions_do_not_reuse_stale_poses(tmp_path):
    path = tmp_path / "test.yaml"
    path.write_bytes((EXAMPLES / "achromat.yaml").read_bytes())
    doc = _SceneDoc(path, 20, "cpu")
    version = doc.current()["version"]
    move_lens = move("doublet", position=[52, 0, 0])
    doc.preview({"op": "save", "entries": [move_lens]}, version)
    source = {"group": "sources", "name": "red", "changes": {"wavelength_nm": 640}}
    request = {"op": "save", "entries": [source, move("focus", diameter=6)]}
    mixed = doc.preview(request, version)
    assert mixed.scene.sources[-1].wavelength_nm == 640
    assert mixed.scene.elements[-1].diameter == 6
    assert mixed.scene.elements[0].position == (50, 0, 0)
    version = doc.edit(request, version)
    after = doc.preview({"op": "save", "entries": [move_lens]}, version)
    assert after.scene.sources[-1].wavelength_nm == 640
    assert after.scene.elements[-1].diameter == 6
    assert after.scene.elements[0].position == (52, 0, 0)


def test_explicit_launches_reaim_at_each_new_pose(tmp_path):
    path = tmp_path / "aim.yaml"
    path.write_text("""sources:
  - name: aimed
    type: rays
    position: [0, 0, 0]
    axis: [0, 0, 1]
    wavelength_nm: 500
    aim: {target: D}
    launch: [{target_xy: [0, 0]}, {target_xy: [1, 0]}]
elements:
  - {name: D, type: detector, diameter: 10, position: [0, 0, 20], axis: [0, 0, 1]}
""")
    doc = _SceneDoc(path, 100, "cpu")
    version = doc.current()["version"]
    for x in (2, -3):
        request = {"op": "save", "entries": [move("D", position=[x, 0, 20])]}
        draft = doc.preview(request, version, draw_rays=True, ray_budget=9)
        assert draft.res.rays_launched == 2
        np.testing.assert_allclose(draft.res.detector_hits["D"]["x"], [0, 1], atol=1e-12)
        np.testing.assert_allclose(draft.res.seg_end[0], [x, 0, 20], atol=1e-12)


@pytest.mark.parametrize(("example", "edit", "message"), [
    ("cage_stack", move("fold_upper", position=[151, 0, 120]), "same x,y"),
    ("worst_field", move("camera", position=[0, 0, 15]), "optimize"),
    ("beam_expander", move("L1", axis=[0, 0, 0]), "axis"),
])
def test_preview_preserves_placement_validation(tmp_path, example, edit, message):
    path = tmp_path / "test.yaml"
    path.write_bytes((EXAMPLES / f"{example}.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    with pytest.raises(SceneError, match=message):
        doc.preview({"op": "save", "entries": [edit]}, version)
