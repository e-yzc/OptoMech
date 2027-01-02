"""A pick, the ray inspector and the stored note must all identify the same geometric branch."""

import pytest
import yaml
from physics_bench import CHIEF_ONLY, det

from optomech.view import server as viewer
from optomech.view.shared import notes


def _document(path, elements, *, polarized=False):
    source = {**CHIEF_ONLY, "polarization": "unpolarized"} if polarized else CHIEF_ONLY
    path.write_text(yaml.safe_dump({"sources": [source], "elements": elements}))
    return viewer._SceneDoc(path, None, "auto")


def _splitter(r):
    return [{"name": "BS", "type": "beamsplitter", "position": [100, 0, 0], "yaw_deg": 135,
             "diameter": 25, "reflectance": r}, det(200, name="T"), det(100, 100, axis=(0, 1, 0), name="R")]


def _pin(doc, branch, bounce=1):
    ray = {"id": 0, "bounce": bounce, "t": 0.25, "branch": branch}
    return viewer._edit_notes(doc, {"op": "create", "note": {"anchor": {"ray": ray}}}, None,
                              doc.current()["version"])


@pytest.mark.parametrize("polarized", [False, True])
def test_ray_notes_use_the_picked_branch_in_both_views_and_after_reopening(tmp_path, polarized):
    path = tmp_path / "split.yaml"
    doc = _document(path, _splitter(0.5), polarized=polarized)
    payload = doc.current()
    trace = doc.traced_at()
    inspector = viewer.ray_path(trace.scene, trace.res, 0)["segments"]
    assert len(inspector) == (6 if polarized else 3)
    assert len(payload["seg_branch"]) == len(payload["segments"]) == 3
    keys = {s["element"]: s["branch"] for s in inspector}
    assert keys["BS"] is None and keys["T"] and keys["R"] and keys["T"] != keys["R"]
    for (_, surface, _bounce), key in zip(payload["seg_info"], payload["seg_branch"], strict=True):
        assert key == keys[trace.scene.traced_surfaces[surface].element]
    assert _pin(doc, None, bounce=0)["point_mm"] == [25, 0, 0]  # coincident s and p copies are one line
    for name, point in (("R", [100, 25, 0]), ("T", [125, 0, 0])):
        saved = _pin(doc, keys[name])
        assert saved["point_mm"] == point and saved["anchor"]["ray"]["branch"] == keys[name]
    reopened = viewer._SceneDoc(path, None, "auto")
    assert [n["at_mm"] for n in viewer._notes_for(reopened, None)] == [[25, 0, 0], [100, 25, 0], [125, 0, 0]]
    for bad in (None, "0" * 32, "invalid"):
        with pytest.raises(notes.NoteError, match="branch"):
            _pin(reopened, bad)
    # Prune the reflected child. Its pin stays at the last saved point, never on the surviving transmission.
    pruned = _document(path, _splitter(0), polarized=polarized)
    _, reflected, transmitted = viewer._notes_for(pruned, None)
    assert reflected["orphaned"] and reflected["at_mm"] == [100, 25, 0]
    assert not transmitted["orphaned"] and transmitted["at_mm"] == [125, 0, 0]


def test_legacy_split_note_keeps_its_saved_position_when_the_branch_is_unknown(tmp_path):
    doc = _document(tmp_path / "split.yaml", _splitter(0.5))
    notes.write(doc.notes_path, doc.path.name, [{"id": "n1", "text": "old", "point_mm": [100, 35, 0],
                                                 "anchor": {"ray": {"id": 0, "bounce": 1, "t": 0.35}}}])
    placed = viewer._notes_for(doc, None)[0]
    assert placed["orphaned"] and placed["at_mm"] == [100, 35, 0]


@pytest.mark.parametrize("offset, slope", [(4e-5, 0), (0, 4e-8), (4e-7, 0)])
def test_nearly_coincident_launches_keep_their_own_ray_notes(tmp_path, offset, slope):
    # Just one of two rays passes a mirror's edge. Rounding the launch before matching moved the note
    # from the long ray going to the detector to the short one ending at the mirror.
    path = tmp_path / "edge.yaml"
    source = dict(name="src", type="rays", wavelength_nm=633, position=[0, 0, 0], axis=[1, 0, 0],
                  launch=[dict(direction=[0, 0, 1]), dict(offset=[offset, 0, 0], direction=[slope, 0, 1])])
    mirror = dict(name="M", type="mirror", diameter=1, yaw_deg=180, position=[5, -0.5 + (offset + 5 * slope) / 2, 0])
    path.write_text(yaml.safe_dump(dict(sources=[source], elements=[mirror, det(100)])))
    doc = viewer._SceneDoc(path, None, "auto")
    ray = dict(id=1, bounce=0, t=0.50004)
    viewer._edit_notes(doc, {"op": "create", "note": {"anchor": {"ray": ray}}}, None, doc.current()["version"])
    for opened in (doc, viewer._SceneDoc(path, None, "auto")):
        note, = viewer._notes_for(opened, None)
        assert not note["orphaned"] and "ray_now" not in note
        assert note["at_mm"][0] == pytest.approx(50.004)
    source["launch"].reverse()
    path.write_text(yaml.safe_dump(dict(sources=[source], elements=[mirror, det(100)])))
    moved, = viewer._notes_for(viewer._SceneDoc(path, None, "auto"), None)
    assert moved["ray_now"] == 0 and moved["at_mm"][0] == pytest.approx(50.004)


def test_one_propagating_diffraction_order_cannot_take_anothers_note(tmp_path):
    def grating(order):
        return [{"name": "G", "type": "grating", "position": [100, 0, 0], "axis": [1, 0, 0], "diameter": 20,
                 "lines_per_mm": 600, "reflects": False,
                 "orders": [{"order": order, "efficiency": 0.5}, {"order": 4, "efficiency": 0.5}]},
                det(200, diameter=200)]

    path = tmp_path / "grating.yaml"
    doc = _document(path, grating(0))  # order 4 is evanescent
    branch = doc.current()["seg_branch"][1]
    assert branch and _pin(doc, branch)["point_mm"] == [125, 0, 0]
    other = _document(path, grating(1))
    assert viewer._notes_for(other, None)[0]["orphaned"]
