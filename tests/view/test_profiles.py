"""The workbench samples passive planes and displays the power of the selected field."""

from pathlib import Path

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.view.bench.profiles import profile
from optomech.view.documents import _SceneDoc
from optomech.view.workspace import Workspace

EXAMPLES = Path(__file__).parents[2] / "examples"
PORT = {"op": "add", "type": "monitor", "name": "Port", "diameter": 10, "position": [100, -74, 75],
        "yaw_deg": -90, "pitch_deg": 0, "direction": "forward"}


def test_michelson_plane_records_fringes_and_leaves_the_camera_lit(tmp_path):
    path = tmp_path / "scene.yaml"
    path.write_bytes((EXAMPLES / "michelson_fringes.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    before = doc.current()
    doc.edit(PORT, before["version"])
    t = doc.traced_at()
    camera = before["report"]["detectors"]["cam"]
    after = t.payload["report"]["detectors"]["cam"]
    assert after["power"] == pytest.approx(camera["power"])
    assert after["wave"]["port_power"] == pytest.approx(camera["wave"]["port_power"], abs=2e-5)
    field = profile(t.scene, t.res, "Port", "HeNe", "forward", "field")
    wave = field["wave"]
    assert wave["paths"] == 2
    assert wave["visibility"] < .01
    assert wave["port_power"] == pytest.approx(.4374, abs=.001)
    # Local fringes remain visible even with near-zero integrated visibility.
    image = np.array(field["image"])
    cut = image[len(image) // 2]
    peaks = np.where((cut[1:-1] > cut[:-2]) & (cut[1:-1] > cut[2:]) & (cut[1:-1] > .15))[0]
    assert len(peaks) >= 3
    assert np.median(np.diff(peaks)) * field["size_mm"][0] / (len(cut) - 1) == pytest.approx(.60, abs=.04)


def test_monitor_direction_and_field_selection(tmp_path):
    path = tmp_path / "scene.yaml"
    path.write_bytes((EXAMPLES / "michelson.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.edit({**PORT, "position": [150, 0, 75], "yaw_deg": 0, "direction": "both"},
                       doc.current()["version"])
    t = doc.traced_at()
    with pytest.raises(SceneError, match="both directions"):
        profile(t.scene, t.res, "Port", None, "both", "field")
    for direction in ("forward", "backward"):
        field = profile(t.scene, t.res, "Port", None, direction, "field")
        assert field["direction"] == direction and field["power"] > 0
    doc.edit({"op": "direction", "name": "Port", "direction": "forward"}, version)
    t = doc.traced_at()
    with pytest.raises(SceneError, match="only forward"):
        profile(t.scene, t.res, "Port", None, "backward", "rays")


def test_geometric_monitor_can_enable_diffraction_and_resize(tmp_path):
    library = Workspace(tmp_path)
    doc = library.document(library.create({"name": "New"})["file"])
    version = doc.edit({"op": "add", "type": "monitor", "name": "M", "position": [25, 0, 75], "size": [6, 8]},
                       doc.current()["version"])
    t = doc.traced_at()
    rays = profile(t.scene, t.res, "M", None, "forward", "rays")
    assert rays["power"] == pytest.approx(1)
    assert np.max(rays["image"]) == pytest.approx(1)
    with pytest.raises(SceneError, match="no traced field"):
        profile(t.scene, t.res, "M", None, "forward", "field")
    version = doc.edit({"op": "edit", "group": "elements", "name": "M", "changes": {"size": [7, 9]}}, version)
    doc.edit({"op": "diffraction", "name": "Laser", "diffraction": True}, version)
    t = doc.traced_at()
    assert t.payload["elements"][0]["entry"]["size"] == [7, 9]
    assert np.max(profile(t.scene, t.res, "M", "Laser", "forward", "field")["image"]) == pytest.approx(1)
