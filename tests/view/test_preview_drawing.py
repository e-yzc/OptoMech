"""Fast drawing paths preserve the inspector's JSON and launch geometry."""

import json
from pathlib import Path

import numpy as np
import pytest

from optomech.engine.trace import trace
from optomech.scene import load_scene
from optomech.view.bench import payload
from optomech.view.documents import _SceneDoc

EXAMPLES = Path(__file__).parents[2] / "examples"


def test_quick_fibre_preview_keeps_single_ray_chief_probes(tmp_path):
    path = tmp_path / "fiber.yaml"
    path.write_bytes((EXAMPLES / "fiber_confocal.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    edit = {"group": "sources", "name": "fiber_in", "changes": {"wavelength_nm": 781}}
    draft = doc.preview({"op": "save", "entries": [edit]}, doc.current()["version"], draw_rays=True, ray_budget=9)
    assert draft.scene.paraxial_coupling
    assert draft.res.rays_launched == 9
    assert draft.res.rays_traced == 9 + 5
    assert set(draft.res.seg_ray) == set(range(9))


def test_physical_preview_skips_diagram_only(monkeypatch):
    scene = load_scene(EXAMPLES / "michelson.yaml")
    res = trace(scene, wave=False)
    both = payload.ray_payload(scene, res)
    assert both["schematic_rays"] and any(both["seg_branch"])
    monkeypatch.setattr(payload, "schematic_rays", lambda *args: pytest.fail("built diagram"))
    physical = payload.ray_payload(scene, res, schematic=False)
    assert physical.keys() == both.keys()
    for key, value in physical.items():
        if key.startswith("schematic_"):
            assert not value
        else:
            assert value == both[key]


def test_preview_cleaning_matches_recursive_json():
    scene = load_scene(EXAMPLES / "achromat.yaml")
    res = trace(scene, ghost_order=2)
    drawing = payload.ray_payload(scene, res)
    drawing["readouts"] = payload.detector_readouts(scene, res)
    drawing["hardware"] = {1: (np.int64(2), np.float32(3), np.nan)}
    for dirty in (False, True):
        if dirty:
            drawing["segments"][0][:2] = [np.inf, -np.inf]
            drawing["ghost_segments"][0][0] = np.nan
        cleaned = payload.clean_drawing(drawing)
        assert cleaned == payload._clean(drawing)
        json.dumps(cleaned, allow_nan=False)
