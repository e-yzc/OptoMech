"""Live ray layers follow the optics without building a complete scene report."""

import json

import pytest

from optomech import scene_from_dict
from optomech.engine.trace import trace
from optomech.view.bench import payload


def _draw(rays, position, yaw):
    scene = scene_from_dict({
        "sources": [{"name": "laser", "type": "collimated", "diameter": 1, "position": [0, 0, 0],
                     "axis": [1, 0, 0], "wavelength_nm": 633, "rays": rays}],
        "elements": [{"name": "fold", "type": "mirror", "diameter": 10,
                      "position": [position, 0, 0], "yaw_deg": yaw}]})
    return payload.ray_payload(scene, trace(scene), max_rays=4)


def test_live_ray_layers_follow_a_mirror(monkeypatch):
    monkeypatch.setattr(payload, "summarize", lambda *a, **kw: pytest.fail("preview rebuilt report"))
    first = _draw(1, 40, 135)
    second = _draw(100, 70, 225)
    assert len(first["rays"]) == 1
    assert len(second["rays"]) == 4
    for data, x, sign in [(first, 40, 1), (second, 70, -1)]:
        json.dumps(data, allow_nan=False)
        assert "report" not in data and "elements" not in data
        physical = [row[:6] for row, (ray, _, _) in zip(data["segments"], data["seg_info"], strict=True)
                    if ray == 0]
        diagram = [row[:6] for row in data["schematic_rays"] if row[8] == 0]
        assert diagram == physical
        assert physical[0][3:] == [x, 0, 0]
        assert physical[1][4] * sign > 0
        assert len(data["schematic_fates"]) == len(data["schematic_rays"]) == 6
        assert len(data["seg_branch"]) == len(data["seg_fates"]) == len(data["segments"])
