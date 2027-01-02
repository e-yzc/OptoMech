"""Wedge payload vertices follow both traced planes in world coordinates and enclose the glass."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY

from optomech import scene_from_dict, trace
from optomech.view.bench.payload import build_payload


def _payload(kind, angle, azimuth):
    spec = {"name": "W", "type": kind, "position": [40, 1, 2], "axis": [3, 1, 2], "diameter": 20,
            "substrate": 1.5, "thickness": 4, "wedge_deg": angle, "wedge_azimuth_deg": azimuth,
            **({"transmittance": 0.8} if kind == "filter" else {})}
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [spec]})
    return scene.elements[0], build_payload(scene, trace(scene))["elements"][0]


@pytest.mark.parametrize(("kind", "sign", "angle", "azimuth"), [
    ("filter", 1, 5, 0), ("beamsplitter", -1, 5, 90), ("filter", 1, -2, 31), ("beamsplitter", -1, 2, 63),
])
def test_plate_mesh_follows_signed_wedge_and_coated_datum(kind, sign, angle, azimuth):
    element, drawn = _payload(kind, angle, azimuth)
    assert drawn["span"] == sorted([0, sign * 4])
    assert drawn["depth"] == sign * 4
    mesh = drawn["mesh"]
    points = np.array(mesh["positions"]).reshape(-1, 3)
    triangles = points[np.array(mesh["index"]).reshape(-1, 3)]
    n = mesh["coating_count"] // 3
    assert n >= 32 and len(triangles) == 4 * n
    # Only the two planar end faces meet the axis. The rim has constant radius at all heights.
    front, rear, rim = triangles[:n], triangles[n:2*n], triangles[2*n:]
    np.testing.assert_allclose(front[..., 2], 0)
    np.testing.assert_allclose(np.linalg.norm(rim[..., :2], axis=-1), 10)
    az = math.radians(azimuth)
    along = rear[..., 0] * math.cos(az) + rear[..., 1] * math.sin(az)
    np.testing.assert_allclose(rear[..., 2], sign * (4 + math.tan(math.radians(angle)) * along))
    surface = element.surfaces[1]
    world = rear @ drawn["frame"] + drawn["position"]
    np.testing.assert_allclose((world - surface.origin) @ surface.frame[2], 0, atol=1e-12)
    # Outward winding gives a positive signed volume. A linear slope cancels over a centred polygon.
    a, b, c = triangles.transpose(1, 0, 2)
    volume = np.sum(a * np.cross(b, c)) / 6
    assert volume == pytest.approx(4 * n * 10**2 * math.sin(math.tau / n) / 2)


@pytest.mark.parametrize(("kind", "sign"), [("filter", 1), ("beamsplitter", -1)])
def test_parallel_substrate_keeps_the_nominal_profile(kind, sign):
    _, drawn = _payload(kind, 0, 0)
    assert drawn["mesh"] is None
    assert drawn["span"] == sorted([0, sign * 4])
    assert drawn["profile"][-1] == [0, sign * 4]
