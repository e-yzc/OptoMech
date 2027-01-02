"""Steering in the bench editor must solve the real outgoing branch without writing a scene."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech.scene import SceneError
from optomech.view.bench.alignment import align
from optomech.view.documents import _SceneDoc

EXAMPLES = Path(__file__).parents[3] / "examples"


def _run(tmp_path, scene, name, *, action="aim", motion="turn", **settings):
    path = tmp_path / "bench.yaml"
    text = (EXAMPLES / scene).read_text() if isinstance(scene, str) else yaml.safe_dump(scene)
    path.write_text(text)
    doc = _SceneDoc(path, None, "cpu")
    data = doc.current(defer_collisions=True)
    index = next(i for i, (_, k, _) in enumerate(data["seg_info"]) if k >= 0 and data["surface_elements"][k] == name)
    ray, _, bounce = data["seg_info"][index]
    request = dict(name=name, ray=ray, bounce=bounce, segment=data["segments"][index], action=action, motion=motion)
    try:
        return align(doc, {**request, **settings}, data["version"])["changes"]
    finally:
        assert path.read_text() == text
        assert not doc.undo


def _single(**spec):
    return {"sources": [dict(name="src", type="collimated", position=[0, 2, 0], axis=[1, 0, 0],
                             wavelength_nm=633, rays=1, diameter=1)],
            "elements": [dict(name="part", position=[60, 0, 0], diameter=20, **spec)]}


@pytest.mark.parametrize("radius", [120, -120])
def test_spherical_mirror_oblique_normal(tmp_path, radius):
    # Ray at y=2 intersects x=60-sag. A horizontal ray reflected there deflects
    # by twice the angle whose sine is 2/R. Start the mirror 2° out of alignment.
    sine = 2 / radius
    cosine = math.sqrt(1-sine**2)
    hit = np.array([60-radius*(1-cosine), 2, 0])
    target = hit + 50*np.array([2*sine**2-1, -2*sine*cosine, 0])
    scene = _single(type="mirror", radius=radius, yaw_deg=178)
    changes = _run(tmp_path, scene, "part", target=target.tolist())
    assert changes["yaw_deg"] == pytest.approx(180, abs=1e-5)
    assert changes["pitch_deg"] == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("port,target", [("reflected", "cam_reflected"), ("transmitted", "cam_transmitted")])
def test_cube_port(tmp_path, port, target):
    changes = _run(tmp_path, "beam_expander.yaml", "BS", port=port, target_name=target)
    assert changes["yaw_deg"] == pytest.approx(-45)


def test_fixed_base_double_angle_and_travel_limit(tmp_path):
    # Rotation by one degree changes reflected angle by two.
    target = [300-50*math.tan(math.radians(2)), 50, 75]
    changes = _run(tmp_path, "beam_expander.yaml", "M1", motion="tilt", target=target)
    assert changes == pytest.approx({"adjust_yaw_deg": 1, "adjust_pitch_deg": 0}, abs=1e-5)
    with pytest.raises(SceneError, match="reachable"):
        _run(tmp_path, "beam_expander.yaml", "M1", motion="tilt", target_name="cam_reflected")


def test_refractive_and_diffractive_paths(tmp_path):
    # Each solution is checked against the native trace before align() returns.
    lens = _run(tmp_path, "beam_expander.yaml", "L1", motion="shift", target=[100, 2, 75])
    assert 1.9 < lens["position"][1] < 2
    prism = _run(tmp_path, "prism_pair.yaml", "P1", target_name="P2")
    assert -32 < prism["yaw_deg"] < -31
    grating = _run(tmp_path, "spectrometer.yaml", "grating", target_name="camera_mirror")
    assert 20.8 < grating["yaw_deg"] < 20.9


def test_align_and_center(tmp_path):
    scene = _single(type="mirror", radius=120, yaw_deg=178)
    moved = _run(tmp_path, scene, "part", action="center", motion="shift")
    assert moved["position"] == pytest.approx([60, 2, 0])
    aligned = _run(tmp_path, scene, "part", action="align", incidence=30, azimuth=0)
    assert aligned["yaw_deg"] == pytest.approx(210)


def test_center_with_existing_xy_settings(tmp_path):
    scene = _single(type="lens", yaw_deg=0, r1=40, r2=".inf", thickness=4, material="fused silica")
    scene["sources"][0]["position"] = [0, .25, 74.8]
    scene["table"] = {"part": "GT-4560", "corner": [-112.5, -112.5]}
    scene["elements"][0].update(position=[100, 0, 75], diameter=25.4, clear_aperture=23,
                                mount=dict(optic_mount="GXY-25", post="GP-25", post_holder="GH-40", base="GB-60"),
                                adjust_x_mm=-.2, adjust_y_mm=.1)
    moved = _run(tmp_path, scene, "part", action="center", motion="xy")
    assert moved == pytest.approx({"adjust_x_mm": .25, "adjust_y_mm": -.2})
    scene["sources"][0]["position"][1] = .51
    with pytest.raises(SceneError, match="reachable"):
        _run(tmp_path, scene, "part", action="center", motion="xy")


def test_reject_unrelated_ray_and_obstruction(tmp_path):
    scene = _single(type="mirror", yaw_deg=135)
    with pytest.raises(SceneError, match="segment changed"):
        _run(tmp_path, scene, "part", segment=[0, 0, 1, 60, 0, 1, 633], target=[60, 50, 0])
    scene["elements"].append(dict(name="stop", type="detector", diameter=20, position=[60, 20, 0], yaw_deg=90))
    with pytest.raises(SceneError, match="blocks"):
        _run(tmp_path, scene, "part", target=[60, 50, 0])
