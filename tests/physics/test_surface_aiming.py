"""Physical stop targeting with real refraction, coordinate changes and obscuration."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.sequential.exchange import Face, System
from optomech.sequential.surfaces import SurfaceTrace


def _system(*optics, distance=math.inf):
    return System("aim", 4.0, [550.0], [Face(thickness=distance), *optics, Face()], aiming="iterative")


def test_window_exact_aiming_and_phase():
    # Refraction shifts every ray equally. The paraxial stop depth is 6/1.5.
    system = _system(Face(thickness=6, material=1.5), Face(stop=True, semi_diameter=2, thickness=20))
    trace = SurfaceTrace(system, 9)
    angle = math.radians(25.0)
    delta = 4 * math.tan(angle) - 6 * math.tan(math.asin(math.sin(angle) / 1.5))
    points = np.array([[0, 0], [0, 1], [-1, 0], [0.35, 0.75]])
    info = trace.aim(0, (25.0, 0.0), points)
    assert info["converged"].all() and np.all(info["iterations"] > 0)
    assert not info["recovered"].any()
    np.testing.assert_allclose(info["entrance_xy_mm"], points * 2 + [delta, 0], atol=3e-12, rtol=0)
    np.testing.assert_allclose(info["stop_xy_mm"], points * 2, atol=3e-12, rtol=0)
    rows = trace.sample(0, (25.0, 0.0), points)
    assert np.all(rows[:, 8] == 0)
    np.testing.assert_allclose(rows[:, :2], points * 2 + [20 * math.tan(angle), 0], atol=3e-12, rtol=0)
    np.testing.assert_allclose(rows[:, 6] - rows[0, 6], 2 * points[:, 0] * math.sin(angle), atol=3e-12, rtol=0)


@pytest.mark.parametrize("field", [(0, 85), (-85, 0), (80, -80)])
def test_grazing_window_curved_stop(field, monkeypatch):
    # All paraxial starts miss this small sphere. A plane refraction and
    # index-matched stop give a closed-form inverse including stop sag.
    system = _system(
        Face(thickness=6, material=1.5),
        Face(radius=5, stop=True, semi_diameter=0.5, thickness=20, material=1.5),
    )
    trace = SurfaceTrace(system, 1031)
    slopes = np.tan(np.deg2rad(field))
    sec = math.hypot(*slopes, 1)
    incident = slopes / sec
    transmitted = incident / 1.5
    cosine = math.sqrt(1 - transmitted @ transmitted)
    refracted_slopes = transmitted / cosine
    points = np.array([[0, 0], [1, 0], [0, -1], [-0.3, 0.7]])
    target = 0.5 * points
    sag = 5 - np.sqrt(25 - np.sum(target**2, axis=1, keepdims=True))
    front = target - (6 + sag) * refracted_slopes
    offsets = front + 4 * slopes
    info = trace.aim(0, field, points)
    assert info["recovered"].all() and (info["status"] == "success").all()
    assert (info["initial_status"] == "invalid_launch").all()
    assert (info["first_failed_surface"] == 2).all()
    np.testing.assert_allclose(info["entrance_xy_mm"], offsets, atol=2e-12, rtol=0)
    np.testing.assert_allclose(info["stop_xy_mm"], target, atol=1e-12, rtol=0)
    rows = trace.sample(0, field, points)
    assert (rows[:, 8] == 0).all()
    np.testing.assert_allclose(rows[:, :2], front + 26 * refracted_slopes, atol=2e-12, rtol=0)
    opl = offsets @ incident - trace.launch * sec + 1.5 * 26 / cosine
    np.testing.assert_allclose(rows[:, 6], opl, atol=3e-12, rtol=0)

    def block(batch, workers):
        monkeypatch.setenv("OPTOMECH_NUM_THREADS", str(workers))
        report = trace.trace([field], batch_size=batch, detailed=False, geometry_only=False)
        return report["by_source"]["source_1"]

    row = block(7, 1)
    assert row == block(1031, 4)
    assert row["hits"] == row["aiming"]["recovered"] == 1031


def test_finite_aiming_curved_stop():
    system = _system(Face(stop=True, semi_diameter=2, radius=5, thickness=20), distance=10.0)
    trace = SurfaceTrace(system, 1)
    xy = np.array([[0.8, 0.6], [0, 0.2], [0, 0]])
    hits = 2 * xy
    sag = 5.0 - np.sqrt(25.0 - np.sum(hits**2, axis=1, keepdims=True))
    origin = np.array([-10 * math.tan(math.radians(8.0)), 0.0])
    slopes = (hits - origin) / (sag + 10)
    rows = trace.sample(0, (8.0, 0.0), xy)
    assert np.all(rows[:, 8] == 0)
    np.testing.assert_allclose(rows[:, :2], origin + 30 * slopes, atol=1e-11, rtol=0)
    np.testing.assert_allclose(rows[:, 2:4] / rows[:, 4:5], slopes, atol=1e-12, rtol=0)


def test_aim_transformed_stop_and_clip_earlier_aperture():
    system = _system(
        Face(semi_diameter=1.0, thickness=5.0),
        Face(stop=True, semi_diameter=2.0, decenter_mm=[1.0, 0.0], tilt_deg=[0.0, 15.0, 0.0], thickness=5.0),
    )
    trace = SurfaceTrace(system, 3)
    xy = np.array([[-1, 0], [1, 0], [0, 0]])
    aim = trace.aim(0, (0.0, 0.0), xy)
    assert aim["converged"].all()
    np.testing.assert_allclose(aim["entrance_xy_mm"][:, 0], 1.0 + 2 * xy[:, 0] * math.cos(math.radians(15)), atol=1e-11)
    rows = trace.sample(0, (0.0, 0.0), xy)
    assert rows[0, 8] == 0
    assert rows[1, 8] == 1 and rows[1, 7] == 0


def test_aim_statistics_and_batched_irradiance():
    system = _system(Face(radius=15, material=1.5, thickness=6), Face(stop=True, semi_diameter=2, thickness=8))
    system.fields_deg = [[8.0, -6.0]]
    trace = SurfaceTrace(system, 1031)

    def block(batch):
        return trace.trace(None, batch_size=batch, detailed=False, geometry_only=False)["by_source"]["source_1"]

    row = block(7)
    assert row == block(1024)
    assert row["hits"] == row["aiming"]["converged"] == 1031
    assert row["aiming"]["max_iterations"] >= 2
    assert row["aiming"]["max_residual_mm"] <= 2e-12
    image = trace.irradiance(batch_size=256, size_mm=[20, 20])
    assert image["selected_power"] == pytest.approx(row["power"])


def test_unreachable_stop_and_invalid_samples():
    # Three collimated rays cannot propagate backwards to a stop behind the launch plane.
    system = _system(Face(thickness=-25), Face(stop=True, semi_diameter=1.0, thickness=30))
    trace = SurfaceTrace(system, 3)
    row = trace.trace(None, batch_size=3, detailed=True, geometry_only=False)["by_source"]["source_1"]
    assert row["missed"] == row["aiming"]["failed"] == 3
    assert row["hits"] == row["power"] == 0
    assert np.all(row["rays"][:, 8] == 4)
    failed = trace.aim(0, (0, 0), [[0, 0]])
    assert failed["status"][0] == "invalid_launch"
    assert failed["first_failed_surface"][0] == 2
    assert not failed["recovered"][0]
    with pytest.raises(SceneError, match="unit pupil"):
        trace.sample(0, (0.0, 0.0), [[0.8, 0.8]])
    with pytest.raises(SceneError, match="semi_diameter"):
        SurfaceTrace(_system(Face(stop=True, thickness=1.0)), 1)
