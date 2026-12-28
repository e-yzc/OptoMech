"""A monitor measures and passes the light: put anywhere on a Gaussian source's axis it changes nothing the source
sends (the first surface that decides how its rays start is the first one that is not a monitor), and the ray power
through a free-space aperture far from the waist is the Gaussian's, 1 - exp(-2 a^2 / w(z)^2)."""

import math
from pathlib import Path

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, gaussian

from optomech import SceneError, load_scene, scene_from_dict, trace
from optomech.engine.trace import trace_many

LAMBDA_MM, W0, Z, A = 785e-6, 0.05, 100.0, 0.5  # wavelength, waist radius, aperture distance and radius (mm)

MONITOR = {"name": "probe", "type": "monitor", "position": [10, 0, 0], "axis": [1, 0, 0], "diameter": 4}
MIRROR = {**MONITOR, "name": "mirror", "type": "mirror", "axis": [-1, 0, 0]}
SCREEN = {**MONITOR, "name": "screen", "type": "detector", "position": [20, 0, 0]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("other", [MIRROR, {**MONITOR, "name": "second"}, {**MONITOR, "name": "stop", "type": "block"}])
def test_a_coincident_monitor_cannot_hide_another_hit_in_either_order(reverse, other):
    pair = [other, MONITOR] if reverse else [MONITOR, other]
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [*pair, SCREEN]})
    with pytest.raises(SceneError, match="coincident hits.*Move the monitor") as err:
        trace(scene, record_segments=False)
    assert "probe" in str(err.value) and other["name"] in str(err.value)


def test_the_indexed_search_rejects_a_monitor_within_the_self_hit_distance():
    # Direction changes what gets recorded. Even an unrecorded crossing consumes a bounce.
    probe = {**MONITOR, "direction": "backward", "position": [10 - 5e-10, 0, 0]}
    extra = [{**SCREEN, "name": f"far{i}", "position": [30 + i, 0, 0]} for i in range(8)]
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [MIRROR, *extra, probe]})
    with pytest.raises(SceneError, match="probe.*mirror.*coincident"):
        trace_many([scene_from_dict({"sources": [CHIEF_ONLY], "elements": [SCREEN]}), scene])


def test_a_gaussian_launch_cannot_step_over_a_mirror_at_a_monitor():
    scene = scene_from_dict({"sources": [gaussian(0.5, rays=200)], "elements": [MONITOR, MIRROR]})
    with pytest.raises(SceneError, match="probe.*mirror.*coincident"):
        trace(scene)


def test_a_monitor_at_an_obstacle_cannot_pass_light_into_the_obstacle():
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [MONITOR, SCREEN],
                             "obstacles": [{"name": "box", "center": [11, 0, 0], "size": [2, 2, 2]}]})
    with pytest.raises(SceneError, match="probe.*box.*coincident"):
        trace(scene)
    assert trace(scene, block=False).surface_hits == [1, 1]


def test_only_reachable_hits_within_both_openings_can_conflict():
    # A nearer detector absorbs the ray first. Without it, the ray passes through the hole in the mirror.
    nearer = {**SCREEN, "name": "near", "position": [5, 0, 0]}
    blocked = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [MONITOR, MIRROR, nearer]})
    assert trace(blocked).surface_hits == [0, 0, 1]
    annulus = {k: v for k, v in MIRROR.items() if k != "diameter"}
    annulus["aperture"] = {"annulus": [2, 4]}
    clear = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [MONITOR, annulus, SCREEN]})
    result = trace(clear)
    assert result.surface_hits == [1, 0, 1]
    assert result.surface_through == [0, 1, 0]
    assert result.through_power == [0, 1, 0]


def test_the_confocal_monitor_0_1_um_before_the_sample_leaves_the_mirror_active():
    scene = load_scene(Path(__file__).parents[2] / "examples" / "example_confocal.yaml")
    result = trace(scene, wave=False)
    sample = next(i for i, s in enumerate(scene.traced_surfaces) if s.name == "sample")
    assert result.surface_hits[sample] > 0
    assert np.all(result.detector_hits["sample_plane"]["dir"][:, 2] > 0)


def _hits(*monitors_at, z=Z, a=A):
    src = {"name": "g", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 785,
           "waist_diameter": 2 * W0}
    elements = [{"name": "det", "type": "detector", "position": [z, 0, 0], "axis": [1, 0, 0], "diameter": 2 * a}]
    for i, at in enumerate(monitors_at):
        elements.append({"name": f"m{i}", "type": "monitor", "position": [at, 0, 0], "axis": [1, 0, 0],
                         "diameter": 20})
    return trace(scene_from_dict({"sources": [src], "elements": elements}), wave=False).detector_hits["det"]


def test_a_monitor_anywhere_leaves_the_light_of_a_gaussian_source_alone():
    """z_R = 10 mm: monitors at 1 and 20 mm (inside 3 z_R) and 40 and 99 mm (beyond) give the very ray powers of no
    monitor, and the rays arrive where they did."""
    bare = _hits()
    z_r = math.pi * W0**2 / LAMBDA_MM
    w = W0 * math.sqrt(1 + (Z / z_r) ** 2)
    assert bare["power"].sum() == pytest.approx(1 - math.exp(-2 * A**2 / w**2), abs=0.01)  # 0.862
    for at in (1.0, 20.0, 40.0, 99.0):
        h = _hits(at)
        np.testing.assert_array_equal(h["ray"], bare["ray"])
        np.testing.assert_array_equal(h["power"], bare["power"])
        np.testing.assert_allclose(np.stack([h["x"], h["y"]]), np.stack([bare["x"], bare["y"]]), atol=1e-12)


def test_several_monitors_in_a_row_leave_the_light_of_a_gaussian_source_alone():
    """The axis ray steps from monitor to monitor: two or three of them give a detector of radius 0.05 mm at 40 mm
    (4 z_R) the very rays and powers of none (0.123 of the beam; 0.864 when the second step overshot)."""
    bare = _hits(z=40.0, a=0.05)
    for ats in ((18.0, 25.0), (10.0, 18.0, 25.0)):
        h = _hits(*ats, z=40.0, a=0.05)
        np.testing.assert_array_equal(h["ray"], bare["ray"])
        np.testing.assert_array_equal(h["power"], bare["power"])
        np.testing.assert_allclose(np.stack([h["x"], h["y"]]), np.stack([bare["x"], bare["y"]]), atol=1e-12)


def test_a_monitor_with_nothing_behind_it_sees_the_beam_across_its_width():
    # No surface behind the last monitor: the beam starts there, and a monitor of radius a takes 1 - exp(-2 a^2 / w^2).
    w0, a, z = 0.5, 0.25, 10.0
    scene = scene_from_dict({
        "sources": [{"name": "s", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0], "waist_diameter": 2 * w0,
                     "wavelength_nm": 633, "rays": 4000}],
        "elements": [{"name": "m", "type": "monitor", "position": [z, 0, 0], "axis": [1, 0, 0], "diameter": 2 * a}]})
    hits = trace(scene, wave=True).detector_hits["m"]
    w = w0 * math.sqrt(1 + (z * 633e-6 / (math.pi * w0 * w0)) ** 2)
    assert float(hits["power"].sum()) == pytest.approx(1 - math.exp(-2 * a * a / (w * w)), abs=0.01)
    assert float(np.hypot(hits["x"], hits["y"]).max()) > 0.9 * a


def test_monitors_only_start_the_beam_at_the_last():
    """Wide monitors before a narrow last one at 40 mm (4 z_R) and nothing behind: the beam starts at the last, as
    with that monitor alone, which then takes about 1 - exp(-2 a^2 / w(z)^2) of it (0.376)."""
    a, z = 0.1, 40.0

    def last(*before):
        elements = [{"name": f"m{i}", "type": "monitor", "position": [at, 0, 0], "axis": [1, 0, 0], "diameter": 20}
                    for i, at in enumerate(before)]
        elements.append({"name": "last", "type": "monitor", "position": [z, 0, 0], "axis": [1, 0, 0],
                         "diameter": 2 * a})
        scene = scene_from_dict({
            "sources": [{"name": "s", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0],
                         "waist_diameter": 2 * W0, "wavelength_nm": 785}],
            "elements": elements})
        result = trace(scene, wave=False)
        assert any("last monitor sets the launch distance" in msg for msg in result.notes)
        return result.detector_hits["last"]

    alone = last()
    w = W0 * math.sqrt(1 + (z * LAMBDA_MM / (math.pi * W0**2)) ** 2)
    assert float(alone["power"].sum()) == pytest.approx(1 - math.exp(-2 * a * a / (w * w)), abs=0.03)
    for before in ((18.0, 25.0), (10.0, 18.0, 25.0)):
        h = last(*before)
        np.testing.assert_array_equal(h["ray"], alone["ray"])
        np.testing.assert_array_equal(h["power"], alone["power"])
