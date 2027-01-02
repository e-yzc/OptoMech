"""Hardware that stops rays: posts, mount openings, tilted front plates, camera bodies, sensors, obstacles, the table."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, CLAMP, STACK, TABLE, bench, camera, det, lens, mirror, mounted_scene, run

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.parts.materials import refractive_index


def test_beam_blocked_by_a_post_is_reported():
    out = bench([lens("L", 50), lens("high", 150, z=110.0, post="TR50/M", post_holder="PH50/M"), det(300)])
    stop = next(d for d in out["diagnostics"] if "stopped by the post of 'high' (TR50/M)" in d)
    # what the two uncoated faces of 'L' pass on: (1 - R)^2, R = ((n - 1) / (n + 1))^2 for N-BK7 at 633 nm
    n = refractive_index("N-BK7", np.array([0.633], dtype=np.float64)).item()
    passed = 100 * (1 - ((n - 1) / (n + 1)) ** 2) ** 2
    assert stop.startswith(f"1 rays ({passed:.1f}% of the launched power)") and "chief ray of 'src'" in stop
    assert out["detectors"]["det"]["rays"] == 0 and out["blocked"][0]["role"] == "post"
    assert out["chief_rays"]["src"][-1]["stopped_by"] == "the post of 'high' (TR50/M)"
    # without blocking the ray goes on to the detector and only the chief-ray check speaks up
    scene = mounted_scene([lens("L", 50), lens("high", 150, z=110.0, post="TR50/M", post_holder="PH50/M"),
                           {"name": "det", "type": "detector", "position": [300, 0, 75], "axis": [1, 0, 0], "diameter": 20}])
    free = summarize(scene, trace(scene, block=False))
    assert free["detectors"]["det"]["rays"] == 1 and any("passes through the post of 'high'" in d for d in free["diagnostics"])


def test_a_tilted_front_plate_clips_where_its_bore_edge_is():
    # The KM100 front plate turns with the mirror by p about the mirror centre; the mirror face sits 1 mm behind the
    # plate's front face (6 mm mirror, 7 mm seat). In the plate's frame a ray launched along +x at height h above the
    # axis is at h / cos p - tan p where it meets the front face and at h / cos p on the mirror. Below the axis the
    # 24 mm bore stops it at the front face once h <= -(12 cos p - sin p); an upright box would stop it only at
    # h <= -12. Above the axis the mirror's 21.59 mm clear aperture comes first: the reflected ray leaves the plate at
    # h / cos p + tan p < 12, so the plate never touches it.
    p = math.radians(3.0)
    edge = 12 * math.cos(p) - math.sin(p)  # 11.931 mm

    def run_at(h):
        out = bench([mirror(pitch=3.0)], height=75.0 + h)
        bezel = any("land on the housing of 'M'" in d for d in out["diagnostics"])
        return [b["piece"] for b in out["blocked"] if b["element"] == "M"], bezel

    assert run_at(-edge - 0.02) == (["front"], False)
    assert run_at(-11.95) == (["front"], False)  # inside the upright bore, outside the tilted one
    assert run_at(-edge + 0.02) == ([], True)  # through the bore, onto the mirror's bezel
    assert run_at(10.795 * math.cos(p) - 0.01) == ([], False)  # reflected inside the clear aperture, out through the bore
    assert run_at(edge + 0.02) == ([], True)
    # level, the mount is one upright box
    assert [b["role"] for b in bench([mirror()], height=75.0 - 12.02)["blocked"]] == ["mount"]
    assert bench([mirror()], height=75.0 - 11.98)["blocked"] == []


@pytest.mark.parametrize("yaw, pitch", [(0.0, 0.00057), (0.0, 2.0), (0.0, -2.0), (30.0, 0.0), (-20.0, 1.5)])
def test_a_turned_laser_box_lets_its_whole_beam_out(yaw, pitch):
    """The box turns with its source, so its front face is the plane the rays start on. It used to stay level: a
    pitch of 0.00057 deg (0.01 mrad) put half the beam's starting points inside it and stopped 100 of 200 rays."""
    from optomech import mechanics

    src = {"name": "src", "type": "collimated", "position": [0, 0, 75], "yaw_deg": yaw, "pitch_deg": pitch,
           "diameter": 4, "rays": 200, "wavelength_nm": 633, "body": {"size": [100, 40, 40]}}
    y, p = math.radians(yaw), math.radians(pitch)
    u = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p))
    end = [300 * c + o for c, o in zip(u, src["position"])]
    det_ = {"name": "det", "type": "detector", "position": end, "axis": list(u), "diameter": 20}
    scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": [det_]})
    box = next(s for s in mechanics.build(scene)["shapes"] if s.role == "laser")
    ex = mechanics.frame(box)[0]
    assert [c + 50 * e for c, e in zip(box.center, ex)] == pytest.approx(src["position"], abs=1e-9)  # front face centre
    assert ex == pytest.approx(u, abs=1e-12)
    out = summarize(scene, trace(scene))
    assert out["detectors"]["det"]["rays"] == 200 and not [d for d in out["diagnostics"] if "laser" in d], out["diagnostics"]


# ---------------------------------------------------------------- rectangular sensors, cameras, platform mounts


def test_rectangular_sensor_collects_the_strip_of_a_round_beam():
    # A uniform round beam of radius R = 5 on a sensor wider than the beam and 2h = 6 tall: the part of the
    # disc with |y| <= h is (2 / pi) * (asin(k) + k * sqrt(1 - k^2)) of it, with k = h / R.
    src = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 10.0,
           "wavelength_nm": 633, "rays": 20000}
    out = run([{"name": "cam", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0], "size": [20, 6], "pixel_um": 5.0}], source=src)
    k = 3.0 / 5.0
    expected = 2 / math.pi * (math.asin(k) + k * math.sqrt(1 - k * k))
    assert out["detectors"]["cam"]["power"] == pytest.approx(expected, abs=2e-3)
    assert out["elements"]["cam"]["rays_clipped"] == 20000 - out["detectors"]["cam"]["rays"]
    assert any("20 x 6 mm sensor of 'cam'" in d for d in out["diagnostics"])
    assert out["detectors"]["cam"]["rms_radius_px"] == pytest.approx(out["detectors"]["cam"]["rms_radius_mm"] / 0.005, rel=1e-3)


def test_rectangular_sensor_edges_are_where_the_size_says():
    def hit(y, z):
        src = {**CHIEF_ONLY, "position": [0, y, z], "wavelength_nm": 633}
        out = run([{"name": "cam", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0], "size": [8, 2]}], source=src)
        return out["detectors"]["cam"]["rays"]

    # width 8 lies in the table plane (y here), height 2 is vertical (z)
    assert hit(3.9, 0.9) == 1 and hit(4.1, 0.0) == 0 and hit(0.0, 1.1) == 0 and hit(-3.9, -0.9) == 1
    with pytest.raises(SceneError, match="exactly one of 'diameter'"):
        run([{"name": "cam", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0], "size": [8, 2], "diameter": 5}])


# ---------------------------------------------------------------- hardware stops rays


def wide_beam(diameter, rays=20000, height=75.0):
    return {"name": "src", "type": "collimated", "position": [0, 0, height], "axis": [1, 0, 0], "diameter": diameter,
            "wavelength_nm": 633, "rays": rays}


def big_detector(x, height=75.0):
    return {"name": "det", "type": "detector", "position": [x, 0, height], "axis": [1, 0, 0], "diameter": 200}


def test_post_shadow_is_the_strip_it_covers():
    # A 12.7 mm post stands in a uniform round beam of radius 10 and crosses it top to bottom: it takes the
    # strip |y| <= 6.35, which is (2 / pi) * (asin(k) + k * sqrt(1 - k^2)) of the disc, with k = 0.635.
    # A 75 mm post in a 30 mm holder: the holder ends at z = 40 and the mount starts at z = 97.9, so between
    # z = 65 and 85 the beam meets nothing but the post.
    post_only = lens("high", 100, z=120.0, post="TR75/M")
    scene = scene_from_dict({"table": TABLE, "sources": [wide_beam(20.0)], "elements": [post_only, big_detector(300)]})
    out = summarize(scene, trace(scene))
    k = 6.35 / 10.0
    shadow = 2 / math.pi * (math.asin(k) + k * math.sqrt(1 - k * k))
    post = next(b for b in out["blocked"] if b["role"] == "post")
    assert post["power"] == pytest.approx(shadow, abs=3e-3) and post["element"] == "high"
    assert out["detectors"]["det"]["power"] == pytest.approx(1 - shadow, abs=3e-3)
    assert out["rays_blocked"] + out["detectors"]["det"]["rays"] == 20000


def test_mount_passes_only_its_clear_aperture():
    # A uniform beam of radius 13 meets a lens in an LMR1/M (22.9 mm clear aperture, 30.5 mm body):
    # everything outside the opening lands on the mount, so (11.45 / 13)^2 of the power gets through, less what the
    # two uncoated N-BK7 faces reflect (near normal incidence).
    scene = scene_from_dict({"table": TABLE, "sources": [wide_beam(26.0)], "elements": [lens("L", 50), big_detector(120)]})
    out = summarize(scene, trace(scene))
    through = (11.45 / 13.0) ** 2
    n = refractive_index("N-BK7", np.array([wide_beam(26.0)["wavelength_nm"] / 1000], dtype=np.float64)).item()
    faces = (1 - ((n - 1) / (n + 1)) ** 2) ** 2
    assert out["detectors"]["det"]["power"] == pytest.approx(through * faces, abs=3e-3)
    mount = next(b for b in out["blocked"] if b["role"] == "mount")
    assert mount["power"] == pytest.approx(1 - through, abs=3e-3) and mount["part"] == "LMR1/M"
    assert out["elements"]["L"]["rays_clipped"] == 0  # nothing slips past the edge of the glass any more
    assert any("stopped by the optic mount of 'L' (LMR1/M)" in d for d in out["diagnostics"])


def test_camera_body_stops_what_misses_the_sensor():
    def shot(dz):  # one ray, dz above the sensor centre; the sensor is 3.726 mm tall
        src = {**CHIEF_ONLY, "position": [0, 0, 75 + dz], "wavelength_nm": 633}
        scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": [camera()]})
        return summarize(scene, trace(scene))

    assert shot(1.0)["detectors"]["cam"]["rays"] == 1 and shot(1.0)["rays_blocked"] == 0
    inside_aperture = shot(5.0)  # through the 22.9 mm opening, past the sensor: it ends on the camera, not behind it
    assert inside_aperture["detectors"]["cam"]["rays"] == 0 and inside_aperture["blocked"][0]["role"] == "camera"
    assert inside_aperture["rays_escaped"] == 0
    on_the_housing = shot(15.0)
    assert on_the_housing["blocked"][0]["role"] == "camera"
    # the ray that lands on the housing stops at its front face, 9.04 mm before the sensor plane at x = 100
    assert on_the_housing["chief_rays"]["src"][-1]["to_mm"][0] == pytest.approx(100 - 1.54 - 14.99 / 2, abs=0.02)


def test_mirror_mount_lets_the_folded_beam_out():
    stack = {**STACK, "optic_mount": "KM100"}
    fold = {"name": "M", "part": "BB1-E02", "position": [100, 0, 75], "yaw_deg": 135, "mount": stack}
    up = {"name": "det", "type": "detector", "position": [100, 100, 75], "axis": [0, 1, 0], "diameter": 50}
    scene = scene_from_dict({"table": TABLE, "sources": [wide_beam(10.0, rays=2000)], "elements": [fold, up]})
    out = summarize(scene, trace(scene))
    # a 10 mm beam at 45 deg fits the 24 mm opening: all of it reaches the mirror and leaves again
    assert out["rays_blocked"] == 0 and out["detectors"]["det"]["power"] == pytest.approx(0.99)


def test_breadboard_stops_a_ray_aimed_at_it():
    src = {**CHIEF_ONLY, "position": [0, 0, 75], "axis": [1, 0, -1], "wavelength_nm": 633}
    scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": [big_detector(300)]})
    out = summarize(scene, trace(scene))
    assert out["blocked"][0]["role"] == "table" and out["chief_rays"]["src"][-1]["to_mm"] == pytest.approx([75, 0, 0], abs=1e-6)
    assert any("stopped by the breadboard (MB4560/M)" in d for d in out["diagnostics"])


def test_catalog_optics_pass_light_only_within_their_clear_aperture():
    # LA1509: 25.4 mm glass, 22.86 mm clear aperture. A 25 mm wide beam fills the bezel between the two.
    src = {**CHIEF_ONLY, "diameter": 25, "rays": 2000}
    lens_ = {"name": "L", "part": "LA1509", "position": [20, 0, 0], "axis": [1, 0, 0]}
    scene = scene_from_dict({"sources": [src], "elements": [lens_, det(25, diameter=60)]})
    el = scene.elements[0]
    assert el.clear_aperture == 22.86 and el.diameter == 25.4
    out = summarize(scene, trace(scene))
    stopped = out["elements"]["L"]["rays_stopped_by_housing"]
    # The rays fill the beam evenly, so the bezel takes the share of its area: 1 - (22.86 / 25)^2.
    assert stopped / src["rays"] == pytest.approx(1 - (22.86 / 25) ** 2, abs=0.01)
    assert out["detectors"]["det"]["rays"] + stopped == src["rays"]
    assert any("clear aperture (its bezel)" in d for d in out["diagnostics"])
    with pytest.raises(SceneError, match="larger than its diameter"):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [{"name": "M", "type": "mirror", "position": [10, 0, 0],
                                                                "yaw_deg": 135, "diameter": 10, "clear_aperture": 12}]})


def test_an_obstacle_stops_the_part_of_the_beam_it_covers():
    # A box over the beam where world y > 0.3: the rays launched there (sunflower pattern, ray i at radius
    # sqrt(i / (n - 1)) of the beam radius and angle i x golden angle, world y = its local x) are stopped by it.
    n, D = 400, 4.0
    src = {**CHIEF_ONLY, "diameter": D, "rays": n}
    golden = math.pi * (3 - math.sqrt(5))
    y = [math.sqrt(i / (n - 1)) * math.cos(i * golden) * D / 2 for i in range(n)]
    covered = sum(v > 0.3 for v in y)
    scene = scene_from_dict({"sources": [src], "elements": [det(100)],
                             "obstacles": [{"name": "wall", "center": [50, 5.3, 0], "size": [10, 10, 20]}]})
    out = summarize(scene, trace(scene), collisions="primitives")
    assert out["detectors"]["det"]["rays"] == n - covered
    assert out["blocked"][0]["element"] == "wall" and out["blocked"][0]["rays"] == covered
    assert out["obstacles"] == ["wall"]
    # turned 90 deg about z the same box now spans y in [0.3, 10.3] still (it is square): nothing changes
    turned = scene_from_dict({"sources": [src], "elements": [det(100)],
                              "obstacles": [{"name": "wall", "center": [50, 5.3, 0], "size": [10, 10, 20], "yaw_deg": 90}]})
    assert summarize(turned, trace(turned), collisions="primitives")["detectors"]["det"]["rays"] == n - covered
    with pytest.raises(SceneError, match="'size' must be three positive numbers"):
        scene_from_dict({"sources": [src], "elements": [], "obstacles": [{"name": "w", "center": [0, 0, 0], "size": [1, 0, 1]}]})
    with pytest.raises(SceneError, match="names must be unique"):
        scene_from_dict({"sources": [src], "elements": [det(100)],
                         "obstacles": [{"name": "det", "center": [0, 0, 0], "size": [1, 1, 1]}]})


def test_a_clamp_holder_rests_the_lens_on_its_arm_and_stops_what_passes_above_and_below():
    """LJ1567L1-A (30 mm along its upright curve, 32 mm along the cylinder) in CH1A: the bottom arm's top is the lens's
    bottom edge (75 - 15 mm), the post stands 11.05 + 16 mm to the right of the lens centre and 3.75 mm ahead of it,
    the top arm sits on the lens. A ray above or below the lens meets an arm."""
    from optomech import mechanics

    lens = {"name": "C", "part": "LJ1567L1-A", "position": [100, 0, 75], "axis": [1, 0, 0], "mount": CLAMP}
    scene = mounted_scene([lens])
    built = mechanics.build(scene)
    assert not built["diagnostics"] and built["assemblies"]["C"]["reachable"]
    arms = {s.piece: s for s in built["shapes"] if s.role == "mount"}
    bottom, top = arms["bottom arm"], arms["top arm"]
    assert bottom.center[2] + bottom.size[2] / 2 == pytest.approx(60.0) and top.center[2] - top.size[2] / 2 == pytest.approx(90.0)
    assert built["assemblies"]["C"]["post_position_mm"] == pytest.approx([100 + 3.746, -(11.049 + 16)], abs=1e-3)
    assert mechanics.describe(bottom) == "the bottom arm of the optic mount of 'C' (CH1A)"
    det = {"name": "d", "type": "detector", "position": [300, 0, 75], "axis": [1, 0, 0], "size": [60, 60]}
    for z, through in ((75.0, True), (94.0, False), (56.0, False), (89.0, True)):  # through, top arm, bottom arm, lens
        src = {**CHIEF_ONLY, "position": [0, 0, z], "wavelength_nm": 633}
        sc = scene_from_dict({"name": "bench", "table": TABLE, "sources": [src], "elements": [lens, det]})
        assert (summarize(sc, trace(sc), collisions="primitives")["detectors"]["d"]["rays"] == 1) == through, z
