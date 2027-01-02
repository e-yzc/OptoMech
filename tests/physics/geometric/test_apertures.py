"""Monitors, shaped apertures (area fractions of a uniform beam), lens edges, clear apertures of catalog optics."""

import math

import pytest
from physics_bench import CHIEF_ONLY, det, gaussian, run

from optomech import SceneError, scene_from_dict, trace

# ---------------------------------------------------------------- monitors, aperture shapes, lens edges


UNIFORM = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 20,
           "wavelength_nm": 633, "rays": 20000}


def test_monitor_records_the_beam_and_lets_it_pass():
    focus = [{"name": "L", "type": "ideal_lens", "position": [20, 0, 0], "axis": [1, 0, 0], "focal_length": 50, "diameter": 25},
             det(70)]
    monitor = {"name": "mon", "type": "monitor", "position": [10, 0, 0], "axis": [1, 0, 0], "diameter": 30}
    without, with_ = run(focus, source=UNIFORM), run([monitor, *focus], source=UNIFORM)
    assert with_["detectors"]["det"] == without["detectors"]["det"]
    mon = with_["detectors"]["mon"]
    assert mon["power"] == pytest.approx(1.0) and mon["mean_opl_mm"] == pytest.approx(10.0, abs=1e-12)
    assert mon["rms_radius_mm"] == pytest.approx(10 / math.sqrt(2), abs=2e-3)  # a uniform disc of radius a: a / sqrt(2)
    assert mon["collimated"]
    with pytest.raises(SceneError, match="no body"):
        scene_from_dict({"sources": [UNIFORM], "elements": [{**monitor, "part": "LA1509"}]})


@pytest.mark.parametrize("wave", [False, True])
def test_monitor_direction_selects_crossings_without_blocking_the_return(wave):
    mon = dict(name="mon", type="monitor", position=[10, 0, 0], axis=[1, 0, 0], diameter=30)
    mirror = dict(name="mirror", type="mirror", position=[20, 0, 0], axis=[-1, 0, 0], diameter=30)

    def read(**options):
        scene = scene_from_dict(dict(sources=[gaussian(0.5, rays=256)], elements=[dict(mon, **options), mirror]))
        return trace(scene, wave=wave, record_segments=False).detector_hits["mon"]

    both, incoming, outgoing = read(), read(direction="forward"), read(direction="backward")
    # Multiple wave paths can cause the tracer to expand unpolarized rays into two copies.
    assert both["power"].sum() == pytest.approx(2)
    assert incoming["power"].sum() == pytest.approx(1)
    assert outgoing["power"].sum() == pytest.approx(1)
    assert (incoming["dir"][:, 2] > 0).all()
    assert (outgoing["dir"][:, 2] < 0).all()
    assert incoming["opl"].max() < outgoing["opl"].min()
    assert read(direction="forward", axis=[-1, 0, 0])["opl"] == pytest.approx(outgoing["opl"])
    with pytest.raises(SceneError, match="direction"):
        read(direction="sideways")
    with pytest.raises(SceneError, match="direction"):
        read(type="detector", direction="forward")


def test_detector_takes_light_from_behind_without_counting_it():
    # The beam travels +x. Facing it, the detector counts all of it; turned round, its body takes the beam
    # and counts none, and nothing goes on to a second detector behind it. A monitor records either way.
    ahead = {**det(80, diameter=40), "name": "ahead"}
    facing = run([det(50, diameter=40), ahead], source=UNIFORM)
    assert facing["detectors"]["det"]["power"] == pytest.approx(1.0) and facing["detectors"]["ahead"]["rays"] == 0
    back = run([det(50, axis=(-1, 0, 0), diameter=40), ahead], source=UNIFORM)
    assert back["detectors"]["det"]["rays"] == 0 and back["detectors"]["ahead"]["rays"] == 0
    assert back["elements"]["det"]["rays_from_behind"] == UNIFORM["rays"]
    assert any("from behind" in d and "'det'" in d for d in back["diagnostics"])
    mon = {"name": "mon", "type": "monitor", "position": [50, 0, 0], "axis": [-1, 0, 0], "diameter": 40}
    assert run([mon, ahead], source=UNIFORM)["detectors"]["mon"]["power"] == pytest.approx(1.0)
    readings = run([dict(mon, direction="forward"), ahead], source=UNIFORM)["detectors"]
    assert readings["mon"]["rays"] == 0
    assert readings["ahead"]["power"] == pytest.approx(1.0)


@pytest.mark.parametrize("aperture, fraction", [
    ({"ellipse": [12, 6]}, 12 * 6 / 20**2),  # area pi a b against pi r^2
    ({"annulus": [8, 30]}, 1 - (8 / 20) ** 2),  # the hole passes, the ring takes the rest of the beam
    ({"rectangle": [10, 4]}, 10 * 4 / (math.pi * 10**2)),
    ({"polygon": [[0, 0], [9, 0], [0, 9]]}, 40.5 / (math.pi * 10**2)),
])
def test_shaped_aperture_takes_its_area_of_a_uniform_beam(aperture, fraction):
    out = run([{"name": "d", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0], "aperture": aperture}], source=UNIFORM)
    assert out["detectors"]["d"]["power"] == pytest.approx(fraction, abs=0.004)


def test_polygon_aperture_edges_are_where_its_corners_say():
    def hit(y, z):  # a detector along +x has local x = world y and local y = world z
        src = {**CHIEF_ONLY, "position": [0, y, z]}
        out = run([{"name": "d", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0],
                    "aperture": {"polygon": [[0, 0], [9, 0], [0, 9]]}}], source=src)
        return out["detectors"]["d"]["rays"]

    assert hit(1, 1) == 1 and hit(4.4, 4.4) == 1 and hit(4.6, 4.6) == 0 and hit(-0.1, 1) == 0 and hit(1, -0.1) == 0


def test_annulus_passes_light_through_its_hole():
    # A fold mirror at 45 deg with a 4 mm hole: seen along the beam the hole is an ellipse 4 by 4 cos 45 mm,
    # so it passes (2 x 2 cos 45) / 10^2 of a uniform 20 mm beam and the ring folds the rest.
    mirror = {"name": "M", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "aperture": {"annulus": [4, 30]}}
    folded = {**det(50, 50, axis=(0, 1, 0), diameter=40), "name": "folded"}
    ahead = {**det(80, diameter=40), "name": "ahead"}
    out = run([mirror, folded, ahead], source=UNIFORM)
    through = 2 * 2 * math.cos(math.radians(45)) / 10**2
    assert out["detectors"]["ahead"]["power"] == pytest.approx(through, abs=0.002)
    assert out["detectors"]["folded"]["power"] == pytest.approx(1 - through, abs=0.002)
    assert out["elements"]["M"]["rays_clipped"] == 0  # the hole is not a near miss


@pytest.mark.parametrize("hole", [5.0, 15.0])
def test_iris_counts_the_light_through_its_opening(hole):
    # A uniform beam of radius a = 10 through an iris (a block with an annulus) of hole radius b: the hole passes
    # (b/a)^2 of the power and the ring takes the rest; with b > a all of it passes, and that is no "not hit".
    # (An annulus is written as its two diameters.)
    iris = {"name": "iris", "type": "block", "position": [30, 0, 0], "axis": [1, 0, 0],
            "aperture": {"annulus": [2 * hole, 60]}}
    out = run([iris, det(60, diameter=40)], source=UNIFORM)
    a, n = UNIFORM["diameter"] / 2, UNIFORM["rays"]
    passed = min(hole / a, 1.0) ** 2
    el = out["elements"]["iris"]
    assert el["power_through_opening"] == pytest.approx(passed, abs=0.004)
    assert el["rays_through_opening"] == pytest.approx(passed * n, abs=0.004 * n)
    assert el["rays_hit"] + el["rays_through_opening"] == n
    assert out["detectors"]["det"]["power"] == pytest.approx(el["power_through_opening"], abs=1e-6)
    assert not any("'iris' is not hit" in d for d in out["diagnostics"])


def test_an_iris_off_the_beam_is_still_not_hit():
    iris = {"name": "iris", "type": "block", "position": [30, 80, 0], "axis": [1, 0, 0],
            "aperture": {"annulus": [5, 30]}}
    out = run([iris, det(60, diameter=40)], source=UNIFORM)
    assert out["elements"]["iris"]["rays_through_opening"] == 0
    assert any("'iris' is not hit by any ray" in d for d in out["diagnostics"])


@pytest.mark.parametrize("bad, message", [
    ({"diameter": 10, "aperture": {"ellipse": [2, 3]}}, "exactly one of"),
    ({"aperture": {"annulus": [5, 3]}}, "hole smaller"),
    ({"aperture": {"polygon": [[0, 0], [1, 1], [2, 2]]}}, "enclosing an area"),
    ({"aperture": {"hexagon": 3}}, "must be one of"),
])
def test_aperture_errors_say_what_to_change(bad, message):
    with pytest.raises(SceneError, match=message):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [{"name": "d", "type": "detector", "position": [50, 0, 0],
                                                                "axis": [1, 0, 0], **bad}]})


WINDOW = {"name": "W", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "r1": math.inf, "r2": math.inf,
          "thickness": 10, "diameter": 20, "material": 1.5}


def test_lens_edge_stops_a_ray_crossing_it():
    # A ray across the axis, between the faces: before the edge was a surface it passed straight through.
    src = {**CHIEF_ONLY, "position": [50, -50, 0], "axis": [0, 1, 0]}
    out = run([WINDOW, det(50, 50, axis=(0, 1, 0))], source=src)
    assert out["detectors"]["det"]["rays"] == 0 and out["elements"]["W"]["rays_stopped_by_edge"] == 1
    assert out["chief_rays"]["src"][0]["to_mm"] == pytest.approx([50, -10, 0], abs=1e-9)
    assert any("ground edge of 'W'" in d for d in out["diagnostics"])


def test_lens_edge_stops_a_ray_inside_the_glass():
    # Entering the front face at height 8 at 30 deg, the ray runs at asin(sin 30 / 1.5) in the glass and
    # reaches the 10 mm rim (2 mm higher) before the back face.
    theta = math.radians(30)
    inside = math.asin(math.sin(theta) / 1.5)
    src = {**CHIEF_ONLY, "position": [0, 8 - 45 * math.tan(theta), 0], "axis": [math.cos(theta), math.sin(theta), 0]}
    out = run([WINDOW, det(100, diameter=200)], source=src)
    assert out["detectors"]["det"]["rays"] == 0 and out["elements"]["W"]["rays_stopped_by_edge"] == 1
    end = out["chief_rays"]["src"][1]["to_mm"]
    assert end == pytest.approx([45 + 2 / math.tan(inside), 10, 0], abs=1e-4)  # chief rays are reported to 0.1 um
