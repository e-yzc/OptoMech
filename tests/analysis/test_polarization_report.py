"""The report, optimizer, viewer and MCP side of polarization: each detector's
`polarization` block (Stokes S1..S3 over S0 weighed by power, degree of polarization, angle, ellipticity), the
measures the optimizer targets and the angles it turns, and what the viewer shows. Closed forms: Malus's law, a
half-wave plate turning linear light by twice its fast axis, a quarter-wave plate making circular light (S3 = +-1),
unpolarized light (DOP 0) and a partial polarizer's degree of polarization (ER - 1) / (ER + 1)."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech.analysis import report as analysis
from optomech.engine.trace import trace
from optomech.optimize.solver import optimize, optimize_dict
from optomech.scene import SceneError, load_scene, scene_from_dict
from optomech.view import server as viewer

EXAMPLES = Path(__file__).parents[2] / "examples"


def bench(*elements, polarization=None, rays=60, source="collimated", optimize_block=None):
    src = {"name": "laser", "type": source, "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 537,
           "rays": rays}
    src.update({"waist_diameter": 1.0} if source == "gaussian" else {"diameter": 2})
    if polarization is not None:
        src["polarization"] = polarization
    data = {"name": "pol", "sources": [src],
            "elements": [*elements, {"name": "cam", "type": "detector", "diameter": 10, "position": [200, 0, 0],
                                     "axis": [1, 0, 0]}]}
    if optimize_block is not None:
        data["optimize"] = optimize_block
    return data


def plate(name, x, kind, **kw):
    return {"name": name, "type": kind, "diameter": 10, "position": [x, 0, 0], "axis": [1, 0, 0], **kw}


def block(data):
    """The cam's report, polarization block and hits."""
    scene = scene_from_dict(data)
    res = trace(scene)
    report = analysis.summarize(scene, res, collisions="primitives")
    return report["detectors"]["cam"], res.detector_hits["cam"]


@pytest.mark.parametrize("theta", [0.0, 20.0, 45.0, 70.0, 90.0])
def test_malus_law_and_the_angle_after_a_polarizer(theta):
    d, _ = block(bench(plate("P", 50, "polarizer", transmission_axis_deg=theta), polarization={"linear_deg": 0}))
    assert d["power"] == pytest.approx(math.cos(math.radians(theta)) ** 2, abs=1e-6)
    if theta == 90.0:  # an ideal polarizer crossed: nothing passes (cos 90 deg in floating point)
        return
    p = d["polarization"]
    assert p["dop"] == pytest.approx(1, abs=1e-6)
    assert p["pol_angle_deg"] == pytest.approx(theta, abs=1e-3)
    assert p["stokes_s1"] == pytest.approx(math.cos(math.radians(2 * theta)), abs=1e-6)
    assert p["stokes_s2"] == pytest.approx(math.sin(math.radians(2 * theta)), abs=1e-6)
    assert p["stokes_s3"] == pytest.approx(0, abs=1e-9) and p["ellipticity"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("fast", [0.0, 15.0, 22.5, 40.0])
def test_a_half_wave_plate_turns_linear_light_by_twice_its_fast_axis(fast):
    d, _ = block(bench(plate("HWP", 50, "waveplate", retardance="half", fast_axis_deg=fast),
                       polarization={"linear_deg": 0}))
    p = d["polarization"]
    assert d["power"] == pytest.approx(1, abs=1e-12)  # a waveplate loses nothing
    assert p["pol_angle_deg"] == pytest.approx(2 * fast, abs=1e-3)
    assert p["dop"] == pytest.approx(1, abs=1e-6) and p["stokes_s3"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("fast, s3", [(45.0, 1.0), (-45.0, -1.0)])
def test_a_quarter_wave_plate_at_45_makes_circular_light(fast, s3):
    # Linear x light (1, 0) through a quarter-wave plate with its fast axis at 45 deg: the slow axis's component
    # takes a phase of +i (exp(+i k L), exp(-i omega t)), so E = (1 + i, 1 - i) / 2 and 2 Im(Ex Ey*) = +1: right
    # circular, as the source key `circular: right` gives (1, -i) / sqrt(2). At -45 it is left.
    d, _ = block(bench(plate("QWP", 50, "waveplate", retardance="quarter", fast_axis_deg=fast),
                       polarization={"linear_deg": 0}))
    p = d["polarization"]
    assert p["stokes_s3"] == pytest.approx(s3, abs=1e-6)
    assert p["stokes_s1"] == pytest.approx(0, abs=1e-6) and p["stokes_s2"] == pytest.approx(0, abs=1e-6)
    assert p["dop"] == pytest.approx(1, abs=1e-6)
    assert p["ellipticity"] == pytest.approx(s3, abs=1e-6)
    assert p["pol_angle_deg"] is None  # circular light has no linear angle


@pytest.mark.parametrize("hand, s3", [("right", 1.0), ("left", -1.0)])
def test_s3_is_plus_one_for_a_right_circular_source(hand, s3):
    d, h = block(bench(polarization={"circular": hand}))
    assert d["polarization"]["stokes_s3"] == pytest.approx(s3, abs=1e-12)
    assert analysis.measure(h, "stokes_s3")[0] == pytest.approx(s3, abs=1e-12)


def test_unpolarized_light_has_no_degree_of_polarization():
    d, h = block(bench(polarization="unpolarized"))
    p = d["polarization"]
    assert set(np.unique(h["pol_copy"]).tolist()) == {0, 1}  # the two copies, added in power
    assert p["dop"] == pytest.approx(0, abs=1e-9)
    assert p["pol_angle_deg"] is None and p["ellipticity"] is None
    assert analysis.measure(h, "dop")[0] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("rotation", [0, 45])
@pytest.mark.parametrize("side", [1, -1])
def test_tilted_detector_preserves_unpolarized_light(rotation, side):
    data = bench(plate("F", 50, "faraday_rotator", rotation_deg=rotation),
                 source="gaussian", polarization="unpolarized", rays=200)
    if side < 0:
        data["elements"][-1]["type"] = "monitor"
    data["elements"][-1]["axis"] = [side * 0.5, math.sqrt(0.75), 0]
    d, h = block(data)
    assert np.linalg.norm(h["jones"], axis=1) == pytest.approx(1, abs=1e-12)
    assert analysis.measure(h, "dop")[0] == pytest.approx(0, abs=1e-12)
    assert d["polarization"]["dop"] == pytest.approx(0, abs=1e-9)
    assert d["polarization"]["field"]["dop"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("ratio", [4.0, 100.0])
def test_a_partial_polarizer_polarizes_unpolarized_light_partly(ratio):
    # Unpolarized light through a polarizer of extinction ratio ER (Tmax 1, Tmin 1 / ER): S1 = DOP = (ER - 1) / (ER + 1).
    d, _ = block(bench(plate("P", 50, "polarizer", transmission_axis_deg=0, extinction_ratio=ratio),
                       polarization="unpolarized"))
    p = d["polarization"]
    assert d["power"] == pytest.approx((1 + 1 / ratio) / 2, abs=1e-9)
    assert p["dop"] == pytest.approx((ratio - 1) / (ratio + 1), abs=1e-6)
    assert p["stokes_s1"] == pytest.approx((ratio - 1) / (ratio + 1), abs=1e-6)
    assert p["pol_angle_deg"] == pytest.approx(0, abs=1e-6)


def test_the_block_is_absent_where_the_scene_is_not_polarized():
    d, h = block(bench())
    assert "polarization" not in d and "jones" not in h
    with pytest.raises(ValueError, match="not polarized"):
        analysis.stokes(h)


def test_a_traced_field_gives_the_same_stokes_from_the_summed_field():
    # One path of a Gaussian beam: the summed field's Stokes are the rays'.
    for pol, want in (({"linear_deg": 30}, (0.5, math.sqrt(3) / 2, 0)), ({"circular": "left"}, (0, 0, -1)),
                      ("unpolarized", (0, 0, 0))):
        d, _ = block(bench(source="gaussian", polarization=pol, rays=200))
        p = d["polarization"]
        for stokes in (p, p["field"]):
            assert [stokes[k] for k in ("stokes_s1", "stokes_s2", "stokes_s3")] == pytest.approx(want, abs=1e-6)


def test_the_examples_report_their_polarization():
    scene = load_scene(str(EXAMPLES / "polarization.yaml"))
    r = analysis.summarize(scene, trace(scene), collisions="primitives")
    t, refl = r["detectors"]["transmitted"]["polarization"], r["detectors"]["reflected"]["polarization"]
    # The cube passes p (local x here) with Ts = 1/1000 of s leaking: the angle is atan(sqrt(0.25e-3 / 0.75)).
    assert t["pol_angle_deg"] == pytest.approx(math.degrees(math.atan(math.sqrt(0.25e-3 / 0.75))), abs=1e-3)
    assert t["dop"] == pytest.approx(1, abs=1e-9) and refl["dop"] == pytest.approx(1, abs=1e-9)
    scene = load_scene(str(EXAMPLES / "isolator.yaml"))
    r = analysis.summarize(scene, trace(scene), collisions="primitives")
    back = r["detectors"]["returned"]["polarization"]
    assert back["dop"] == pytest.approx(1, abs=1e-9) and back["stokes_s1"] == pytest.approx(-1, abs=1e-9)


def test_pol_angle_is_measured_modulo_180():
    d, h = block(bench(polarization={"linear_deg": 100}))
    assert d["polarization"]["pol_angle_deg"] == pytest.approx(-80, abs=1e-6)
    assert analysis.measure(h, "pol_angle_deg")[0] == pytest.approx(-80, abs=1e-6)


# ---------------------------------------------------------------- optimizer

def test_the_optimizer_turns_a_half_wave_plate_to_a_polarization_angle():
    data = bench(plate("HWP", 50, "waveplate", retardance="half", fast_axis_deg=5), polarization={"linear_deg": 0},
                 optimize_block={"variables": [{"of": "HWP", "vary": "fast_axis_deg", "min": 0, "max": 40}],
                                 "targets": [{"at": "cam", "measure": "pol_angle_deg", "target": 30,
                                              "tolerance": 0.01}]})
    result, solved = optimize_dict(data)
    assert result["all_targets_met"]
    assert result["variables"][0]["value"] == pytest.approx(15, abs=0.01)
    assert next(e for e in solved["elements"] if e["name"] == "HWP")["fast_axis_deg"] == pytest.approx(15, abs=0.01)


def test_the_optimizer_sets_a_waveplate_for_a_70_30_split_at_a_polarizing_cube():
    # A half-wave plate at a sends cos^2(2a) of linear x light through an ideal cube: 0.7 at a = acos(sqrt 0.7) / 2.
    data = bench(plate("HWP", 50, "waveplate", retardance="half", fast_axis_deg=5),
                 {"name": "PBS", "type": "beamsplitter", "polarizing": True, "extinction_ratio": ".inf",
                  "diameter": 20, "position": [100, 0, 0], "yaw_deg": 45},
                 {"name": "r", "type": "detector", "diameter": 10, "position": [100, -100, 0], "axis": [0, -1, 0]},
                 polarization={"linear_deg": 0},
                 optimize_block={"variables": [{"of": "HWP", "vary": "fast_axis_deg", "min": 0, "max": 40}],
                                 "targets": [{"at": "cam", "measure": "power", "target": 0.7, "tolerance": 0.001},
                                             {"at": "r", "measure": "power", "target": 0.3, "tolerance": 0.001}]})
    result, _ = optimize_dict(data)
    assert result["all_targets_met"]
    assert result["variables"][0]["value"] == pytest.approx(math.degrees(math.acos(math.sqrt(0.7))) / 2, abs=0.01)


def test_the_optimizer_writes_a_polarizer_axis_into_the_scene_text_and_targets_stokes():
    data = bench(plate("P", 50, "polarizer", transmission_axis_deg=10), polarization={"linear_deg": 0},
                 optimize_block={"variables": [{"of": "P", "vary": "transmission_axis_deg", "range": 30}],
                                 "targets": [{"at": "cam", "measure": "stokes_s2", "target": 0.5}]})
    result, text = optimize(yaml.safe_dump(data, sort_keys=False))
    assert result["all_targets_met"]
    solved = yaml.safe_load(text)
    axis = next(e for e in solved["elements"] if e["name"] == "P")["transmission_axis_deg"]
    assert axis == pytest.approx(15, abs=0.05)  # S2 = sin(2 theta) = 0.5


def test_an_angle_target_on_circular_light_is_refused_naming_it_and_the_stokes_measures():
    # a quarter-wave plate at 45 deg makes linear x light circular: it has no angle to start the search from
    data = bench(plate("QWP", 50, "waveplate", retardance="quarter", fast_axis_deg=45), polarization={"linear_deg": 0},
                 optimize_block={"variables": [{"of": "QWP", "vary": "fast_axis_deg", "range": 20}],
                                 "targets": [{"at": "cam", "measure": "pol_angle_deg", "target": 10}]})
    with pytest.raises(SceneError, match=r"pol_angle_deg at 'cam': the light there has no linear part .*circular"
                                         r".*stokes_s1, stokes_s2 or stokes_s3"):
        optimize_dict(data)


def test_a_polarization_target_or_angle_the_scene_does_not_have_is_refused():
    optic = plate("L", 50, "filter", transmittance=0.5)
    dop = {"at": "cam", "measure": "dop", "target": 1}
    var = [{"of": "L", "vary": "x", "range": 1}]
    with pytest.raises(SceneError):  # no polarization in the scene: nothing to target
        scene_from_dict(bench(optic, optimize_block={"variables": var, "targets": [dop]}))
    polarized = {"linear_deg": 0}
    for target, words in (({"at": "cam", "measure": "pol_angle_deg"}, "needs a 'target'"),
                          ({"at": "cam", "measure": "stokes_s1", "target": 1.5}, "between -1 and 1"),
                          ({"at": "cam", "measure": "dop", "target": -0.1}, "between 0 and 1")):
        with pytest.raises(SceneError, match=words):
            scene_from_dict(bench(optic, polarization=polarized,
                                  optimize_block={"variables": var, "targets": [target]}))
    with pytest.raises(SceneError, match="has no 'fast_axis_deg'"):  # an angle the element does not have
        scene_from_dict(bench(optic, polarization=polarized,
                              optimize_block={"variables": [{"of": "L", "vary": "fast_axis_deg", "range": 10}],
                                              "targets": [dop]}))


# ---------------------------------------------------------------- viewer

def test_the_viewer_shows_the_field_where_a_ray_arrives_and_each_polarization_element():
    scene = load_scene(str(EXAMPLES / "polarization.yaml"))
    res = trace(scene)
    payload = viewer.build_payload(scene, res)
    hwp = next(e for e in payload["elements"] if e["name"] == "HWP")
    assert hwp["polarization"]["fast_axis_deg"] == 15 and hwp["polarization"]["retardance_waves"] == 0.5
    pbs = next(e for e in payload["elements"] if e["name"] == "PBS")
    assert pbs["polarization"]["extinction_ratio"] == 1000
    assert next(e for e in payload["elements"] if e["name"] == "transmitted")["polarization"] is None
    path = viewer.ray_path(scene, res, 0)
    (arrival,) = [a for a in path["arrivals"] if a["detector"] == "transmitted"]
    assert arrival["stokes"][0] == pytest.approx(0.999334, abs=1e-5) and arrival["pol_copy"] == 0
    assert len(arrival["jones"]) == 2
    iso = load_scene(str(EXAMPLES / "isolator.yaml"))
    els = {e["name"]: e for e in viewer.build_payload(iso, trace(iso))["elements"]}
    assert els["analyzer"]["polarization"]["transmission_axis_deg"] == 45
    assert els["rotator"]["polarization"]["rotation_deg"] == 45
