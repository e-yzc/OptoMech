"""Coherent replay and automatic polarization selection."""

import math
from importlib import import_module

import numpy as np
import pytest
from physics_bench import LAM, _michelson, _michelson_data, gaussian

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.engine.stream import trace_coherent

# ---------------------------------------------------------------- interferometers: the phase of reflections, ports


def test_replay_reuses_small_residuals_across_width_trials(monkeypatch):
    attach = import_module("optomech.wave.attach")
    inverse = attach._inverse_each
    rows = []

    def counted(maps):
        rows.append(len(maps))
        return inverse(maps)

    # This oblique detector forces several width trials on the same pupil.
    scene = scene_from_dict(dict(sources=[gaussian(.02, rays=8193)], elements=[
        dict(name="D", type="detector", position=[1, 0, 0], axis=[1, 1, 0], diameter=20)]))
    monkeypatch.setattr(attach, "_inverse_each", counted)
    baseline = trace_coherent(scene, batch_size=2048, fallback=False)
    assert sum(rows) == 8193
    # Fit the first two 4096-row tiles exactly. Only the final ray needs
    # recomputation during the other trials.
    rows.clear()
    monkeypatch.setattr(attach, "_REPLAY_RESIDUAL_BYTES", 8192 * 6 * 4 * 8)
    bounded = trace_coherent(scene, batch_size=2048, fallback=False)
    assert rows[:2] == [4096, 4096] and len(rows) > 3 and set(rows[2:]) == {1}
    for key, column in baseline.detector_hits["D"].items():
        np.testing.assert_array_equal(bounded.detector_hits["D"][key], column, err_msg=key)


def test_coherent_replay_keeps_global_neighbours_and_the_dark_port(monkeypatch):
    from optomech import wave

    # Four contributions per launch put the last rays in a second width tile.
    # Exercise both cached and tiled residuals on the same pupil.
    attach = import_module("optomech.wave.attach")
    scene = _michelson(d1=LAM / 4, rays=1025)
    reference = trace(scene, record_segments=False)
    for size, budget in ((97, attach._REPLAY_RESIDUAL_BYTES), (271, 0)):
        monkeypatch.setattr(attach, "_REPLAY_RESIDUAL_BYTES", budget)
        result = trace_coherent(scene, batch_size=size, fallback=False)
        assert result.rays_traced == reference.rays_traced
        assert result.unpolarized_interference == reference.unpolarized_interference
        hits = result.detector_hits["out"]
        for name, column in reference.detector_hits["out"].items():
            np.testing.assert_array_equal(hits[name], column, err_msg=name)
        assert wave.port_power(hits) == pytest.approx(0, abs=1e-8)
    with pytest.raises(SceneError, match="memory_mb"):
        trace_coherent(scene, batch_size=19, memory_mb=1)


def test_coherent_replay_with_mixed_launch_ranges_and_monitor_direction():
    data = _michelson_data(rays=201)
    # The first two batches contain no differentials. The monitor still
    # counts both directions for the automatic polarization decision.
    data["sources"].insert(0, dict(name="probe", type="collimated", diameter=.35, axis=[1, 0, 0],
                                   position=[0, 0, 0], wavelength_nm=633, rays=37))
    scene = scene_from_dict(data).with_direction("back", "forward")
    full = trace(scene, record_segments=False)
    replay = trace_coherent(scene, batch_size=17, fallback=False)
    assert replay.rays_traced == full.rays_traced
    assert replay.unpolarized_interference == full.unpolarized_interference
    for key, column in full.detector_hits["back"].items():
        np.testing.assert_array_equal(replay.detector_hits["back"][key], column, err_msg=key)


def test_auto_polarization_builds_beamlets_only_for_retained_results(monkeypatch):
    from optomech import wave
    from optomech.engine.trace import as_unpolarized, trace_many

    attached = []
    original = wave.attach

    def counted(hits, *args, **kwargs):
        attached.append("jones" in hits)
        return original(hits, *args, **kwargs)

    monkeypatch.setattr(wave, "attach", counted)
    scene = _michelson()
    auto, single = trace_many([scene, _michelson(block=2)])
    assert attached == [False, True]
    assert "beam_c" in single.detector_hits["out"]
    assert auto.unpolarized_interference == {"src": ["out"]}
    explicit = trace(as_unpolarized(scene, auto.unpolarized_interference))
    assert auto.rays_traced == single.rays_traced + explicit.rays_traced
    hits = auto.detector_hits["out"]
    expected = explicit.detector_hits["out"]
    assert hits.keys() == expected.keys()
    for key in hits:
        np.testing.assert_array_equal(hits[key], expected[key], err_msg=key)


def test_auto_polarization_tracks_only_interfering_sources_in_every_command():
    from physics_bench import window

    from optomech.optimize.solver import _Problem
    from optomech.view.shared.irradiance import detector_image

    # Identical beams and bare windows at Brewster incidence. Only the first beam enters a Michelson.
    data = _michelson_data(back=False)
    beam = dict(name="src", type="collimated", diameter=1, axis=[1, 0, 0], position=[0, 0, 0],
                wavelength_nm=633, diffraction=True, rays=200)
    data["sources"] = [beam, dict(beam, name="independent", position=[0, 100, 0])]
    plate = window(1.5, yaw=math.degrees(math.atan(1.5)), thickness=1, position=[20, 0, 0])
    data["elements"] += [plate, dict(plate, name="other", position=[20, 100, 0]),
                         dict(name="cam", type="detector", diameter=20, position=[50, 100, 0], axis=[1, 0, 0])]
    rs = ((1.5**2 - 1) / (1.5**2 + 1))**2
    expected = {"out": (1 + (1 - rs)**2) / 4, "cam": (1 - rs / 2)**2}
    data["optimize"] = {"variables": [{"of": "M1", "vary": "x", "range": 1}],
                        "targets": [{"at": name, "measure": "power", "target": p} for name, p in expected.items()]}
    problem = _Problem(data)
    assert not problem.wave
    scene = problem.scene
    for result in (trace(scene), problem.run([0.0])[1]):
        assert result.unpolarized_interference == {"src": ["out"]}
        assert "jones" not in result.detector_hits["cam"]
        for name, power in expected.items():
            assert result.detector_hits[name]["power"].sum() == pytest.approx(power, abs=1e-12)
    for name, power in expected.items():
        image = detector_image(scene, name, bins=(8, 8), size_mm=(10, 10))
        assert image["selected_power"] == pytest.approx(power, abs=1e-12)


@pytest.mark.parametrize("fields", [False, True])
def test_auto_polarization_ignores_partial_monitors_and_zero_power_returns(fields):
    data = _michelson_data(back=False)
    next(e for e in data["elements"] if e["name"] == "M2")["reflectance"] = 0
    data["elements"].append(dict(name="M", type="monitor", diameter=0.5, position=[15, 0, 0], axis=[1, 0, 0],
                                 direction="forward"))
    result = trace(scene_from_dict(data), wave=fields)
    hits = result.detector_hits["out"]
    assert (hits["power"] == 0).any()
    assert np.unique(hits["path"][hits["power"] > 0]).size == 2
    assert not result.unpolarized_interference and "jones" not in hits


def test_auto_polarization_preserves_a_scalar_wave_on_the_same_detector():
    from optomech import wave
    from optomech.view.bench.payload import ray_path

    data = _michelson_data(back=False)
    data["sources"].append(gaussian(0.5, rays=200, name="direct", position=[50, -20, 0], axis=[0, -1, 0]))
    scene = scene_from_dict(data)
    for fields in (True, False):
        result = trace(scene, wave=fields)
        assert result.unpolarized_interference == {"src": ["out"]}
        hits = result.detector_hits["out"]
        assert hits["power"].sum() == pytest.approx(1.5)
        details = ray_path(scene, result, result.chief_ray_ids["direct"])
        assert "field" not in details["segments"][0] and "jones" not in details["arrivals"][0]
        if fields:
            arms, direct = wave.groups(hits)
            assert arms.pol is not None and direct.pol is None
            assert wave.port_power(hits)[0] == pytest.approx(2.0, abs=1e-6)
            out = summarize(scene, result, collisions="primitives")["detectors"]["out"]
            assert "polarization" not in out["by_source"]["direct"]
            assert out["polarization"]["field"]["dop"] == pytest.approx(0, abs=1e-6)
