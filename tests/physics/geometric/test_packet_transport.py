"""Large non-sequential packets against exhaustive traversal and a folded path in air."""

import sys
from dataclasses import replace

import numpy as np
import pytest

from optomech import scene_from_dict, trace
from optomech.analysis.irradiance import irradiance
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription


def exhaustive(monkeypatch, scene, **options):
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules["optomech.engine.trace"], "CULL", False)
        reference = trace(scene, **options)
    actual = trace(scene, **options)
    for name in (
        "surface_hits",
        "surface_wrong_medium",
        "surface_clipped",
        "surface_stopped",
        "surface_from_behind",
        "hit_power",
        "clipped_power",
        "stopped_power",
        "from_behind_power",
        "stopped_at_bounce_limit",
        "total_internal_reflections",
        "escaped",
        "escaped_power",
        "notes",
    ):
        assert getattr(actual, name) == getattr(reference, name), name
    for key in ("detector_hits", "ghost_hits"):
        a, b = getattr(actual, key), getattr(reference, key)
        assert a.keys() == b.keys()
        for sensor, columns in a.items():
            assert columns.keys() == b[sensor].keys()
            for field, values in columns.items():
                np.testing.assert_array_equal(values, b[sensor][field], err_msg=field)
    for name in vars(actual):
        if name.startswith("seg_"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name), err_msg=name)
    return actual


@pytest.mark.parametrize("threads", [1, 4])
def test_long_route_across_tile_boundary(monkeypatch, threads):
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", str(threads))
    spec = load_prescription("examples/sequential/pair.yaml")
    front, rear = spec.lenses
    lenses = tuple(replace(front, name=f"lens{i}") for i in range(7)) + (rear,)
    design = PreparedPrescription(replace(spec, lenses=lenses, optimize=None), rays=11003)
    result = exhaustive(monkeypatch, design.scene, record_segments=False)
    assert len(result.detector_hits[design.detector]["ray"]) == 33009


def folded(n, extra=()):
    source = dict(
        name="s", type="collimated", diameter=4, rays=n, position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=587.6
    )
    elements = []
    for i in range(8):
        side = 1 if i % 2 else -1
        elements.append(
            dict(
                name=f"M{i}",
                type="mirror",
                diameter=20,
                reflectance=0.98,
                position=[30 * (1 + i // 2), 30 * ((i + 1) // 2), 0],
                axis=[side, -side, 0],
            )
        )
    elements.extend(extra)
    elements.append(dict(name="out", type="detector", diameter=20, position=[150, 120, 0], axis=[1, 0, 0]))
    return scene_from_dict(dict(sources=[source], elements=elements))


@pytest.mark.parametrize("record", [False, True, "chief"])
def test_eight_flats(monkeypatch, record):
    n = 2051
    result = exhaustive(monkeypatch, folded(n), record_segments=record)
    assert result.surface_hits == [n] * 9
    h = result.detector_hits["out"]
    np.testing.assert_array_equal(h["ray"], np.arange(n))
    np.testing.assert_allclose(h["opl"], 270, rtol=0, atol=1e-10)
    np.testing.assert_allclose(h["power"], 0.98**8 / n, rtol=1e-12, atol=0)


def test_late_packet_diverges_without_committing_partial_results(monkeypatch):
    # Sunflower order starts on axis. A near-rim intercept first contributes
    # clips, then steals hits from the last leg after many successful packets.
    extra = dict(name="pickoff", type="detector", position=[135, 121.9, 0], axis=[1, 0, 0], diameter=0.4)
    result = exhaustive(monkeypatch, folded(32771, [extra]), record_segments=False)
    assert result.surface_clipped[8] and result.surface_hits[8]
    assert sum(result.surface_hits[8:]) == 32771


def test_coincident_detectors_and_bounce_limit(monkeypatch):
    extra = dict(name="first", type="detector", position=[150, 120, 0], axis=[1, 0, 0], diameter=20)
    scene = folded(1025, [extra])
    result = exhaustive(monkeypatch, scene, record_segments=False)
    assert result.surface_hits[-2:] == [1025, 0]
    limited = exhaustive(monkeypatch, scene, max_bounces=8, record_segments=False)
    assert limited.stopped_at_bounce_limit == 1025


def glass_exit(direction, sine, *, last_sine=None, medium=1.5):
    # Start in glass. A second parallel window gives this packet two more
    # interactions in air and glass, including a coated face in each direction.
    def launch(s):
        return {"direction": [s, 0, np.sqrt(1 - s * s)], "power": 1.0}

    rays = [launch(sine) for _ in range(1025)]
    if last_sine is not None:
        rays[-2] = launch(last_sine)
    source = dict(
        name="s",
        type="rays",
        position=[0, 0, 0],
        axis=[direction, 0, 0],
        wavelength_nm=587.6,
        launch=rays,
        medium=medium,
    )
    window = dict(type="lens", axis=[1, 0, 0], r1=np.inf, r2=np.inf, thickness=10, diameter=160, material=1.5)
    elements = [
        dict(window, name="glass", position=[0, 0, 0]),
        dict(window, name="window", position=[direction * 25, 0, 0], ar_reflectance=0.01),
        dict(name="out", type="detector", axis=[direction, 0, 0], position=[direction * 50, 0, 0], diameter=160),
    ]
    return scene_from_dict(dict(sources=[source], elements=elements))


@pytest.mark.parametrize("direction", [1, -1])
def test_packet_glass_exit_at_oblique_incidence(monkeypatch, direction):
    sine = 0.3
    scene = glass_exit(direction, sine)
    result = exhaustive(monkeypatch, scene, record_segments=False)
    h = result.detector_hits["out"]
    # Snell's law in clear air. There are 15 axial mm in glass and 35 in air.
    ci = np.sqrt(1 - sine * sine)
    ct = np.sqrt(1 - (1.5 * sine) ** 2)
    rs = (1.5 * ci - ct) / (1.5 * ci + ct)
    rp = (ci - 1.5 * ct) / (ci + 1.5 * ct)
    assert len(h["ray"]) == 1025
    np.testing.assert_allclose(h["dir"][:, 2], ct, rtol=0, atol=1e-14)
    np.testing.assert_allclose(h["opl"], 15 * 1.5 / ci + 35 / ct, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h["power"], (1 - (rs**2 + rp**2) / 2) * 0.99**2 / 1025, rtol=1e-13, atol=0)


def test_packet_one_lane_total_internal_reflection(monkeypatch):
    scene = glass_exit(1, 0.3, last_sine=0.75)
    result = exhaustive(monkeypatch, scene, record_segments=False, max_bounces=5)
    assert result.total_internal_reflections > 0
    assert len(result.detector_hits["out"]["ray"]) == 1024


def test_packet_wrong_medium_diagnostic(monkeypatch):
    result = exhaustive(monkeypatch, glass_exit(-1, 0.25, medium=1.4), record_segments=False)
    assert sum(result.surface_wrong_medium) == 1025


@pytest.mark.parametrize("index", [1022, 1023, 1024])
def test_competing_plane_in_last_pair_or_tail(monkeypatch, index):
    # x + y = 103 lies beyond the main sensor for every axial ray. Only
    # one ray crosses it first, after several packets have reached the sensor.
    launch = [dict(direction=[0, 0, 1], power=1.0) for _ in range(1025)]
    launch[index] = dict(direction=[0.04, 0, np.sqrt(1 - 0.04**2)], power=2.0)
    source = dict(name="s", type="rays", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=587.6, launch=launch)
    elements = [
        dict(name=f"side{i}", type="detector", position=[10, 40 + 20 * i, 0], axis=[1, 0, 0], diameter=10)
        for i in range(4)
    ]
    elements.extend(
        [
            dict(name="tilted", type="detector", position=[101, 2, 0], axis=[1, 1, 0], diameter=10),
            dict(name="main", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=20),
        ]
    )
    scene = scene_from_dict(dict(sources=[source], elements=elements))
    result = exhaustive(monkeypatch, scene, record_segments=False)
    assert result.surface_hits == [0, 0, 0, 0, 1, 1024]
    np.testing.assert_array_equal(result.detector_hits["tilted"]["ray"], [index])


@pytest.mark.parametrize("faces", [63, 64, 65, 129, 257])
def test_packet_surface_count_independent_of_depth(monkeypatch, faces):
    # Keep the same nine visits while changing the number of competitors.
    n = 5123
    extra = [
        dict(name=f"side{i}", type="mirror", position=[5 * i, -45, 0], axis=[1, 0, 0], diameter=12)
        for i in range(faces - 9)
    ]
    scene = folded(n, extra)
    result = exhaustive(monkeypatch, scene, record_segments=False)
    assert len(result.surface_hits) == faces
    assert result.surface_hits[-1] == n
    expected = irradiance(scene, result, "out", bins=(64, 64))
    for batch in (n, 2051):
        image = irradiance(scene, None, "out", bins=(64, 64), batch_size=batch)
        np.testing.assert_array_equal(image["irradiance_per_mm2"], expected["irradiance_per_mm2"])
        assert image["binned_power"] == pytest.approx(0.98**8, abs=1e-13, rel=0)


def test_deferred_pixels_on_late_packet_failure(monkeypatch):
    # A successful first tile must not deposit power twice on retry.
    pickoff = dict(name="pickoff", type="detector", position=[135, 121.995, 0], axis=[1, 0, 0], diameter=0.04)
    scene = folded(33793, [pickoff])
    opts = dict(bins=(41, 37), size_mm=(3.6, 3.7), batch_size=33793)
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules["optomech.engine.trace"], "CULL", False)
        reference = irradiance(scene, None, "out", **opts)
    assert reference["excluded_power"] > 0
    assert irradiance(scene, None, "out", **opts) == reference
