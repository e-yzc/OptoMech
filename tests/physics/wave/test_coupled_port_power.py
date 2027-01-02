"""The power a fibre takes at an interferometer's port: the coupling times the port's power, not the rays'."""

import math

import pytest
from physics_bench import LAM, _michelson_data

from optomech import scene_from_dict, summarize, trace


def _fibre_port(frac=0.0, block=None, iris=False):
    """The Michelson of physics_bench, its output focused (f = 20 mm) onto a 15.9 um fibre mode."""
    data = _michelson_data(d1=frac * LAM, w0=0.5, rays=400 if iris else 200, back=False, block=block)
    out = data["elements"].pop()
    lens = {"name": "L", "type": "ideal_lens", "position": [50, -30, 0], "axis": [0, -1, 0], "focal_length": 20,
            "diameter": 20}
    data["elements"] += [lens, {**out, "mode_field_diameter": 0.0159}]
    if iris:
        data["elements"].append({"name": "stop", "type": "block", "position": [15, 0, 0], "axis": [1, 0, 0],
                                 "aperture": {"annulus": [1, 20]}})
    scene = scene_from_dict(data)
    return summarize(scene, trace(scene))["detectors"]["out"]


def test_remapped_gaussians_with_partial_overlap_and_a_common_edge_loss(monkeypatch):
    from importlib import import_module

    import numpy as np

    from optomech import wave

    # Force the two arms into different mode integration tiles.
    monkeypatch.setattr(import_module("optomech.wave.coupling"), "_BEAM_TILE", 1)

    # E± = exp(-((x ± d)² + y²)/2). Mutual overlap exp(-d²) = 1/2,
    # overlap with the centred mode exp(-d²/4). The resolved field holds
    # 80% of the power after the common cut. Its fringe remains unchanged.
    d = math.sqrt(math.log(2))
    b = wave.Beamlets(np.array([[-d, 0], [d, 0]]), np.zeros((2, 2)), np.zeros(2),
                      np.tile(1j * np.eye(2), (2, 1, 1)), np.ones(2, complex), 1., np.ones(2),
                      ray=np.arange(2), path=np.arange(2), piece=np.arange(2),
                      share=np.full(2, math.pi / 0.8), kept=np.full(2, math.pi))
    assert wave.visibility({}, [b])[0] == pytest.approx(0.5)
    assert wave.coupling(b, math.sqrt(2)) == pytest.approx(0.8 * 4 * math.exp(-d*d / 2) / 3)
    b.c[1] = -1
    assert wave.held_power(b) == pytest.approx(math.pi)
    assert wave.coupling(b, math.sqrt(2)) == pytest.approx(0, abs=1e-14)


def test_coupled_power_follows_the_fringe_at_a_port():
    # A lossless 50:50 splitter: the port carries (1 + cos(4 pi d / lambda)) / 2 of the input, in one beam shape at
    # every phase, so the mode takes the same share of it (coupling) and coupled_power is that share of the port.
    for frac in (0.0, 0.2):
        w = _fibre_port(frac)["wave"]
        port = (1 + math.cos(4 * math.pi * frac)) / 2
        assert w["port_power"] == pytest.approx(port, abs=1e-5)
        assert w["coupling"] > 0.99
        assert w["coupled_power"] == pytest.approx(w["coupling"] * port, abs=2e-5)
        assert 0 <= w["coupled_power"] <= w["port_power"] + 1e-6


def test_coupled_power_of_one_path_is_the_coupling_times_its_power():
    # One arm blocked: R T = 1/4 of the input arrives along one path, and the mode takes the coupling of it.
    d = _fibre_port(block=1)
    assert d["power"] == pytest.approx(0.25, abs=1e-9)
    assert d["wave"]["coupled_power"] == pytest.approx(d["wave"]["coupling"] * 0.25, abs=1e-6)


def test_a_common_iris_preserves_coupling_across_the_fringe():
    # Both arms carry copies of the same clipped field. The mode projection and the port power scale
    # together as the mirror moves. The single arm transmits R T = 1/4 of what passed the iris.
    one = _fibre_port(block=1, iris=True)
    assert one["wave"]["edge_power_share"] > 0.05
    assert one["wave"]["coupling"] == pytest.approx(1 - math.exp(-2), abs=0.015)
    for frac in (0.0, 0.125, 0.2):
        w = _fibre_port(frac, iris=True)["wave"]
        fringe = 2 * (1 + math.cos(4 * math.pi * frac))
        assert w["visibility"] == pytest.approx(1)
        assert w["coupling"] == pytest.approx(one["wave"]["coupling"], abs=2e-6)
        assert w["port_power"] == pytest.approx(one["power"] * fringe, abs=3e-6)
        assert w["coupled_power"] == pytest.approx(w["coupling"] * w["port_power"], abs=2e-6)


@pytest.mark.parametrize("phase, offset", [(0.05, 0), (math.acos(0.79), 0), (math.pi / 2, 0), (math.pi, 0),
                                           (1.98 * math.pi, 0), (math.pi, -0.25)])
def test_michelson_half_step(phase, offset):
    # Quarter-wave mirror offset: one half of the beam cancels. On the other half the two passes
    # through the plate give (1 - exp(i phase)) / 2. Its power is (1 - cos phase) / 4 and a mode
    # matched to the whole Gaussian takes half, up to the free-space waist mismatch and sampling.
    # Off centre, the same calculation uses the integral of the Gaussian over the covered region.
    import numpy as np

    from optomech import wave
    from optomech.wave.coupling import guided_power

    data = _michelson_data(d1=0.25 * LAM, w0=0.5, rays=500, polarization={"linear_deg": 90})
    data["coupling"] = {"model": "field"}
    data["elements"][-2]["mode_field_diameter"] = 1.0
    data["elements"][-1]["direction"] = "forward"
    data["elements"].append({"name": "P", "type": "phase_plate", "position": [75, 0, 0], "axis": [1, 0, 0],
                             "reflects": False, "aperture": {"polygon": [[offset, -20], [20, -20], [20, 20], [offset, 20]]},
                             "phase": {"polynomial": [[0, 0, phase / 2]]}})
    res = trace(scene_from_dict(data))
    hits = res.detector_hits["out"]
    gs = wave.groups(hits)
    _, M = wave.port_products(gs[0])
    assert M.shape == (3, 3)
    assert np.linalg.eigvalsh(M)[0] >= -1e-12
    port = wave.port_power(hits, gs)[0]
    covered = math.erfc(math.sqrt(2) * offset / 0.5) / 2
    assert port == pytest.approx(covered * (1 - math.cos(phase)) / 2, rel=0.015)
    assert port + wave.port_power(res.detector_hits["back"])[0] == pytest.approx(1, abs=1e-8)
    assert np.sum(wave.port_residuals(hits, gs) ** 2) == pytest.approx(port, abs=1e-12)
    eta = wave.total_coupling(hits, gs)[0]
    assert eta == pytest.approx(covered, abs=0.01)
    assert np.sum(wave.coupling_residuals(hits, every=gs) ** 2) == pytest.approx(1 - eta, abs=1e-12)
    assert guided_power(hits, gs)[0] == pytest.approx(port * eta, abs=1e-12)
