"""Interferometers: Michelson fringes, visibility, tilt fringes, the Gouy phase through foci."""

import math
from pathlib import Path

import numpy as np
import pytest
from physics_bench import LAM, _michelson, _path_fields, gaussian, wave_at

from optomech import load_scene as load_scene_file
from optomech import scene_from_dict, summarize, trace


def _field_power(scene, name="out"):
    from optomech import wave

    return float(wave.field_power(wave.groups(trace(scene).detector_hits[name])[0]))


def test_michelson_output_port_fringe_is_its_closed_form():
    # Equal collimated arms: P = (P1 + P2) (1 + cos(4 pi dL / lambda)) at the output port, P1 and P2 each arm alone.
    p1, p2 = _field_power(_michelson(block=2)), _field_power(_michelson(block=1))
    assert p1 == pytest.approx(p2, rel=1e-9)
    for frac in (0.0, 0.125, 0.25, 0.375):
        got = _field_power(_michelson(d1=frac * LAM))
        assert got / (p1 + p2) == pytest.approx(1 + math.cos(4 * math.pi * frac), abs=1e-6)


def test_michelson_ring_fringes_have_the_closed_form_visibility():
    # A diverging beam (waist at the source) and arms 60 mm apart in path: two Gaussian beams of different curvature,
    # E_j ~ exp(i k z_j) exp(i k r^2 / (2 q_j)) / q_j with q_j = z_j - i zR. Their normalised overlap
    # gamma = <E1|E2> / sqrt(P1 P2) is the fringe: P = P1 + P2 + 2 sqrt(P1 P2) Re(gamma e^(-2 i k d1)).
    w0, arm1, arm2 = 0.1, 80.0, 50.0
    k, zr = 2 * math.pi / LAM, math.pi * w0**2 / LAM
    q1, q2 = 100 + 2 * arm1 - 1j * zr, 100 + 2 * arm2 - 1j * zr
    a = -0.5j * k * (1 / q2 - 1 / q1.conjugate())
    overlap = math.pi * np.exp(1j * k * (q2.real - q1.real)) / (q1.conjugate() * q2 * a)
    p = [math.pi / (abs(q) ** 2 * k * (1 / q).imag) for q in (q1, q2)]
    gamma = overlap / math.sqrt(p[0] * p[1])
    assert abs(gamma) == pytest.approx(0.8558, abs=1e-4)  # visibly below 1
    p1, p2 = _field_power(_michelson(w0, arm1, arm2, block=2)), _field_power(_michelson(w0, arm1, arm2, block=1))
    re, im = ((_field_power(_michelson(w0, arm1, arm2, d1=d)) - p1 - p2) / (2 * math.sqrt(p1 * p2))
              for d in (0.0, LAM / 8))
    assert abs(re + 1j * im) == pytest.approx(abs(gamma), abs=3e-4)
    assert np.angle((re + 1j * im) / gamma) == pytest.approx(0, abs=1e-3)


def test_tilted_michelson_mirror_makes_fringes_of_period_lambda_over_sin_two_theta():
    # Turning an end mirror by theta tilts its beam by 2 theta: straight fringes of period lambda / sin(2 theta)
    # across the output port (the waist is put there, so neither beam's curvature adds to the tilt).
    theta = 0.05
    hits = trace(_michelson(1.0, tilt_deg=theta, waist_position=200.0)).detector_hits["out"]
    xs = np.linspace(-1, 1, 41)
    (e1, *_), (e2, *_) = _path_fields(hits, np.stack([xs, 0 * xs], -1)).values()
    slope = np.polyfit(xs, np.unwrap(np.angle(e2 * e1.conj())), 1)[0]
    assert 2 * math.pi / abs(slope) == pytest.approx(LAM / math.sin(2 * math.radians(theta)), rel=3e-5)


@pytest.mark.parametrize("telescopes", [0, 1, 2, 3])
def test_gouy_phase_is_kept_through_any_number_of_foci(telescopes):
    # A Mach-Zehnder (0.6 of the light into arm A, so the paths are told apart by power) with 1:1 telescopes of
    # ideal lenses in arm A. Each telescope is a focus (Gouy phase -pi) and images the beam with no free path, so
    # against arm B the field at the output's centre turns by -n pi - atan(z_A / zR) + atan(z_B / zR), z the free
    # paths from the waist (at the source), beyond k times the difference in optical path.
    w0 = 0.5
    zr = math.pi * w0**2 / LAM
    f = 10.0 if telescopes < 3 else 5.0
    els = [{"name": "BS1", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4,
            "reflectance": 0.4},
           {"name": "MA", "type": "mirror", "position": [150, 0, 0], "yaw_deg": 135, "diameter": 25.4},
           {"name": "MB", "type": "mirror", "position": [50, 100, 0], "yaw_deg": 315, "diameter": 25.4},
           {"name": "BS2", "type": "beamsplitter", "position": [150, 100, 0], "yaw_deg": 135, "diameter": 25.4},
           {"name": "out", "type": "detector", "position": [200, 100, 0], "axis": [1, 0, 0], "diameter": 25}]
    els += [{"name": f"T{i}", "type": "ideal_lens", "position": [55 + f + 2 * f * i, 0, 0], "axis": [1, 0, 0],
             "focal_length": f, "diameter": 20} for i in range(2 * telescopes)]
    hits = trace(scene_from_dict({"sources": [gaussian(w0, rays=200)], "elements": els})).detector_hits["out"]
    (ea, pa, la), (eb, pb, lb) = sorted(_path_fields(hits, np.zeros((1, 2))).values(), key=lambda t: -t[1])
    assert (pa, pb) == pytest.approx((0.3, 0.2))
    za, zb = 300 - 4 * f * telescopes, 300
    want = -telescopes * math.pi - math.atan(za / zr) + math.atan(zb / zr)
    got = np.angle(ea[0] / eb[0]) - 2 * math.pi / LAM * (la - lb)
    assert (got - want + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0, abs=2e-3)


def test_a_fold_mirror_before_an_aberrated_focus_leaves_the_coupling_unchanged():
    # A collimated beam focused by a plano-convex singlet onto a fibre, with and without a fold mirror before the
    # lens (same path length): the coupling is the same. After an odd number of reflections the transfer matrix's
    # eigenvalue branch cut falls at the focus, where the singlet's aberration spreads the beamlets' own waists to
    # either side of the plane; their amplitudes must be kept continuous from ray to ray (0.62 against 0.93 before).
    z = 50 - 5.3 / 1.5168 + 2.65 - 0.2  # the lens centre to near its best focus

    def couple(fold):
        lens = {"name": "L", "type": "lens", "r1": 25.8, "r2": math.inf, "thickness": 5.3, "diameter": 25.4,
                "material": 1.5168}
        fibre = {"name": "fibre", "type": "detector", "diameter": 5,
                 "mode_field_diameter": 2 * LAM * 50 / (math.pi * 2)}
        if fold:
            els = [{"name": "F", "type": "mirror", "position": [30, 0, 0], "yaw_deg": 135, "diameter": 25.4},
                   {**lens, "position": [30, 50, 0], "axis": [0, 1, 0]},
                   {**fibre, "position": [30, 50 + z, 0], "axis": [0, 1, 0]}]
        else:
            els = [{**lens, "position": [80, 0, 0], "axis": [1, 0, 0]},
                   {**fibre, "position": [80 + z, 0, 0], "axis": [1, 0, 0]}]
        return wave_at(els, gaussian(2.0, rays=300), "fibre")["coupling"]

    straight = couple(False)
    assert straight > 0.9
    assert couple(True) == pytest.approx(straight, abs=1e-6)


def test_the_michelson_example_traces_without_diagnostics():
    scene = load_scene_file(Path(__file__).parents[2] / "examples" / "michelson.yaml")
    out = summarize(scene, trace(scene, ghost_order=2), collisions="primitives")
    assert out["diagnostics"] == []
