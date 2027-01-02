"""Finite temporal coherence from a source's linewidth: the interference of two paths whose optical paths differ by
D is weighed by the degree of coherence |gamma(D / c)| of the line, exp(-(pi D / L)^2 / (4 ln 2)) for a Gaussian line
of FWHM dnu and exp(-pi |D| / L) for a Lorentzian one, L = c / dnu. Within one path the light stays coherent."""

import math

import pytest
from physics_bench import _michelson_data, _rows, gaussian

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.analysis import report as analysis
from optomech.scene import C_MM_MHZ

LENGTH = 200.0  # the coherence length the tests give their source, mm
MHZ = C_MM_MHZ / LENGTH


def gamma(d, shape="gaussian", length=LENGTH):
    x = math.pi * abs(d) / length
    return math.exp(-x) if shape == "lorentzian" else math.exp(-x * x / (4 * math.log(2)))


def _source(**line):
    return gaussian(0.5, rays=200, **line)


def michelson(d1, **line):
    """A Michelson whose arm along +x is d1 longer than the other (50 mm): its paths differ by 2 d1 at the output
    port 'out'; 'back' is a monitor on the port towards the source."""
    return scene_from_dict(_michelson_data(d1, **line))


H = 15.0  # arm B's detour of the Mach-Zehnder at the least, mm


def mach_zehnder(d, **line):
    """An unbalanced Mach-Zehnder, a = b = 100: arm A turns once (MA), arm B climbs a detour of H + d (MB1..MB3), so
    the paths differ by 2 (H + d) at both ports, out1 (+x) and out2 (+y). s-polarized, so the two arms' fringes are
    those of one polarization."""
    a = b = 100.0
    m = {"type": "mirror", "diameter": 12.7}
    els = [{"name": "BS1", "type": "beamsplitter", "position": [0, 0, 0], "yaw_deg": 135, "diameter": 12.7},
           {"name": "MA", **m, "position": [a, 0, 0], "yaw_deg": 135},
           {"name": "MB1", **m, "position": [0, b + H + d, 0], "yaw_deg": -45},
           {"name": "MB2", **m, "position": [a / 2, b + H + d, 0], "yaw_deg": -135},
           {"name": "MB3", **m, "position": [a / 2, b, 0], "yaw_deg": 45},
           {"name": "BS2", "type": "beamsplitter", "position": [a, b, 0], "yaw_deg": 135, "diameter": 12.7},
           {"name": "out1", "type": "detector", "position": [a + 50, b, 0], "axis": [1, 0, 0], "diameter": 25},
           {"name": "out2", "type": "detector", "position": [a, b + 50, 0], "axis": [0, 1, 0], "diameter": 25}]
    src = _source(polarization={"linear_deg": 90}, **line) | {"position": [-50, 0, 0]}
    return scene_from_dict({"sources": [src], "elements": els})


def _measure(scene, name, what):
    hits = trace(scene).detector_hits[name]
    if name == "back":
        hits = _rows(hits, hits["dir"][:, 2] > 0)
    return float(analysis.measure(hits, what)[0])


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian"])
def test_michelson_visibility_follows_the_degree_of_coherence_of_twice_the_arm_difference(shape):
    for d1 in (5.0, 20.0, 40.0):
        coherent = _measure(michelson(d1), "out", "visibility")
        partial = _measure(michelson(d1, linewidth_mhz=MHZ, line_shape=shape), "out", "visibility")
        assert coherent == pytest.approx(1.0, abs=2e-3)  # two equal beams, the one a little further spread
        assert partial == pytest.approx(gamma(2 * d1, shape) * coherent, rel=1e-9)


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian"])
def test_unbalanced_mach_zehnder_visibility_and_ports_follow_the_degree_of_coherence(shape):
    for d in (0.0, 30.0, 60.0):
        D = 2 * (H + d)
        coherent, partial = mach_zehnder(d), mach_zehnder(d, linewidth_mhz=MHZ, line_shape=shape)
        v0, v = (_measure(s, "out1", "visibility") for s in (coherent, partial))
        assert v0 == pytest.approx(1.0, abs=2e-3)  # a 50:50 splitter: two equal beams, the one a little further spread
        assert v == pytest.approx(gamma(D, shape) * v0, rel=1e-9)
        # The fringe term of each port shrinks by gamma; the two ports together hold the light whatever the line.
        p0 = [_measure(coherent, n, "port_power") for n in ("out1", "out2")]
        p = [_measure(partial, n, "port_power") for n in ("out1", "out2")]
        assert sum(p) == pytest.approx(sum(p0), abs=1e-9)
        assert p[0] - 0.5 == pytest.approx(gamma(D, shape) * (p0[0] - 0.5), abs=1e-6)


def test_michelson_ports_hold_the_input_at_any_linewidth():
    for mhz in (MHZ, 30 * MHZ, 1e6):
        out = _measure(michelson(10.0, linewidth_mhz=mhz), "out", "port_power")
        back = _measure(michelson(10.0, linewidth_mhz=mhz), "back", "port_power")
        assert out + back == pytest.approx(1.0, abs=1e-6)


def test_a_line_too_wide_for_the_arm_difference_adds_the_paths_in_power():
    # L = 0.3 mm against 2 d1 = 20 mm: no fringe, each port the sum of what its paths carry.
    scene = michelson(10.0, linewidth_mhz=1e6)
    assert _measure(scene, "out", "visibility") == pytest.approx(0.0, abs=1e-12)
    assert _measure(scene, "out", "port_power") == pytest.approx(0.5, abs=1e-6)  # R T along either arm


def test_a_vanishing_linewidth_is_today_s_coherent_result():
    plain, zero = michelson(10.0), michelson(10.0, linewidth_mhz=0)
    assert zero.sources[0].linewidth_mhz is None
    narrow = michelson(10.0, linewidth_mhz=1e-12)  # L = 3e17 mm: gamma is 1 to the last bit (Gaussian line)
    for what in ("port_power", "visibility"):
        a = _measure(plain, "out", what)
        assert _measure(zero, "out", what) == a
        assert _measure(narrow, "out", what) == a


def test_a_source_without_a_linewidth_traces_as_before():
    res = trace(michelson(10.0))
    hits = res.detector_hits["out"]
    assert "beam_coherence_mm" not in hits and "beam_lorentzian" not in hits
    out = summarize(michelson(10.0), res)
    assert "sources" not in out
    assert not {"path_difference_mm", "degree_of_coherence"} & set(out["detectors"]["out"]["wave"])


def test_the_report_gives_the_coherence_length_and_the_paths_coherence():
    scene = michelson(10.0, linewidth_mhz=MHZ, line_shape="lorentzian")
    out = summarize(scene, trace(scene))
    assert out["sources"]["src"] == {"linewidth_mhz": pytest.approx(MHZ), "line_shape": "lorentzian",
                                     "coherence_length_mm": pytest.approx(LENGTH)}
    w = out["detectors"]["out"]["wave"]
    assert w["path_difference_mm"] == pytest.approx(20.0, abs=1e-6)
    assert w["degree_of_coherence"] == pytest.approx(gamma(20.0, "lorentzian"), abs=1e-4)
    assert "path_opl_spread_mm" not in w


def test_a_linewidth_in_nm_is_its_frequency_width():
    # dnu = c dlambda / lambda^2: L = lambda^2 / dlambda.
    s = michelson(0.0, linewidth_nm=0.002).sources[0]
    assert s.coherence_length_mm == pytest.approx(633.0**2 / 0.002 * 1e-6, rel=1e-12)


def test_a_path_whose_own_optical_path_spreads_past_the_coherence_length_is_flagged():
    # The output detector turned 45 deg from the beam: a ray x across it meets the plane x tan 45 = x further on, so
    # the optical path spreads by the beam's rms width w / 2 = 0.25 mm, against L = 1 mm (the limit is a 1% loss).
    els = [{"name": "BS", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4},
           {"name": "M1", "type": "mirror", "position": [100.2, 0, 0], "yaw_deg": 180, "diameter": 25.4},
           {"name": "M2", "type": "mirror", "position": [50, 50, 0], "yaw_deg": 270, "diameter": 25.4},
           {"name": "out", "type": "detector", "position": [50, -50, 0], "yaw_deg": -45, "diameter": 25}]
    scene = scene_from_dict({"sources": [_source(linewidth_mhz=C_MM_MHZ / 1.0)], "elements": els})
    from optomech.view.shared.render import beam_report

    res = trace(scene)
    out = summarize(scene, res)
    w = out["detectors"]["out"]["wave"]
    assert w["path_opl_spread_mm"] == pytest.approx(0.25, rel=0.02)
    warning, = [d for d in out["diagnostics"] if "coherence length of 1 mm" in d and "'out'" in d]
    assert warning in beam_report(res.detector_hits["out"], res, "out", None)["diagnostics"]


def test_linewidth_keys_are_checked():
    with pytest.raises(SceneError, match="not both"):
        michelson(0.0, linewidth_mhz=1, linewidth_nm=0.001)
    with pytest.raises(SceneError, match="needs a linewidth"):
        michelson(0.0, line_shape="lorentzian")
    with pytest.raises(SceneError, match="line_shape"):
        michelson(0.0, linewidth_mhz=1, line_shape="voigt")
    with pytest.raises(SceneError, match="at least 0"):
        michelson(0.0, linewidth_mhz=-1)
    with pytest.raises(SceneError, match="at most 5%"):
        michelson(0.0, linewidth_nm=40)
    point = {"name": "p", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 633,
             "half_angle_deg": 1, "linewidth_mhz": 1}
    with pytest.raises(SceneError, match="field is traced"):
        scene_from_dict({"sources": [point], "elements": []})
