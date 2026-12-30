"""Interferometer ports: complementary outputs, a splitter's phase, the phase of reflections, unpolarized fringes
where paths meet, line foci in an arm, and the optimizer on a port."""

import math
from importlib import import_module

import numpy as np
import pytest
from physics_bench import CYL_R, CYL_T, LAM, _mach_zehnder, _michelson, _michelson_data, _path_fields, _rows, gaussian

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.engine.stream import trace_coherent
from optomech.parts.materials import refractive_index

# ---------------------------------------------------------------- interferometers: the phase of reflections, ports

def _port_powers(scene, names):
    """port_power at each named detector; at the monitor 'back', of the light that returns towards the source."""
    from optomech.analysis import report as analysis

    res = trace(scene)
    out = []
    for name in names:
        h = res.detector_hits[name]
        if name == "back":
            h = _rows(h, h["dir"][:, 2] > 0)
        out.append(float(analysis.measure(h, "port_power")[0]))
    return out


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
    from optomech.view.irradiance import detector_image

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
    from optomech.view.payload import ray_path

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


def test_michelson_ports_share_the_input_at_any_arm_offset():
    # A lossless 50:50 splitter (r = i sqrt(R), t = sqrt(T)) and mirrors (r = -1): the output port, reached by R T
    # along either arm, carries P0 (1 + cos(4 pi dL / lambda)) / 2, and the port back towards the source (R^2 along
    # one arm, T^2 along the other, a reflection apart) the rest.
    for frac in (0.0, 0.125, 0.25, 0.375):
        out, back = _port_powers(scene_from_dict(_michelson_data(d1=frac * LAM)), ("out", "back"))
        assert out + back == pytest.approx(1.0, abs=1e-6)
        assert out == pytest.approx((1 + math.cos(4 * math.pi * frac)) / 2, abs=1e-6)


def test_michelson_ports_hold_when_the_returns_overfill_the_splitter():
    # A lens focuses the input 60 mm before the splitter, so the returns of equal arms overfill its 25.4 mm plane:
    # part of each passes beside it, and the return of one arm that missed the splitter reaches the port where the
    # other arm's light would, in phase and by as many reflections, but with another share of the power. The two arms
    # stay two paths, two equal fields: the port carries 2 P cos^2(2 pi dL / lambda), P the power there. The third
    # path (3% of it, the rest of one arm's return beside the splitter) meets that arm's cut edge: it shifts the
    # port by about 1% of its brightest, and keeps the dark fringe that far from 0. Before SEAM_POWER the third path
    # joined both arms into one piece of the beam: no paths, no port_power.
    lam = 532e-6
    ports = []

    def scene(d):
        els = [{"name": "L", "type": "ideal_lens", "position": [40, 0, 0], "axis": [1, 0, 0], "focal_length": 50,
                "diameter": 25.4},
               {"name": "BS", "type": "beamsplitter", "position": [150, 0, 0], "yaw_deg": 135, "diameter": 25.4},
               {"name": "M", "type": "mirror", "position": [250 + d, 0, 0], "yaw_deg": 180, "diameter": 25.4},
               {"name": "F", "type": "mirror", "position": [150, 100, 0], "yaw_deg": 270, "diameter": 25.4},
               {"name": "screen", "type": "detector", "position": [150, -300, 0], "axis": [0, -1, 0], "diameter": 80}]
        return scene_from_dict({"sources": [gaussian(1.5, wavelength_nm=532, rays=400)], "elements": els})

    from optomech import wave
    from optomech.analysis import report as analysis

    for frac in (0.0, 0.125, 0.25):
        hits = trace(scene(frac * lam)).detector_hits["screen"]
        assert [len(wave.paths(b)) >= 2 for b in wave.groups(hits)] == [True]
        ports.append(float(analysis.measure(hits, "port_power")[0]))
        assert ports[-1] / ports[0] == pytest.approx(math.cos(2 * math.pi * frac) ** 2, abs=0.015)
        if frac == 0:
            assert ports[0] == pytest.approx(2 * float(hits["power"].sum()), rel=0.03)


def test_mach_zehnder_ports_are_complementary():
    # Periscope: each arm's image turned by 90 deg out of the table plane, where sqrt det of the ray map sits on its
    # branch cut. Equal arms there (200 mm): at out2 arm A arrives by t (-1)^2 t and arm B by r (-1)^2 r, opposite in
    # sign: as dark as their amplitudes allow. (The flat one, whose arms reach out1 after 2 and 3 reflections, names
    # no polarization and is traced as unpolarized light: 0.5 at each port,
    # test_paths_that_meet_in_a_scene_without_polarization_are_traced_as_unpolarized_light.)
    for frac in (0.0, 0.125, 0.25):
        a, b = _port_powers(_mach_zehnder(frac * LAM, True), ("out1", "out2"))
        assert a + b == pytest.approx(1.0, abs=1e-6)
        if frac == 0.0:
            dark = (math.sqrt(0.6 * 0.5) - math.sqrt(0.4 * 0.5)) ** 2  # unequal arms (0.3 and 0.2) leave a little light
            assert b == pytest.approx(dark, abs=1e-6) and a == pytest.approx(1 - dark, abs=1e-6)


def _square_mach_zehnder(d=0.0, reflectance=0.5, transmittance=None, phase_deg=None, polarization=None, arm=None,
                         rays=200, w0=0.5, out1_at=200.0):
    """A Mach-Zehnder whose arms take one mirror each (2 reflections to out1 by either arm, 1 and 3 to out2: the same
    parity, so s and p light make the same fringe). BS1 at x = 50 sends arm A on along +x to MA (x = 150 + d), which
    turns it to +y, to BS2 at (150, 100); arm B goes up to MB at (50, 100), which turns it to +x. Both arms 200 mm.
    out1 (+x, at x = out1_at) takes arm A's reflection at BS2 and arm B's transmission; out2 (+y) the others. Both
    splitters have the given reflectance, transmittance and phase_deg. arm: elements put in arm A."""
    split = {"type": "beamsplitter", "yaw_deg": 135, "diameter": 25.4, "reflectance": reflectance}
    if transmittance is not None:
        split["transmittance"] = transmittance
    if phase_deg is not None:
        split["phase_deg"] = phase_deg
    mirror = {"type": "mirror", "diameter": 25.4}
    els = [{"name": "BS1", **split, "position": [50, 0, 0]},
           {"name": "BS2", **split, "position": [150, 100, 0]},
           {"name": "MA", **mirror, "position": [150 + d, 0, 0], "yaw_deg": 135},
           {"name": "MB", **mirror, "position": [50, 100, 0], "yaw_deg": -45},
           {"name": "out1", "type": "detector", "position": [out1_at, 100, 0], "axis": [1, 0, 0], "diameter": 25},
           {"name": "out2", "type": "detector", "position": [150, 150, 0], "axis": [0, 1, 0], "diameter": 25},
           *(arm or [])]
    src = gaussian(w0, rays=rays)
    if polarization is not None:
        src["polarization"] = polarization
    return scene_from_dict({"sources": [src], "elements": els})


@pytest.mark.parametrize("phase_deg", [80.0, 90.0, 100.0, -95.0])
@pytest.mark.parametrize("polarization", [None, {"linear_deg": 0}, {"linear_deg": 90}])
def test_a_lossy_splitter_of_a_stated_phase_gives_the_closed_form_ports(phase_deg, polarization):
    # Two splitters of R = T = 0.4 and r = sqrt(R) e^(i phi), t = sqrt(T), mirrors -1, arm A longer by d (delta = k d):
    # out1 = -(t r e^(i delta) + r t), so |out1|^2 = 2 R T (1 + cos delta) for any phi; out2 = -(t t e^(i delta) + r r),
    # so |out2|^2 = T^2 + R^2 + 2 R T cos(delta - 2 phi). The two ports sum to (R + T)^2 only at phi = +-90; 1 - R - T
    # = 0.2 of the light is lost at each pass. The scalar field and the polarized one (s and p alike) carry the same
    # phase.
    R = T = 0.4
    for frac in (0.0, 0.125, 0.3):
        delta = 2 * math.pi * frac
        a, b = _port_powers(_square_mach_zehnder(frac * LAM, R, T, phase_deg, polarization), ("out1", "out2"))
        assert a == pytest.approx(2 * R * T * (1 + math.cos(delta)), abs=1e-6)
        assert b == pytest.approx(T * T + R * R + 2 * R * T * math.cos(delta - 2 * math.radians(phase_deg)), abs=1e-6)


def test_a_splitter_phase_that_breaks_energy_conservation_is_refused():
    from optomech.scene import splitter_phase_range

    # |cos phi| <= (1 - R - T) / (2 sqrt(R T)): R = T = 0.4 allows |cos phi| <= 0.25, phi from 75.52 to 104.48 deg.
    lo, hi = splitter_phase_range(0.4, 0.4)
    assert (lo, hi) == pytest.approx((math.degrees(math.acos(0.25)), 180 - math.degrees(math.acos(0.25))))
    assert splitter_phase_range(0.5, 0.5) == pytest.approx((90.0, 90.0))
    assert splitter_phase_range(0.1, 0.1) == (0.0, 180.0)  # (1 - 0.2) / 0.2 = 4: any phase
    # At the bound the scattering matrix [[r, t], [t, r]] has an eigenvalue of modulus 1; beyond it, above 1.
    for phi, ok in ((lo, True), (lo - 0.5, False), (hi + 0.5, False), (-lo, True)):
        r, t = math.sqrt(0.4) * np.exp(1j * math.radians(phi)), math.sqrt(0.4)
        top = np.linalg.svd(np.array([[r, t], [t, r]]), compute_uv=False)[0]
        assert (top <= 1 + 1e-12) == ok
    _square_mach_zehnder(reflectance=0.4, transmittance=0.4, phase_deg=lo + 1e-6)
    with pytest.raises(SceneError, match=r"breaks energy conservation.*75\.5\d* to 104\.4\d* deg"):
        _square_mach_zehnder(reflectance=0.4, transmittance=0.4, phase_deg=70)
    with pytest.raises(SceneError, match=r"only \+-90 deg \(it is lossless"):
        _square_mach_zehnder(reflectance=0.5, phase_deg=80)
    with pytest.raises(SceneError, match="'phase_deg' is the phase"):
        _square_mach_zehnder(reflectance=0.4, transmittance=0.4, phase_deg="ninety")
    with pytest.raises(SceneError, match="'phase_deg' is for a plain splitter"):
        scene_from_dict({"sources": [gaussian(0.5)], "elements": [
            {"name": "P", "type": "beamsplitter", "polarizing": True, "phase_deg": 90, "position": [50, 0, 0],
             "yaw_deg": 135, "diameter": 25.4}]})
    with pytest.raises(SceneError, match="needs 'reflectance' and 'transmittance' as numbers"):
        _square_mach_zehnder(reflectance={"edge_nm": 500, "below": 0.1, "above": 0.4}, transmittance=0.4,
                             phase_deg=80)


def test_an_arm_with_one_mirror_more_is_a_closed_form_pi_apart():
    # The flat Mach-Zehnder: arm A (t, mirror, r) against arm B (r, mirror, mirror, t) differs by pi (one mirror
    # more) beyond the Gouy phases of their free paths from the waist (300 and 270.71 mm) and k times their optical
    # paths. Without the reflections' phase and the turned branch of sqrt det it came out pi/2 off. That is s light
    # (along y, out of the table plane); p light (along x) takes -r at each reflection in the frame that follows the
    # ray, so its arms are a further pi apart: in phase.
    w0 = 0.5
    zr = math.pi * w0**2 / LAM
    za, zb = 300.0, 200 + 50 * math.sqrt(2)
    for polarization, mirrors in (({"linear_deg": 90}, 1), ({"linear_deg": 0}, 0)):
        hits = trace(_mach_zehnder(polarization=polarization)).detector_hits["out1"]
        (ea, pa, la), (eb, pb, lb) = sorted(_path_fields(hits, np.zeros((1, 2))).values(), key=lambda t: -t[1])
        assert (pa, pb) == pytest.approx((0.3, 0.2))
        want = mirrors * math.pi - math.atan(za / zr) + math.atan(zb / zr)
        got = np.angle(ea[0] / eb[0]) - 2 * math.pi / LAM * (la - lb)
        assert (got - want + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0, abs=2e-3)


def test_paths_that_meet_in_a_scene_without_polarization_are_traced_as_unpolarized_light():
    # The flat Mach-Zehnder names no polarization: its light is unpolarized. Its arms reach out1 after 2 and 3
    # reflections (out2 after 1 and 3), so s light's fringe P_s = Pa + Pb + 2 sqrt(Pa Pb) |gamma| cos(phi) and p light's
    # P_p (phi + pi) are complementary, and unpolarized light, their mean, shows no fringe: Pa + Pb at each port
    # (0.3 + 0.2 at out1, 0.2 + 0.3 at out2) at any arm offset, visibility 0, as `polarization: unpolarized` gives.
    from optomech.analysis import report as analysis

    for frac in (0.0, 0.125, 0.25):
        res = trace(_mach_zehnder(frac * LAM))
        assert res.unpolarized_interference == {"src": ["out1", "out2"]}
        for name in ("out1", "out2"):
            h = res.detector_hits[name]
            assert set(np.unique(h["pol_copy"]).tolist()) == {0, 1}
            assert float(analysis.measure(h, "port_power")[0]) == pytest.approx(0.5, abs=1e-9)
            assert float(analysis.measure(h, "visibility")[0]) == pytest.approx(0.0, abs=1e-9)
        named = trace(_mach_zehnder(frac * LAM, polarization="unpolarized"))
        assert named.unpolarized_interference == {}
        for name in ("out1", "out2"):
            assert np.array_equal(res.detector_hits[name]["beam_c"], named.detector_hits[name]["beam_c"])
    # The report says so; the unpolarized trace is not a diagnostic.
    scene = _mach_zehnder()
    out = summarize(scene, trace(scene), collisions="primitives")
    assert out["unpolarized_interference"] == {"src": ["out1", "out2"]}
    # One path per detector (a splitter that sends its two halves to two detectors): traced once, as before.
    els = [{"name": "BS", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4},
           {"name": "T", "type": "detector", "position": [100, 0, 0], "axis": [1, 0, 0], "diameter": 25},
           {"name": "R", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 25}]
    res = trace(scene_from_dict({"sources": [gaussian(0.5, rays=200)], "elements": els}))
    assert res.unpolarized_interference == {}
    assert all("jones" not in h for h in res.detector_hits.values())


def _gaussian_axis(steps, zr, k):
    """One axis of a Gaussian beam from its waist (q0 = -i zR) through paraxial steps, in the reduced ABCD convention
    (det 1): ("free", length, index) or ("face", radius, n1, n2). Returns q at the end and the phase of the axis's
    amplitude factor (A + B / q0)^(-1/2), with arg(A + B / q0) followed continuously along the way (sampled every
    10 um, against a Rayleigh range of 2 mm or more at these foci): -pi/2 per line focus, the 1D Gouy phase."""
    q0 = -1j * zr
    M = np.eye(2)
    args = [0.0]
    for step in steps:
        if step[0] == "free":
            _, d, n = step
            for z in np.linspace(0, d, max(int(d / 0.01), 2))[1:]:
                A, B = M[0, 0] + M[1, 0] * z / n, M[0, 1] + M[1, 1] * z / n
                args.append(float(np.angle(A + B / q0)))
            M = np.array([[1, d / n], [0, 1]]) @ M
        else:
            _, R, n1, n2 = step
            M = np.array([[1, 0], [-(n2 - n1) / R if math.isfinite(R) else 0.0, 1]]) @ M
    phase = np.unwrap(np.array(args))[-1]
    (A, B), (C, D) = M
    return (A * q0 + B) / (C * q0 + D), -phase / 2


def _overlap_1d(qa, pa_phase, qb, pb_phase, k):
    """<u_a|u_b> of two unit-power 1D Gaussians u = c exp(i phase) exp(i k x^2 / (2 q)) on one axis."""
    def norm(q):
        return (k * (1 / q).imag / math.pi) ** 0.25
    a = -0.5j * k * (1 / qb - np.conj(1 / qa))
    return norm(qa) * norm(qb) * np.exp(1j * (pb_phase - pa_phase)) * np.sqrt(math.pi / a)


@pytest.mark.parametrize("lenses", [1, 2])
def test_an_arm_with_cylinder_lenses_keeps_the_gouy_phase_of_each_line_focus(lenses):
    # The square Mach-Zehnder (lossless 50:50 splitters, 2 reflections to out1 by either arm, 1 and 3 to out2), out1
    # 250 mm past BS2. Arm A holds a plano-convex N-BK7 cylinder (f about 50 mm, AR coated: no loss) at x = 70, curved
    # across the table: its beam comes to a line focus at about x = 119 and arrives at out1 some 380 mm beyond it.
    # With a second cylinder at y = 40 on arm A's second leg the line focus is imaged again (about 170 mm past it), so
    # the horizontal axis focuses twice before the detector and the vertical one never: the case of an astigmatic
    # beam's second focus, where sqrt_det's branch is off by a sign on that axis (wave._branch_signs). Each axis of
    # each arm follows the closed-form ABCD of the thick lenses and free paths from the waist at the source; its
    # amplitude (A + B / q0)^(-1/2) turns by -pi/2 per line focus. Against that: (1) arm A's field against arm B's at
    # the centre of out1, beyond k times their optical paths; (2) the port powers, Pa + Pb + 2 Re(<E_A|E_B>) at out1
    # and Pa + Pb - 2 Re(<E_A|E_B>) at out2 (arm B's two splitter reflections there against arm A's none: i^2, pi),
    # with each arm's field the separable Gaussian of those q's and phases and k times its optical path. out2, 300 mm
    # along the light, lies between the relay's two line foci.
    from optomech.analysis import report as analysis

    w0 = 0.5
    k, zr = 2 * math.pi / LAM, math.pi * w0**2 / LAM
    n = float(refractive_index("N-BK7", np.array([0.633])).item())

    def lens(name, position, axis):
        return {"name": name, "type": "lens", "r1": CYL_R, "r2": math.inf, "thickness": CYL_T, "material": "N-BK7",
                "diameter": 25.4, "cylinder_deg": 0.0, "position": position, "axis": axis, "ar_reflectance": 0.0}

    arm = [lens("C1", [70, 0, 0], [1, 0, 0])] + ([lens("C2", [150, 40, 0], [0, 1, 0])] if lenses == 2 else [])
    scene = _square_mach_zehnder(arm=arm, rays=400, out1_at=400.0)
    res = trace(scene)

    def glass(R):
        return [("face", R, 1.0, n), ("free", CYL_T, n), ("face", math.inf, n, 1.0)]

    def closed_form(end):
        """Each arm's q and phase on each axis at a detector `end` mm along the light from the source: (x of A,
        y of A, B on either axis)."""
        if lenses == 1:
            curved = [("free", 67.5, 1.0), *glass(CYL_R), ("free", end - 77.5, 1.0)]
        else:
            curved = [("free", 67.5, 1.0), *glass(CYL_R), ("free", 115.0, 1.0), *glass(CYL_R),
                      ("free", end - 197.5, 1.0)]
        flat = [("free", end - lenses * CYL_T * (1 - 1 / n), 1.0)]
        return _gaussian_axis(curved, zr, k), _gaussian_axis(flat, zr, k), _gaussian_axis([("free", end, 1.0)], zr, k)

    (qax, pax), (qay, pay), (qb, pb_) = closed_form(500.0)
    assert round((pay - pax) / (math.pi / 2)) == lenses  # the closed form itself counts the line foci

    # (1) arm A (the longer optical path: it crosses the glass) against arm B at the centre of out1: the amplitude
    # there is c_x c_y, whose phase is the factors' (the curvature adds none at the centre)
    (ea, pa, la), (eb, pb, lb) = sorted(_path_fields(res.detector_hits["out1"], np.zeros((1, 2))).values(),
                                        key=lambda t: -t[2])
    assert la - lb == pytest.approx(lenses * CYL_T * (n - 1), abs=1e-6)
    assert (pa, pb) == pytest.approx((0.25, 0.25), abs=1e-6)
    want = (pax + pay) - 2 * pb_
    got = np.angle(ea[0] / eb[0]) - k * (la - lb)
    assert (got - want + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0, abs=5e-3)

    # (2) the port powers from the overlap of the two arms' Gaussians, at out1 (500 mm) and out2 (300 mm)
    for name, end, sign in (("out1", 500.0, 1), ("out2", 300.0, -1)):
        (qax, pax), (qay, pay), (qb, pb_) = closed_form(end)
        overlap = _overlap_1d(qax, pax, qb, pb_, k) * _overlap_1d(qay, pay, qb, pb_, k) * np.exp(1j * k * (lb - la))
        assert abs(overlap) > 0.1  # a fringe to see
        got = float(analysis.measure(res.detector_hits[name], "port_power")[0])
        assert got == pytest.approx(0.5 + sign * 2 * 0.25 * overlap.real, abs=2e-3), name


def test_visibility_of_unequal_arms_is_the_overlap_of_their_gaussians():
    # Arms 80 and 50 mm from a waist of 0.1 mm at the source: two Gaussian beams of different size and curvature at
    # the output, |gamma| = |<E1|E2>| / sqrt(P1 P2) (as in the ring-fringe test), and with equal powers the
    # visibility 2 |<E1|E2>| / (P1 + P2) is |gamma|. Equal arms: 1; one arm alone: 0.
    from optomech.analysis import report as analysis

    w0, arm1, arm2 = 0.1, 80.0, 50.0
    k, zr = 2 * math.pi / LAM, math.pi * w0**2 / LAM
    q1, q2 = 100 + 2 * arm1 - 1j * zr, 100 + 2 * arm2 - 1j * zr
    a = -0.5j * k * (1 / q2 - 1 / q1.conjugate())
    overlap = math.pi * np.exp(1j * k * (q2.real - q1.real)) / (q1.conjugate() * q2 * a)
    p = [math.pi / (abs(q) ** 2 * k * (1 / q).imag) for q in (q1, q2)]
    gamma = abs(overlap) / math.sqrt(p[0] * p[1])

    def visibility(scene):
        return float(analysis.measure(trace(scene).detector_hits["out"], "visibility")[0])

    assert visibility(_michelson(w0, arm1, arm2)) == pytest.approx(gamma, abs=3e-4)
    assert visibility(_michelson(w0, arm1, arm1)) == pytest.approx(1.0, abs=1e-6)
    assert visibility(_michelson(w0, arm1, arm2, block=2)) == 0.0


def test_the_optimizer_darkens_a_michelson_port_by_moving_one_mirror():
    # From a half-bright output (arm offset lambda / 8) to the dark fringe at lambda / 4: a target on a detector
    # that the light reaches along two paths, within a range of 300 nm (the finite-difference step is 10 nm).
    from optomech.optimize.solver import optimize_dict

    data = _michelson_data(d1=LAM / 8)
    data["optimize"] = {"variables": [{"of": "M1", "vary": "x", "range": 3e-4}],
                        "targets": [{"at": "out", "measure": "port_power", "target": 0.0, "tolerance": 1e-3}]}
    result, solved = optimize_dict(data)
    (t,) = result["targets"]
    assert t["start"] == pytest.approx(0.5, abs=1e-6)
    assert t["met"] and t["value"] < 1e-3
    shift = solved["elements"][1]["position"][0] - 100
    assert shift % (LAM / 2) == pytest.approx(LAM / 4, abs=2e-6)  # a dark fringe: lambda / 4 + n lambda / 2


def test_the_optimizer_brings_the_visibility_to_one_by_removing_a_tilt():
    # An end mirror turned by 0.02 deg tilts its beam by 0.04 deg against the other: the overlap of the two
    # Gaussians (w0 = 0.5 mm) is exp(-(pi w0 alpha / lambda)^2 / 2), about 0.22. Turning the mirror back gives 1.
    from optomech.optimize.solver import optimize_dict

    data = _michelson_data(tilt_deg=0.02)
    data["optimize"] = {"variables": [{"of": "M1", "vary": "yaw_deg", "range": 0.05}],
                        "targets": [{"at": "out", "measure": "visibility", "target": 1.0, "tolerance": 1e-3}]}
    alpha = 2 * math.radians(0.02)
    result, solved = optimize_dict(data)
    (t,) = result["targets"]
    assert t["start"] == pytest.approx(math.exp(-(math.pi * 0.5 * alpha / LAM) ** 2 / 2), abs=1e-3)
    assert t["met"] and t["value"] > 0.999
    assert solved["elements"][1]["yaw_deg"] == pytest.approx(180.0, abs=1e-3)


@pytest.mark.parametrize("diameter", [0.5, 0.61])
def test_partial_monitor_preserves_visibility_and_power_of_tilted_arms(diameter):
    from physics_bench import det

    from optomech import wave

    data = _michelson_data(tilt_deg=0.02, rays=200, back=False)
    plain = trace(scene_from_dict(data)).detector_hits["out"]
    data["elements"].append(dict(det(20), type="monitor", name="M", diameter=diameter))
    hits = trace(scene_from_dict(data)).detector_hits["out"]
    # Each physical arm used to be split into two pieces. Selecting the brightest two
    # then measured the contrast of just the inner or outer annulus.
    (b,) = wave.groups(hits)
    assert wave.path_count(b) == 2 and not hits["beam_edge"].any()
    assert np.unique(hits["pol_copy"], return_counts=True)[1].tolist() == [400, 400]
    assert 0.2 < wave.visibility(plain)[0] < 0.25
    assert wave.visibility(hits)[0] == pytest.approx(wave.visibility(plain)[0], abs=1e-8)
    assert wave.port_power(hits)[0] == pytest.approx(wave.port_power(plain)[0], abs=1e-8)


def test_equal_power_arm_diagnostics_do_not_depend_on_monitor_order():
    from physics_bench import det

    from optomech.analysis.report import fiber_report

    data = _michelson_data(tilt_deg=0.015, rays=200, back=False)
    data["elements"][-1]["mode_field_diameter"] = 1
    plain = fiber_report(trace(scene_from_dict(data), wave=False).detector_hits["out"])
    data["elements"].append(dict(det(20), type="monitor", name="M", diameter=0.5))
    monitored = fiber_report(trace(scene_from_dict(data), wave=False).detector_hits["out"])
    assert monitored == plain
    assert plain["beam_coupling"] > 0.99 and plain["coupling"] < 0.6
