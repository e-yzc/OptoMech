"""Polarization in the engine against tests/helpers/polar_reference.py (a plain-NumPy Jones and Fresnel reference): Fresnel s
and p, TIR phase, polarizers, waveplates, PBS, Faraday isolator. The reference's own checks run here too.

Polarization is read from the trace's detector hits: "jones" (E in the
detector's local x, y) and "pol_copy" (the two copies of unpolarized light). Tests of features not yet in the engine
are strict xfails: a feature landing turns them into XPASS failures, for the integrator to flip."""

import math

import numpy as np
import polar_reference as pref
import pytest
from physics_bench import CHIEF_ONLY, det, entry_face, monitor, window
from polar_reference import (  # noqa: F401  (the reference's own checks run with this file too)
    test_reference_brewster_angle_reflects_no_p,
    test_reference_faraday_isolator,
    test_reference_frames_and_stokes,
    test_reference_fresnel_rhomb_makes_a_quarter_wave,
    test_reference_matches_the_textbook_angle_forms,
    test_reference_normal_incidence_reflects_the_index_contrast,
    test_reference_polarizers,
    test_reference_polarizing_beamsplitter,
    test_reference_reflected_and_transmitted_power_add_to_one,
    test_reference_total_internal_reflection_reflects_everything_with_the_textbook_phase,
    test_reference_waveplates,
    test_reference_world_fields_reflect_and_refract_as_the_textbook,
)

from optomech import SceneError, scene_from_dict, summarize, trace


def pol_src(polarization=None, **extra):
    s = {**CHIEF_ONLY, **extra}
    if polarization is not None:
        s["polarization"] = polarization
    return s


def pol_el(kind, x, name=None, **params):
    return {"name": name or kind[0].upper(), "type": kind, "position": [x, 0, 0], "axis": [1, 0, 0], "diameter": 25,
            **params}


def pol_pbs(x=20.0, **extra):
    return {"name": "PBS", "type": "beamsplitter", "position": [x, 0, 0], "yaw_deg": 45, "cube_side": 10,
            "diameter": 14, "polarizing": True, **extra}


def pol_run(elements, source=None, **kw):
    scene = scene_from_dict({"sources": [source or pol_src()], "elements": elements})
    res = trace(scene, **kw)
    return scene, res, summarize(scene, res)


def det_power(res, name="det"):
    # from the hits, not the report (which rounds to 6 digits)
    hits = res.detector_hits.get(name)
    return 0.0 if hits is None else float(hits["power"].sum())


def jones_at(res, name="det", row=0):
    return np.asarray(res.detector_hits[name]["jones"][row], dtype=complex)


def stokes_at(res, name="det", row=0):
    return pref.stokes(jones_at(res, name, row))


def _detector_along(name, start, direction, distance=30.0):
    d = np.asarray(direction, float)
    return {"name": name, "type": "detector", "position": list(np.asarray(start, float) + distance * d),
            "axis": d.tolist(), "diameter": 10}


@pytest.mark.parametrize("theta_deg", [20.0, 50.0, 70.0])
def test_polarized_face_passes_s_and_p_by_the_fresnel_equations(theta_deg):
    """One face met at theta (entry_face: it leaves square on, where s and p pass alike): p (in the table plane, the
    source's local x) passes T_p, s (up) passes T_s, and light at 45 deg leaves linear at atan(t_s / t_p)."""
    n, theta = 1.7, math.radians(theta_deg)
    Rs, Rp, Ts, Tp = pref.fresnel_powers(1.0, n, theta)
    _, _, ts, tp = pref.fresnel(1.0, n, theta)
    r0 = ((n - 1) / (n + 1)) ** 2
    face = entry_face(n, theta_deg)
    k = pref.refract_field([0, 1, 0], [1, 0, 0], face["axis"], 1.0, n)[1]  # the ray inside, and after it leaves
    detector = _detector_along("det", [50, 0, 0], k)
    for deg, T, s1 in ((0, Tp, 1.0), (90, Ts, -1.0)):
        _, res, _ = pol_run([face, detector], pol_src({"linear_deg": deg}))
        assert det_power(res) == pytest.approx(T * (1 - r0), abs=1e-9)
        assert stokes_at(res) == pytest.approx([1, s1, 0, 0], abs=1e-9)
    _, res, _ = pol_run([face, detector], pol_src({"linear_deg": 45}))
    assert det_power(res) == pytest.approx((Tp + Ts) / 2 * (1 - r0), abs=1e-9)
    want = pref.normalized([tp.real, ts.real])
    assert stokes_at(res) == pytest.approx(pref.stokes(want), abs=1e-9)
    assert np.linalg.norm(jones_at(res)) == pytest.approx(1, abs=1e-12)  # E is unit; the power carries the rest


def test_brewster_window_passes_all_p_light():
    n = 1.5
    tb = pref.brewster(1.0, n)
    Rs = pref.fresnel_powers(1.0, n, tb)[0]
    w = window(n, yaw=math.degrees(tb))
    _, res, _ = pol_run([w, det(100)], pol_src({"linear_deg": 0}))
    assert det_power(res) == pytest.approx(1, abs=1e-12)
    assert stokes_at(res) == pytest.approx([1, 1, 0, 0], abs=1e-9)
    _, res, _ = pol_run([w, det(100)], pol_src({"linear_deg": 90}))
    assert det_power(res) == pytest.approx((1 - Rs) ** 2, abs=1e-9)  # inside, the second face is at Brewster's too
    assert stokes_at(res) == pytest.approx([1, -1, 0, 0], abs=1e-9)
    # The face alone reflects p light at Brewster's angle with no power (to rounding: a child ray of about 1e-32 on
    # one platform, none at all on another, so the detector may have no ghost hits) and s light
    # with Rs. Only the face and a detector where its reflection goes: a detector in the passing light would
    # shadow it.
    back = det(50, -60, axis=(0, -1, 0), name="back", diameter=200)
    face = entry_face(n, math.degrees(tb))
    _, res, _ = pol_run([face, back], pol_src({"linear_deg": 0}), ghost_order=1)
    assert float(res.ghost_hits.get("back", {"power": np.zeros(0)})["power"].sum()) == pytest.approx(0, abs=1e-15)
    _, res, _ = pol_run([face, back], pol_src({"linear_deg": 90}), ghost_order=1)
    assert float(res.ghost_hits["back"]["power"].sum()) == pytest.approx(Rs, rel=1e-12)


@pytest.mark.parametrize("yaw", [0.0, 30.0, 56.31, 70.0])
def test_unpolarized_light_through_a_tilted_window_is_two_incoherent_copies(yaw):
    """The first face polarizes unpolarized light partly and the second meets that light: ((1 - R_s)^2 + (1 - R_p)^2)
    / 2, not the unpolarized trace's (1 - (R_s + R_p) / 2)^2. The two copies are E along the source's local x and y,
    half the power each (contract, decision 3)."""
    n = 1.5
    Rs, Rp, _, _ = pref.fresnel_powers(1.0, n, math.radians(yaw))
    w = {**window(n, yaw=yaw), "diameter": 60}
    _, res, _ = pol_run([w, det(100)], pol_src("unpolarized"))
    exact = ((1 - Rs) ** 2 + (1 - Rp) ** 2) / 2
    assert det_power(res) == pytest.approx(exact, abs=1e-9)
    hits = res.detector_hits["det"]
    assert sorted(hits["pol_copy"].tolist()) == [0, 1]
    # the copies leave as they came, along p (local x) and s (local y), each with its own share
    by_copy = sorted((float(pref.stokes(j)[1]), float(p)) for j, p in zip(hits["jones"], hits["power"]))
    want = sorted([(1.0, (1 - Rp) ** 2 / 2), (-1.0, (1 - Rs) ** 2 / 2)])
    assert [v for pair in by_copy for v in pair] == pytest.approx([v for pair in want for v in pair], abs=1e-9)
    if yaw == 0:  # square on, the copies change nothing
        plain = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [w, det(100)]})
        assert det_power(res) == pytest.approx(det_power(trace(plain)), abs=1e-12)


def _rhomb():
    """Two total internal reflections in one plane, each at 54.6 deg inside n = 1.51, off the flat faces of two
    hemispheres at their centres, so the light enters and leaves each square on (as on branch `polarization`)."""
    n, theta = 1.51, math.radians(54.6)
    R = t = 10.0

    def hemisphere(name, centre, a):
        return {"name": name, "type": "lens", "position": [centre[0] + a[0] * t / 2, centre[1] + a[1] * t / 2, 0],
                "axis": [a[0], a[1], 0], "r1": math.inf, "r2": -R, "thickness": t, "diameter": 18, "material": n}

    def turn(v, ang):
        return (v[0] * math.cos(ang) - v[1] * math.sin(ang), v[0] * math.sin(ang) + v[1] * math.cos(ang))

    u_in = turn((0.0, -1.0), theta)
    start = (-40 * u_in[0], -40 * u_in[1])
    out1 = (u_in[0], -u_in[1])
    c2 = (60 * out1[0], 60 * out1[1])
    a2 = turn((-out1[0], -out1[1]), theta)
    dot = out1[0] * a2[0] + out1[1] * a2[1]
    d2 = (out1[0] - 2 * dot * a2[0], out1[1] - 2 * dot * a2[1])
    end = (c2[0] + 40 * d2[0], c2[1] + 40 * d2[1])
    source = {**CHIEF_ONLY, "position": [*start, 0], "axis": [u_in[0], u_in[1], 0]}
    detector = {"name": "det", "type": "detector", "position": [*end, 0], "axis": [d2[0], d2[1], 0], "diameter": 5}
    faces = ((0.0, 1.0, 0.0), (a2[0], a2[1], 0.0))
    return n, theta, [hemisphere("H1", (0, 0), (0, 1)), hemisphere("H2", c2, a2), detector], source, faces


def test_total_internal_reflection_phase_makes_a_fresnel_rhomb_circular():
    n, theta, elements, source, faces = _rhomb()
    delta = pref.tir_retardance(1 / n, theta)
    rs, rp, _, _ = pref.fresnel(n, 1.0, theta)
    e, k = pref.field(pref.linear(45), source["axis"]), np.asarray(source["axis"], float)
    for normal in faces:
        e, k = pref.reflect_field(e, k, normal, rs, rp)
    want = pref.stokes(pref.jones_of(e, elements[-1]["axis"]))
    assert abs(want[3]) == pytest.approx(abs(math.sin(2 * delta)), abs=1e-12) and abs(want[3]) > 0.99999
    _, res, _ = pol_run(elements, {**source, "polarization": {"linear_deg": 45}})
    assert res.total_internal_reflections == 2
    assert stokes_at(res) == pytest.approx(want, abs=1e-9)
    # s or p alone keeps its state through the rhomb and loses only at the four square-on faces
    for deg in (0, 90):
        _, res, _ = pol_run(elements, {**source, "polarization": {"linear_deg": deg}})
        assert abs(stokes_at(res)[1]) == pytest.approx(1, abs=1e-9)
        assert det_power(res) == pytest.approx((1 - ((n - 1) / (n + 1)) ** 2) ** 4, abs=1e-9)


@pytest.mark.parametrize("state", [{"linear_deg": 30}, {"linear_deg": 0}, {"circular": "right"}])
def test_a_fold_mirror_reflects_as_an_ideal_metal(state):
    """r_s = r_p = -1: the field's tangential part flips. Linear light at alpha arrives at -alpha in the frame of a
    detector facing the folded beam, right circular light arrives left circular, all the power arrives."""
    mirror = {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4}
    j0 = pref.linear(state["linear_deg"]) if "linear_deg" in state else pref.circular(state["circular"])
    normal = [math.cos(math.radians(135)), math.sin(math.radians(135)), 0]
    e = pref.reflect_field(pref.field(j0, [1, 0, 0]), [1, 0, 0], normal, -1, -1)[0]
    want = pref.stokes(pref.jones_of(e, [0, 1, 0]))
    _, res, _ = pol_run([mirror, det(100, 50, axis=(0, 1, 0))], pol_src(state))
    assert det_power(res) == pytest.approx(1, abs=1e-12)
    assert stokes_at(res) == pytest.approx(want, abs=1e-12)
    if "circular" in state:
        assert want[3] == pytest.approx(-1, abs=1e-12)
    else:
        assert pref.linear_angle_deg(jones_at(res)) == pytest.approx(-state["linear_deg"], abs=1e-9)


def test_malus_law():
    for theta in (0, 20, 45, 70, 90):
        _, res, _ = pol_run([pol_el("polarizer", 10, transmission_axis_deg=theta), det(30)],
                              pol_src({"linear_deg": 0}))
        assert det_power(res) == pytest.approx(math.cos(math.radians(theta)) ** 2, abs=1e-12)
        if theta != 90:
            assert pref.linear_angle_deg(jones_at(res)) == pytest.approx(theta, abs=1e-9)
            assert np.linalg.norm(jones_at(res)) == pytest.approx(1, abs=1e-12)
    # a polarizer's transmittance scales its pass axis
    _, res, _ = pol_run([pol_el("polarizer", 10, transmission_axis_deg=0, transmittance=0.8), det(30)],
                        pol_src({"linear_deg": 0}))
    assert det_power(res) == pytest.approx(0.8, abs=1e-12)


def test_crossed_polarizers_pass_one_over_the_extinction_ratio():
    er = 1000.0
    for second in (90, 0, 30):
        m = pref.polarizer(second, er) @ pref.polarizer(0, er)
        _, res, _ = pol_run([pol_el("polarizer", 10, name="P1", transmission_axis_deg=0, extinction_ratio=er),
                             pol_el("polarizer", 20, name="P2", transmission_axis_deg=second, extinction_ratio=er),
                             det(30)])
        assert det_power(res) == pytest.approx(pref.unpolarized_power(m), rel=1e-9)
        if second == 90:
            assert det_power(res) == pytest.approx(1 / er, rel=1e-9)
    # an ideal crossed pair passes nothing
    _, res, _ = pol_run([pol_el("polarizer", 10, name="P1", transmission_axis_deg=0),
                         pol_el("polarizer", 20, name="P2", transmission_axis_deg=90), det(30)])
    assert det_power(res) == pytest.approx(0, abs=1e-15)


def test_unpolarized_light_through_an_ideal_polarizer_passes_half():
    """A source with no polarization key in a polarized scene: two copies along its local x and y, half the power
    each; a polarizer at 30 deg passes cos^2 30 of the one and sin^2 30 of the other, and both leave along its axis."""
    _, res, _ = pol_run([pol_el("polarizer", 10, transmission_axis_deg=30), det(30)])
    assert det_power(res) == pytest.approx(0.5, abs=1e-12)
    hits = res.detector_hits["det"]
    assert sorted(hits["pol_copy"].tolist()) == [0, 1]
    c2 = math.cos(math.radians(30)) ** 2
    assert sorted(hits["power"].tolist()) == pytest.approx(sorted([c2 / 2, (1 - c2) / 2]), abs=1e-12)
    for j in hits["jones"]:
        assert pref.linear_angle_deg(j) == pytest.approx(30, abs=1e-9)


@pytest.mark.parametrize("alpha, theta", [(0, 15), (10, 30), (-20, 40), (60, -10)])
def test_half_wave_plate_turns_linear_light_by_twice_its_angle(alpha, theta):
    _, res, _ = pol_run([pol_el("waveplate", 10, retardance="half", fast_axis_deg=theta,
                                  design_wavelength_nm=CHIEF_ONLY["wavelength_nm"]), det(30)],
                          pol_src({"linear_deg": alpha}))
    assert det_power(res) == pytest.approx(1, abs=1e-12)
    assert pref.linear_angle_deg(jones_at(res)) == pytest.approx((2 * theta - alpha + 90) % 180 - 90, abs=1e-9)
    assert stokes_at(res)[3] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("fast, s3", [(45, 1.0), (-45, -1.0)])
def test_quarter_wave_plate_at_45_degrees_makes_linear_light_circular(fast, s3):
    wl = CHIEF_ONLY["wavelength_nm"]
    _, res, _ = pol_run([pol_el("waveplate", 10, retardance="quarter", fast_axis_deg=fast, design_wavelength_nm=wl),
                           det(30)], pol_src({"linear_deg": 0}))
    assert stokes_at(res) == pytest.approx([1, 0, 0, s3], abs=1e-9)  # S3 > 0: right circular
    assert det_power(res) == pytest.approx(1, abs=1e-12)
    # a circular source is what that plate makes
    _, res, _ = pol_run([det(30)], pol_src({"circular": "right" if s3 > 0 else "left"}))
    assert stokes_at(res) == pytest.approx([1, 0, 0, s3], abs=1e-12)
    # a second quarter wave makes it linear again, turned by 90 deg (retardance given in waves)
    quarter = {"retardance": 0.25, "fast_axis_deg": fast, "design_wavelength_nm": wl}
    _, res, _ = pol_run([pol_el("waveplate", 10, name="Q1", **quarter), pol_el("waveplate", 20, name="Q2", **quarter),
                         det(30)], pol_src({"linear_deg": 0}))
    assert stokes_at(res) == pytest.approx([1, -1, 0, 0], abs=1e-9)


@pytest.mark.parametrize("wl, order", [(633.0, 0), (532.0, 0), (780.0, 0), (532.0, 3), (650.0, 3)])
def test_a_waveplates_retardance_scales_with_wavelength(wl, order):
    """A half-wave plate for 633 nm at 45 deg between crossed polarizers passes sin^2(Gamma / 2), Gamma = 2 pi (order +
    1/2) 633 / lambda: all of it at its design wavelength, less elsewhere, and a multi-order plate moves faster."""
    gamma = pref.waveplate_retardance(0.5, wl, 633.0, order)
    _, res, _ = pol_run([pol_el("waveplate", 10, retardance="half", fast_axis_deg=45, design_wavelength_nm=633,
                                  order=order),
                           pol_el("polarizer", 20, transmission_axis_deg=90), det(30)],
                          pol_src({"linear_deg": 0}, wavelength_nm=wl))
    assert det_power(res) == pytest.approx(math.sin(gamma / 2) ** 2, abs=1e-12)


def test_a_bare_waveplate_is_designed_for_the_first_source():
    _, res, _ = pol_run([pol_el("waveplate", 10, retardance="half", fast_axis_deg=45),
                         pol_el("polarizer", 20, transmission_axis_deg=90), det(30)],
                        pol_src({"linear_deg": 0}, wavelength_nm=780))
    assert det_power(res) == pytest.approx(1, abs=1e-12)


def _pbs_ports():
    # PBS at 45 deg: p (the table plane, local x of a beam along +x) goes on to T, s (up) is reflected to R at -y.
    return [det(40, name="T"), det(20, -20, axis=(0, -1, 0), name="R")]


@pytest.mark.parametrize("theta", [0, 30, 60, 90])
def test_polarizing_beamsplitter_transmits_p_and_reflects_s(theta):
    c2 = math.cos(math.radians(theta)) ** 2
    _, res, _ = pol_run([pol_pbs(extinction_ratio=math.inf), *_pbs_ports()], pol_src({"linear_deg": theta}))
    assert det_power(res, "T") == pytest.approx(c2, abs=1e-12)
    assert det_power(res, "R") == pytest.approx(1 - c2, abs=1e-12)
    if 0 < theta < 90:
        assert stokes_at(res, "T") == pytest.approx([1, 1, 0, 0], abs=1e-9)
        assert stokes_at(res, "R") == pytest.approx([1, -1, 0, 0], abs=1e-9)
    # finite extinction ratios, T_p / T_s and R_s / R_p, lossless
    tp, ts, rp, rs = pref.pbs_powers(1000.0, 100.0)
    _, res, _ = pol_run([pol_pbs(extinction_ratio=1000, reflected_extinction_ratio=100), *_pbs_ports()],
                        pol_src({"linear_deg": theta}))
    assert det_power(res, "T") == pytest.approx(c2 * tp + (1 - c2) * ts, abs=1e-12)
    assert det_power(res, "R") == pytest.approx(c2 * rp + (1 - c2) * rs, abs=1e-12)


def test_half_wave_plate_at_22_5_degrees_before_a_pbs_splits_evenly():
    wl = CHIEF_ONLY["wavelength_nm"]
    hwp = pol_el("waveplate", 10, retardance="half", fast_axis_deg=22.5, design_wavelength_nm=wl)
    _, res, _ = pol_run([hwp, pol_pbs(extinction_ratio=math.inf), *_pbs_ports()], pol_src({"linear_deg": 0}))
    assert det_power(res, "T") == pytest.approx(0.5, abs=1e-12)
    assert det_power(res, "R") == pytest.approx(0.5, abs=1e-12)
    # with the default extinction ratio (T_p / T_s = 1000, R_s / R_p infinite) as the reference has it
    t, r = pref.pbs()
    j = pref.waveplate(0.5, 22.5) @ pref.linear(0)
    _, res, _ = pol_run([hwp, pol_pbs(), *_pbs_ports()], pol_src({"linear_deg": 0}))
    assert det_power(res, "T") == pytest.approx(pref.power(t @ j), abs=1e-12)
    assert det_power(res, "R") == pytest.approx(pref.power(r @ j), abs=1e-12)


def test_quarter_wave_plate_and_mirror_return_through_the_pbs_to_its_reflected_port():
    """p light passes the PBS, a quarter wave at 45 deg, a mirror square on and the plate again (a half wave): it comes
    back s and the PBS reflects it to +y, a port the forward light does not reach."""
    wl = CHIEF_ONLY["wavelength_nm"]
    elements = [pol_el("waveplate", 40, name="Q", retardance="quarter", fast_axis_deg=45, design_wavelength_nm=wl),
                {"name": "M", "type": "mirror", "position": [60, 0, 0], "axis": [-1, 0, 0], "diameter": 20},
                det(20, -20, axis=(0, -1, 0), name="R"), det(20, 20, axis=(0, 1, 0), name="back")]
    _, res, _ = pol_run([pol_pbs(extinction_ratio=math.inf), *elements], pol_src({"linear_deg": 0}))
    assert det_power(res, "back") == pytest.approx(1, abs=1e-12)
    assert det_power(res, "R") == pytest.approx(0, abs=1e-15)
    assert abs(stokes_at(res, "back")[1]) == pytest.approx(1, abs=1e-9)
    tp, ts, rp, rs = pref.pbs_powers()  # the default: T_p / T_s = 1000
    _, res, _ = pol_run([pol_pbs(), *elements], pol_src({"linear_deg": 0}))
    assert det_power(res, "back") == pytest.approx(tp * rs, abs=1e-12)


def test_a_faraday_isolator_passes_forward_and_blocks_backward_to_its_extinction():
    """Polarizer at 0, a rotator turning 45 deg, analyzer at 45 deg. Forward, linear light at 0 passes whole. Backward,
    the rotator turns the light the same way in the lab frame (not back): the analyzer's light lands on the
    polarizer's blocked axis and its leak on the pass axis, 1 / extinction ratio in all."""
    er = 1000.0
    parts = [pol_el("polarizer", 10, name="P1", transmission_axis_deg=0, extinction_ratio=er),
             pol_el("faraday_rotator", 20, name="F", rotation_deg=45),
             pol_el("polarizer", 30, name="P2", transmission_axis_deg=45, extinction_ratio=er)]
    _, res, _ = pol_run([*parts, det(50)], pol_src({"linear_deg": 0}))
    assert det_power(res) == pytest.approx(1, abs=1e-12)
    assert pref.linear_angle_deg(jones_at(res)) == pytest.approx(45, abs=1e-9)
    backward = pref.unpolarized_power(pref.polarizer(0, er) @ pref.faraday(45) @ pref.polarizer(45, er))
    assert backward == pytest.approx(1 / er, rel=1e-12)
    back_det = {"name": "det", "type": "detector", "position": [0, 0, 0], "axis": [-1, 0, 0], "diameter": 20}
    _, res, _ = pol_run([*parts, back_det], pol_src(position=[50, 0, 0], axis=[-1, 0, 0]))
    assert det_power(res) == pytest.approx(backward, rel=1e-9)
    # a double pass through the rotator alone (a mirror behind it) turns linear light by 90 deg: a polarizer at 0
    # in front of the rotator stops all of it on the way back
    mirror = {"name": "M", "type": "mirror", "position": [30, 0, 0], "axis": [-1, 0, 0], "diameter": 20}
    _, res, _ = pol_run([parts[1], mirror, pol_el("polarizer", 10, name="P", transmission_axis_deg=0),
                         {**back_det, "position": [5, 0, 0]}], pol_src({"linear_deg": 0}, position=[6, 0, 0]))
    assert det_power(res) == pytest.approx(0, abs=1e-12)


def _surface_index(scene, name):
    el = next(e for e in scene.elements if e.name == name)
    return next(i for i, s in enumerate(scene.surfaces) if s is el.surfaces[0])


def test_energy_is_conserved_through_a_waveplate_a_polarizer_and_a_pbs():
    """Elliptical light through a 0.3-wave plate, a polarizer (extinction 200) and a lossless PBS with finite
    extinction ratios: the two ports and what the polarizer absorbed add up to what was launched, and each port is
    what the Jones reference gives."""
    src = pol_src({"jones": ["0.6", "0.48+0.64j"]}, diameter=6, rays=300)
    wl = src["wavelength_nm"]
    elements = [pol_el("waveplate", 10, name="H", retardance=0.3, fast_axis_deg=10, design_wavelength_nm=wl),
                pol_el("polarizer", 15, name="P", transmission_axis_deg=50, extinction_ratio=200),
                pol_pbs(x=40, extinction_ratio=500, reflected_extinction_ratio=50),
                det(70, diameter=30, name="T"), det(40, -30, axis=(0, -1, 0), diameter=30, name="R")]
    scene, res, _ = pol_run(elements, src)
    j = pref.polarizer(50, 200) @ pref.waveplate(0.3, 10) @ pref.normalized([0.6, 0.48 + 0.64j])
    t, r = pref.pbs(500, 50)
    absorbed = res.hit_power[_surface_index(scene, "P")] - res.hit_power[_surface_index(scene, "PBS")]
    assert absorbed == pytest.approx(1 - pref.power(j), abs=1e-9)
    assert det_power(res, "T") == pytest.approx(pref.power(t @ j), abs=1e-9)
    assert det_power(res, "R") == pytest.approx(pref.power(r @ j), abs=1e-9)
    assert det_power(res, "T") + det_power(res, "R") + absorbed == pytest.approx(1, abs=1e-9)


def test_ghost_hits_carry_their_jones_vector():
    scene = scene_from_dict({"sources": [pol_src({"linear_deg": 30}, rays=20)],
                             "elements": [monitor(20), window(1.5), det(100)]})
    res = trace(scene, ghost_order=2)
    ghosts = res.ghost_hits["det"]
    assert "jones" in ghosts and len(ghosts["jones"]) == len(ghosts["power"]) > 0
    for j in ghosts["jones"]:  # square on, s and p reflect alike: the state is kept
        assert pref.linear_angle_deg(j) == pytest.approx(30, abs=1e-9)


def test_a_scene_without_polarization_traces_without_a_jones_vector():
    """No source with a `polarization` key and no polarizing element: polarization is off (contract, decision 2), the
    hits carry neither "jones" nor "pol_copy", and every ray is traced once."""
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "rays": 20}], "elements": [
        monitor(20), window(1.5, yaw=30),
        {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4},
        {"name": "BS", "type": "beamsplitter", "position": [100, 40, 0], "yaw_deg": 45, "diameter": 25.4,
         "reflectance": 0.3},
        det(100, 80, axis=(0, 1, 0)), det(60, 40, axis=(-1, 0, 0), name="R")]})
    assert not getattr(scene, "polarized", False)
    res = trace(scene, ghost_order=2)
    for hits in (*res.detector_hits.values(), *res.ghost_hits.values()):
        assert "jones" not in hits and "pol_copy" not in hits
    assert len(res.detector_hits["back"]["ray"]) == 20


def test_polarization_sources_build_as_the_contract_writes_them():
    def source_pol(p):
        return scene_from_dict({"sources": [pol_src(p)], "elements": [det(10)]})

    s = source_pol({"jones": ["1", "0+1j"]})
    assert s.polarized and s.sources[0].polarization == pytest.approx((1 / math.sqrt(2), 1j / math.sqrt(2)))
    assert source_pol({"linear_deg": 30}).sources[0].polarization == pytest.approx(tuple(pref.linear(30)))
    # right turns clockwise as seen facing the oncoming light: [1, -i] / sqrt(2) for fields as exp(i (k z - w t))
    assert source_pol({"circular": "right"}).sources[0].polarization == pytest.approx(tuple(pref.circular("right")))
    assert source_pol({"circular": "left"}).sources[0].polarization == pytest.approx(tuple(pref.circular("left")))
    off = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [det(10)]})
    assert not off.polarized and off.sources[0].polarization is None and not off.sources[0].polarization_given
    # writing `polarization: unpolarized` is a key given: it turns polarization on (two copies), state None
    given = source_pol("unpolarized")
    assert given.polarized and given.sources[0].polarization_given and given.sources[0].polarization is None
    assert s.sources[0].polarization_given
    on = scene_from_dict({"sources": [CHIEF_ONLY],
                          "elements": [pol_el("polarizer", 5, transmission_axis_deg=0), det(10)]})
    assert on.polarized and on.sources[0].polarization is None  # unpolarized, traced as two copies
    assert scene_from_dict({"sources": [CHIEF_ONLY], "elements": [pol_pbs(), det(40)]}).polarized


def test_polarization_errors_say_what_to_change():
    def refused(sources, elements, *words):
        with pytest.raises(SceneError) as e:
            scene_from_dict({"sources": sources, "elements": elements})
        assert all(w in str(e.value) for w in words), (words, str(e.value))

    for bad, words in [({"linear": 0}, ("linear_deg",)), ({"circular": "up"}, ("right", "left")),
                       ({"jones": [0, 0]}, ("jones",)), ({"jones": ["x", 1]}, ("jones",)),
                       ("polarized", ("unpolarized",))]:
        refused([pol_src(bad)], [det(10)], *words)
    for spec, words in [(pol_el("polarizer", 10), ("transmission_axis_deg",)),
                        (pol_el("polarizer", 10, transmission_axis_deg=0, extinction_ratio=0.5), ("extinction_ratio",)),
                        (pol_el("waveplate", 10, retardance="third", fast_axis_deg=0), ("'quarter'", "'half'")),
                        (pol_el("waveplate", 10, retardance="half"), ("fast_axis_deg",)),
                        (pol_el("waveplate", 10, retardance="half", fast_axis_deg=0, order=-1), ("order",)),
                        (pol_el("faraday_rotator", 10), ("rotation_deg",)),
                        (pol_pbs(reflectance=0.5), ("reflectance", "extinction_ratio")),
                        ({**pol_pbs(), "polarizing": "yes"}, ("polarizing", "true")),
                        ({"name": "B", "type": "beamsplitter", "position": [20, 0, 0], "yaw_deg": 45, "diameter": 14,
                          "reflectance": 0.5, "extinction_ratio": 100}, ("polarizing: true",))]:
        refused([CHIEF_ONLY], [spec], *words)
