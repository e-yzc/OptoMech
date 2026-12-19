"""The polarization prototype in the engine: each ray of a polarized
scene carries its field E, a complex unit vector across it; faces act on it by their s and p amplitudes, and the
power a face passes follows from it. Closed forms for one face (Fresnel s and p, Brewster's angle, the phase of total
internal reflection), two faces (the s and p shares carried between them), mirrors, the unpolarized pair, and a batch
of polarized and plain scenes against each scene traced alone.

The scenes here are made polarized by setting `Source.polarization` (a Jones vector along the source's local x and y,
None for unpolarized light) and `Source.polarization_given` on scenes built without the key, so that the examples can
be reused as they are."""

import math
from pathlib import Path

import numpy as np
import pytest

from optomech import scene_from_dict
from optomech.engine import kernels as K
from optomech.engine.trace import rays_traced, trace, trace_many
from optomech.scene import load_scene

EXAMPLES = Path(__file__).parents[2] / "examples"

CHIEF_ONLY = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
              "diameter": 0.02, "wavelength_nm": 587.6, "rays": 1}
S_POL, P_POL = (0j, 1 + 0j), (1 + 0j, 0j)  # a beam along x in the table plane meeting faces turned about z


def det(x, y=0.0, axis=(1, 0, 0), name="det", diameter=20):
    return {"name": name, "type": "detector", "position": [x, y, 0], "axis": list(axis), "diameter": diameter}


def polarized(elements, jones=None, source=None, unpolarized=False):
    """A scene with polarization on: its source of Jones vector `jones` (None: unpolarized, two copies)."""
    scene = scene_from_dict({"sources": [source or CHIEF_ONLY], "elements": elements})
    for s in scene.sources:
        s.polarization, s.polarization_given = None if unpolarized else jones, True
    return scene


def entry_face(n, theta_deg):
    """A flat face met at theta_deg in the table plane, then a hemisphere centred where the ray enters: it leaves at
    normal incidence, where s and p act alike. The plane of incidence is the table: s is up (the source's local y)."""
    t = 10.0
    a = math.radians(theta_deg)
    axis = [math.cos(a), math.sin(a), 0.0]
    return {"name": "W", "type": "lens", "position": [50 + t / 2 * axis[0], t / 2 * axis[1], 0], "axis": axis,
            "r1": math.inf, "r2": -t, "thickness": t, "diameter": 16, "material": n}


def fresnel(n1, n2, theta):
    """Textbook power reflectances (s, p) from n1 into n2 at incidence theta."""
    ci = math.cos(theta)
    ct = math.sqrt(1 - (n1 / n2 * math.sin(theta)) ** 2)
    return ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)) ** 2, ((n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)) ** 2


def stokes(j):
    """Normalised S1, S2, S3 of Jones vectors (n, 2)."""
    ex, ey = j[:, 0], j[:, 1]
    s0 = abs(ex) ** 2 + abs(ey) ** 2
    return ((abs(ex) ** 2 - abs(ey) ** 2) / s0, 2 * (ex.conj() * ey).real / s0, 2 * (ex.conj() * ey).imag / s0)


@pytest.mark.parametrize("n", [1.5, "N-BK7"])
def test_one_face_passes_the_fresnel_s_and_p_shares_and_reflects_the_rest(n):
    # At 45 deg, s light passes 1 - Rs and p light 1 - Rp; the exit at normal incidence passes 1 - R0 of either. With
    # ghosts on, the face's reflection is a child of power Rs or Rp that stays s or p.
    from optomech.parts.materials import refractive_index

    nn = float(refractive_index(n, 0.5876)) if isinstance(n, str) else n
    rs, rp = fresnel(1.0, nn, math.radians(45))
    r0 = ((nn - 1) / (nn + 1)) ** 2
    for jones, r, along in ((S_POL, rs, 1), (P_POL, rp, 0)):
        scene = polarized([entry_face(n, 45), det(60, diameter=200),
                           det(50, -60, axis=(0, -1, 0), name="back", diameter=200)], jones)
        res = trace(scene, ghost_order=1)
        hits, ghost = res.detector_hits["det"], res.ghost_hits["back"]
        assert float(hits["power"].sum()) == pytest.approx((1 - r) * (1 - r0), rel=1e-12)
        assert float(ghost["power"].sum()) == pytest.approx(r, rel=1e-12)
        assert np.array_equal(hits["pol_copy"], [0]) and np.array_equal(ghost["pol_copy"], [0])
        # still purely s (up: local y) or p (in the table: local x) at both detectors
        for j in (hits["jones"], ghost["jones"]):
            assert abs(j[0, 1 - along]) < 1e-12 and abs(j[0, along]) > 0.9


def test_the_unpolarized_pair_passes_what_the_unpolarized_engine_does_at_one_face():
    # The two copies (E along x and along y, half the power each) sum to (1 - (Rs + Rp) / 2) at the first face: today's
    # mean reflectance, to rounding. After it the copies are polarized (the engine without polarization is not).
    n, theta = 1.7, 50.0
    rs, rp = fresnel(1.0, n, math.radians(theta))
    r0 = ((n - 1) / (n + 1)) ** 2
    elements = [entry_face(n, theta), det(60, diameter=200)]
    plain = scene_from_dict({"sources": [CHIEF_ONLY], "elements": elements})
    pair = polarized(elements, unpolarized=True)
    a, b = trace(plain).detector_hits["det"], trace(pair).detector_hits["det"]
    assert float(b["power"].sum()) == pytest.approx(float(a["power"].sum()), rel=1e-14)
    assert float(b["power"].sum()) == pytest.approx((1 - (rs + rp) / 2) * (1 - r0), rel=1e-12)
    assert b["pol_copy"].tolist() == [0, 1] and b["ray"].tolist() == [0, 0]
    assert b["power"].tolist() == pytest.approx([0.5 * (1 - rp) * (1 - r0), 0.5 * (1 - rs) * (1 - r0)], rel=1e-12)
    assert "jones" not in a and "pol_copy" not in a
    assert rays_traced(pair) == 2 * rays_traced(plain)


def tilted_window(theta_deg, t=2.0, n=1.5):
    a = math.radians(theta_deg)
    return {"name": "W", "type": "lens", "position": [50, 0, 0], "axis": [math.cos(a), math.sin(a), 0.0],
            "r1": math.inf, "r2": math.inf, "thickness": t, "diameter": 50, "material": n}


def test_a_tilted_window_carries_the_s_and_p_shares_between_its_faces():
    # Elliptical light (a = |Es|^2, b = |Ep|^2) through a window at 45 deg: both faces share the plane of incidence, so
    # s and p never mix. The light passes a (1 - Rs)^2 + b (1 - Rp)^2, its first forward ghost a (1 - Rs)^2 Rs^2 +
    # b (1 - Rp)^2 Rp^2: not what the unpolarized mean gives. Traced deep, all the light leaves forward or back.
    n = 1.5
    rs, rp = fresnel(1.0, n, math.radians(45))
    jones = (0.6 + 0j, 0.8j)  # local x (p here), local y (s)
    b, a = 0.36, 0.64
    scene = polarized([tilted_window(45), det(150, diameter=400),
                       det(50, -100, axis=(0, -1, 0), name="back", diameter=400)], jones)
    res = trace(scene, ghost_order=8)
    light = float(res.detector_hits["det"]["power"].sum())
    assert light == pytest.approx(a * (1 - rs) ** 2 + b * (1 - rp) ** 2, rel=1e-12)
    fwd = res.ghost_hits["det"]
    first = float(fwd["power"][fwd["order"] == 2].sum())
    assert first == pytest.approx(a * (1 - rs) ** 2 * rs ** 2 + b * (1 - rp) ** 2 * rp ** 2, rel=1e-10)
    total = light + float(fwd["power"].sum()) + float(res.ghost_hits["back"]["power"].sum())
    assert total == pytest.approx(1.0, abs=1e-8)  # what is left inside after 8 reflections: below (Rs)^8
    # the light that passes keeps its ellipse's shape up to the amplitude ratio tp / ts per face (no phase below the
    # critical angle): S3 / sqrt(S2^2 + S3^2) is unchanged
    s1, s2, s3 = stokes(res.detector_hits["det"]["jones"])
    _, s2_0, s3_0 = stokes(np.array([jones]))
    assert float(s3[0] / math.hypot(s2[0], s3[0])) == pytest.approx(float(s3_0[0] / math.hypot(s2_0[0], s3_0[0])),
                                                                     abs=1e-12)


def tir_prism(theta_deg, n=1.5, t=10.0):
    """A ray along +x enters a hemisphere along a radius (normal incidence), meets the flat face at the sphere's centre
    (50, 0, 0) from inside at theta_deg, and after total internal reflection leaves along a radius again."""
    a = math.radians(theta_deg)
    axis = np.array([math.cos(a), math.sin(a), 0.0])
    pos = np.array([50.0, 0, 0]) - t / 2 * axis
    out = np.array([-math.cos(2 * a), -math.sin(2 * a), 0.0])
    lens = {"name": "P", "type": "lens", "position": pos.tolist(), "axis": axis.tolist(), "r1": t, "r2": math.inf,
            "thickness": t, "diameter": 19, "material": n}
    d = (np.array([50.0, 0, 0]) + 60 * out).tolist()
    return [lens, {"name": "det", "type": "detector", "position": d, "axis": out.tolist(), "diameter": 50}]


def tir_phase(theta, n):
    """The phase between s and p at total internal reflection inside index n against air (Born & Wolf 1.5.4):
    tan(delta / 2) = cos(theta) sqrt(sin^2(theta) - 1 / n^2) / sin^2(theta)."""
    s = math.sin(theta)
    return 2 * math.atan(math.cos(theta) * math.sqrt(s * s - 1 / n ** 2) / (s * s))


@pytest.mark.parametrize("theta_deg", [45.0, 50.0, 60.0, 70.0])
def test_total_internal_reflection_turns_s_against_p_by_the_closed_form_phase(theta_deg):
    # The kernel's r_s, r_p (in the basis where r_s = r_p at normal incidence, so r_p is minus Born & Wolf's): both of
    # modulus 1, and r_s / (-r_p) has the phase delta.
    n, theta = 1.5, math.radians(theta_deg)
    cosi = math.cos(theta)
    rsr, rsi, rpr, rpi = K._tir(cosi, n, n * n * (1 - cosi * cosi))
    rs, rp = complex(rsr, rsi), complex(rpr, rpi)
    assert abs(rs) == pytest.approx(1, abs=1e-15) and abs(rp) == pytest.approx(1, abs=1e-15)
    assert float(np.angle(-rs / rp)) == pytest.approx(tir_phase(theta, n), abs=1e-13)


@pytest.mark.parametrize("theta_deg", [45.0, 54.6])
def test_total_internal_reflection_makes_linear_light_elliptical(theta_deg):
    # Light at 45 deg between s and p, totally reflected once: equal shares stay equal, their phase differs by delta
    # (so S3 = +-sin(delta), S2 = +-cos(delta) whatever the sign of each basis). At 54.6 deg in n = 1.51 that is a
    # Fresnel rhomb's 45 deg.
    n = 1.51
    scene = polarized(tir_prism(theta_deg, n), (1 / math.sqrt(2) + 0j, 1 / math.sqrt(2) + 0j))
    res = trace(scene)
    assert res.total_internal_reflections == 1
    h = res.detector_hits["det"]
    r0 = ((n - 1) / (n + 1)) ** 2
    assert float(h["power"].sum()) == pytest.approx((1 - r0) ** 2, rel=1e-12)  # TIR loses nothing
    s1, s2, s3 = stokes(h["jones"])
    delta = tir_phase(math.radians(theta_deg), n)
    assert abs(float(s1[0])) < 1e-12
    assert abs(float(s3[0])) == pytest.approx(math.sin(delta), abs=1e-12)
    assert abs(float(s2[0])) == pytest.approx(abs(math.cos(delta)), abs=1e-12)


def test_two_mirrors_keep_linear_light_linear():
    # A fold in the table, then a periscope mirror up: ideal mirrors (r_s = r_p = -1) keep any linear light linear,
    # and keep its power. The detector sees it along a turned axis, at the angle the geometry turns it to.
    jones = (math.cos(0.5) + 0j, math.sin(0.5) + 0j)
    up = 1 / math.sqrt(2)
    scene = polarized([
        {"name": "M1", "type": "mirror", "position": [50, 0, 0], "axis": [-1, 1, 0], "diameter": 25.4},
        {"name": "M2", "type": "mirror", "position": [50, 50, 0], "axis": [0, -up, up], "diameter": 25.4},
        {"name": "det", "type": "detector", "position": [50, 50, 60], "axis": [0, 0, 1], "diameter": 20},
    ], jones)
    h = trace(scene).detector_hits["det"]
    assert float(h["power"].sum()) == pytest.approx(1.0, abs=1e-12)
    s1, s2, s3 = stokes(h["jones"])
    assert abs(float(s3[0])) < 1e-12
    assert math.hypot(float(s1[0]), float(s2[0])) == pytest.approx(1.0, abs=1e-12)
    # each mirror gives the field -1 at normal incidence: two of them give it back
    back = polarized([
        {"name": "M1", "type": "mirror", "position": [50, 0, 0], "axis": [-1, 0, 0], "diameter": 25.4},
        {"name": "det", "type": "monitor", "position": [25, 0, 0], "axis": [-1, 0, 0], "diameter": 20},
    ], (1 + 0j, 0j))
    hb = trace(back).detector_hits["det"]
    # the monitor sees the light twice: going out (E along its local -x, as its axis is -x) and coming back
    assert hb["jones"][0] == pytest.approx([-1, 0], abs=1e-12)
    assert hb["jones"][1] == pytest.approx([1, 0], abs=1e-12)


def test_a_plain_splitter_reflects_with_i_and_passes_with_one():
    scene = polarized([
        {"name": "BS", "type": "beamsplitter", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4,
         "reflectance": 0.3},
        det(200, name="T"), det(100, 100, axis=(0, 1, 0), name="R")], (0j, 1 + 0j))
    res = trace(scene)
    t, r = res.detector_hits["T"], res.detector_hits["R"]
    assert float(t["power"].sum()) == pytest.approx(0.7) and float(r["power"].sum()) == pytest.approx(0.3)
    assert t["jones"][0] == pytest.approx([0, 1], abs=1e-12)
    assert r["jones"][0] == pytest.approx([0, 1j], abs=1e-12)  # s light (up), times i


def _all_equal(a, b):
    for f in ("surface_hits", "surface_clipped", "surface_stopped", "hit_power", "clipped_power", "escaped",
              "total_internal_reflections", "stopped_at_bounce_limit"):
        assert getattr(a, f) == getattr(b, f), f
    for f in ("seg_ray", "seg_surface", "seg_start", "seg_end"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    for which in ("detector_hits", "ghost_hits"):
        ha, hb = getattr(a, which), getattr(b, which)
        assert set(ha) == set(hb), which
        for name in ha:
            assert set(ha[name]) == set(hb[name]), (which, name)
            for key, v in ha[name].items():
                assert np.array_equal(v, hb[name][key], equal_nan=v.dtype.kind in "fc"), (which, name, key)


def _polarized_examples():
    """Examples with refracting faces, ghosts, mirrors, splits, an ideal lens and phase surfaces, made polarized:
    the light unpolarized (two copies), or linear at 30 deg."""
    for name, rays in (("beam_expander", 300), ("michelson", None), ("spectrometer", None), ("slm_steering", None),
                       ("fiber_confocal", None)):
        for jones in (None, (math.cos(0.5) + 0j, math.sin(0.5) + 0j)):
            scene = load_scene(EXAMPLES / f"{name}.yaml")
            if rays:
                for s in scene.sources:
                    s.rays = rays
            for s in scene.sources:
                s.polarization, s.polarization_given = jones, True
            yield scene


def test_a_batch_with_polarized_and_plain_scenes_traces_each_as_alone():
    # In a batch where one scene is polarized, every ray carries a field; the plain scene's rays carry none and are
    # traced exactly as without, and its hits get no field keys.
    plain = load_scene(EXAMPLES / "beam_expander.yaml")
    pol = next(_polarized_examples())
    fiber = load_scene(EXAMPLES / "fiber_confocal.yaml")
    alone = [trace(sc, ghost_order=1) for sc in (plain, pol, fiber)]
    for got, ref in zip(trace_many([plain, pol, fiber], ghost_order=1), alone):
        _all_equal(got, ref)
    assert alone[1].detector_hits and all("jones" in h and "pol_copy" in h for h in alone[1].detector_hits.values())
    assert all("jones" not in h for g in (0, 2) for h in alone[g].detector_hits.values())


def test_the_field_stays_a_unit_vector_across_its_ray():
    # Elliptical light through a tilted window, traced deep: every face and ghost on its way rescales E by nothing
    # more than a positive real factor, never past unit length.
    scene = polarized([tilted_window(45), det(150, diameter=400),
                       det(50, -100, axis=(0, -1, 0), name="back", diameter=400)], (0.6 + 0j, 0.8j))
    res = trace(scene, ghost_order=2)
    assert res.ghost_hits  # the ghosts are judged too
    for hits in (*res.detector_hits.values(), *res.ghost_hits.values()):
        j = hits["jones"]
        assert np.all(np.linalg.norm(j, axis=1) <= 1 + 1e-12)
    # at a detector square to the beam the field lies in its plane: unit length there
    h = trace(polarized([det(100)], (0.6 + 0j, 0.8j), source={**CHIEF_ONLY, "rays": 20})).detector_hits["det"]
    assert np.allclose(np.linalg.norm(h["jones"], axis=1), 1, atol=1e-15)
    assert np.allclose(h["jones"], [0.6, 0.8j], atol=1e-15)


# ---------------------------------------------------------------- polarization elements (phase 2)


def element(kind, x, **params):
    return {"name": kind[0].upper() + str(int(x)), "type": kind, "position": [x, 0, 0], "axis": [1, 0, 0],
            "diameter": 25, **params}


def monitor_at(x, name="mon"):
    return {"name": name, "type": "monitor", "position": [x, 0, 0], "axis": [1, 0, 0], "diameter": 20}


def test_a_faraday_rotator_turns_from_local_x_toward_local_y_and_adds_on_the_way_back():
    # SCENE.md: rotation_deg turns E from the element's local x toward its local y for light along its axis, and by
    # the same turn in the lab for light going back. One pass at 30 deg: x light leaves at 30 deg. Back from a mirror
    # (-1 at normal incidence) it has been turned twice the same way: -(cos 60, sin 60) in a frame along +x. A
    # reciprocal element (a waveplate) would undo its turn instead.
    res = trace(polarized([element("faraday_rotator", 50, rotation_deg=30), det(100)], (1 + 0j, 0j)))
    assert res.detector_hits["det"]["jones"][0] == pytest.approx([math.cos(math.pi / 6), math.sin(math.pi / 6)],
                                                                 abs=1e-12)
    back = trace(polarized([monitor_at(25), element("faraday_rotator", 50, rotation_deg=30),
                            {"name": "M", "type": "mirror", "position": [100, 0, 0], "axis": [-1, 0, 0],
                             "diameter": 25.4}], (1 + 0j, 0j))).detector_hits["mon"]
    out, ret = back["jones"]
    assert out == pytest.approx([1, 0], abs=1e-12)
    # the monitor's frame along +x, met from behind on the way back: its local x is the same lab direction
    assert ret == pytest.approx([-math.cos(math.pi / 3), -math.sin(math.pi / 3)], abs=1e-12)


def test_a_rotator_flipped_turns_the_other_way():
    # The turn is fixed by the element's axis (its magnetic field): turned to -x, the same rotation_deg turns light
    # travelling along +x the other way in the lab.
    flipped = {**element("faraday_rotator", 50, rotation_deg=30), "axis": [-1, 0, 0]}
    h = trace(polarized([flipped, det(100)], (1 + 0j, 0j))).detector_hits["det"]
    # The lab turn is +30 deg about the element's axis (-x) whichever way the light goes: -30 deg about +x, as the
    # detector (axis +x, local x = +y, local y = +z) sees it.
    assert h["jones"][0] == pytest.approx([math.cos(math.pi / 6), -math.sin(math.pi / 6)], abs=1e-12)


def test_a_polarizer_leaks_its_crossed_light_and_keeps_its_axis():
    # Light at 60 deg to an axis at 0 with extinction 100 and Tmax 0.9: it passes 0.9 (cos^2 60 + sin^2 60 / 100),
    # polarized at atan(tan 60 / 10) from the axis.
    res = trace(polarized([element("polarizer", 50, transmission_axis_deg=0, extinction_ratio=100,
                                   transmittance=0.9), det(100)], (0.5 + 0j, math.sqrt(3) / 2 + 0j)))
    h = res.detector_hits["det"]
    assert float(h["power"][0]) == pytest.approx(0.9 * (0.25 + 0.75 / 100), rel=1e-12)
    j = h["jones"][0]
    assert math.degrees(math.atan2(j[1].real, j[0].real)) == pytest.approx(
        math.degrees(math.atan(math.sqrt(3) / 10)), abs=1e-10)
    assert abs(j) == pytest.approx([abs(j[0]), abs(j[1])]) and np.linalg.norm(j) == pytest.approx(1, abs=1e-12)


def test_a_waveplates_slow_axis_lags_by_its_retardance():
    # A plate of 0.3 waves (zero order) at fast axis 0: light at 45 deg leaves with Ey / Ex = exp(i 2 pi 0.3), the slow
    # axis (local y) delayed: phase exp(+i k L) (ruling 3). Power unchanged.
    res = trace(polarized([element("waveplate", 50, retardance=0.3, fast_axis_deg=0, design_wavelength_nm=587.6),
                           det(100)], (1 / math.sqrt(2) + 0j, 1 / math.sqrt(2) + 0j)))
    j = res.detector_hits["det"]["jones"][0]
    assert complex(j[1] / j[0]) == pytest.approx(complex(np.exp(2j * math.pi * 0.3)), abs=1e-12)
    assert float(res.detector_hits["det"]["power"][0]) == pytest.approx(1.0, abs=1e-15)


def test_a_pbs_makes_no_reflected_child_where_it_reflects_nothing():
    # An ideal cube (both extinctions infinite) met by p light (in the table plane: local x): all of it passes, its
    # reflected share is 0 and no child ray is made (as for a plain split of no reflectance). Half a min_child_power
    # of 0.3 drops the reflected s share of light at 30 deg (sin^2 30 = 0.25) and keeps it at 40 deg (0.41).
    cube = {"name": "PBS", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 45, "cube_side": 10,
            "diameter": 14, "polarizing": True, "extinction_ratio": ".inf", "reflected_extinction_ratio": ".inf"}
    ports = [cube, det(100, name="T"), det(50, -50, axis=(0, -1, 0), name="R")]
    res = trace(polarized(ports, (1 + 0j, 0j)))
    assert float(res.detector_hits["T"]["power"].sum()) == pytest.approx(1.0, abs=1e-15)
    assert "R" not in res.detector_hits
    for deg, kept in ((30, False), (40, True)):
        a = math.radians(deg)
        res = trace(polarized(ports, (math.cos(a) + 0j, math.sin(a) + 0j)), min_child_power=0.3)
        assert ("R" in res.detector_hits) is kept
        if kept:
            r = res.detector_hits["R"]
            assert float(r["power"].sum()) == pytest.approx(math.sin(a) ** 2, abs=1e-12)
            assert r["jones"][0] == pytest.approx([0, 1j], abs=1e-12)  # s (up), times i (ruling 3); unit: power is apart
