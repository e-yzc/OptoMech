"""Polarization in plain NumPy, independent of the engine: the reference the engine's polarization is held to.

Conventions (those of `optomech/wave`):

- A wave goes as exp(i (k z - w t)): the field's phase grows along the ray (`wave.py` sums exp(+i k opl)).
- A Jones vector [Ex, Ey] is the field along a beam's local x and y, x cross y along the direction of travel
  (`scene.frame_from_axis`: x in the table plane, y up). Angles go from x toward y.
- Right circular light turns clockwise as seen facing the oncoming light: [1, -i] / sqrt(2) in this convention.
  Its Stokes S3 is +1 (S3 = 2 Im(Ex conj(Ey))).
- Fresnel amplitudes in the convention where r_p = r_s at normal incidence (so an ideal metal mirror has
  r_s = r_p = -1, as `wave._reflection_phase` gives today): the p unit vectors before and after a reflection are
  taken so that both reduce to the same transverse vector as the angle goes to zero.
  r_s = (n1 ci - n2 ct) / (n1 ci + n2 ct), r_p = (n1 ct - n2 ci) / (n1 ct + n2 ci),
  t_s = 2 n1 ci / (n1 ci + n2 ct), t_p = 2 n1 ci / (n2 ci + n1 ct).
  Past the critical angle ct = +i sqrt(n1^2 sin^2 / n2^2 - 1), the root whose field decays in the second medium.
- Powers: R = |r|^2, T = |t|^2 (n2 Re ct) / (n1 ci).

The engine's own tests (`tests/physics/polarization/test_polarization_closed_form.py`) import this module; the `test_` functions below check the reference
itself against textbook values and run with `pytest tests/helpers/polar_reference.py` (and, imported, in test_polarization_closed_form).
"""

from __future__ import annotations

import cmath
import math

import numpy as np
import pytest

Jones = np.ndarray  # shape (2,), complex
Matrix = np.ndarray  # shape (2, 2), complex


# ---------------------------------------------------------------- Fresnel


def cos_transmitted(n1: float, n2: float, theta: float) -> complex:
    """cos of the refraction angle; imaginary (+i, decaying) past the critical angle."""
    s2 = (n1 / n2 * math.sin(theta)) ** 2
    return complex(math.sqrt(1 - s2)) if s2 <= 1 else 1j * math.sqrt(s2 - 1)


def fresnel(n1: float, n2: float, theta: float) -> tuple[complex, complex, complex, complex]:
    """Amplitude coefficients (r_s, r_p, t_s, t_p) from index n1 into n2 at incidence theta (radians)."""
    ci, ct = math.cos(theta), cos_transmitted(n1, n2, theta)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    ts = 2 * n1 * ci / (n1 * ci + n2 * ct)
    tp = 2 * n1 * ci / (n2 * ci + n1 * ct)
    return complex(rs), complex(rp), complex(ts), complex(tp)


def fresnel_powers(n1: float, n2: float, theta: float) -> tuple[float, float, float, float]:
    """Power coefficients (R_s, R_p, T_s, T_p) from n1 into n2 at incidence theta."""
    rs, rp, ts, tp = fresnel(n1, n2, theta)
    factor = n2 * cos_transmitted(n1, n2, theta).real / (n1 * math.cos(theta))
    return abs(rs) ** 2, abs(rp) ** 2, factor * abs(ts) ** 2, factor * abs(tp) ** 2


def brewster(n1: float, n2: float) -> float:
    """Brewster's angle (radians) from n1 into n2: tan = n2 / n1."""
    return math.atan2(n2, n1)


def tir_retardance(n_rel: float, theta: float) -> float:
    """Phase of p against s (radians) on one total internal reflection, n_rel = n2 / n1 < sin(theta) (Born & Wolf
    1.5 (60)): tan(delta / 2) = cos(theta) sqrt(sin^2 theta - n_rel^2) / sin^2 theta."""
    s = math.sin(theta)
    return 2 * math.atan(math.cos(theta) * math.sqrt(s * s - n_rel * n_rel) / (s * s))


def retardance(rs: complex, rp: complex) -> float:
    """arg(r_p / r_s) in (-pi, pi]."""
    return cmath.phase(rp / rs)


# ---------------------------------------------------------------- Jones vectors and matrices


def linear(deg: float) -> Jones:
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a)], dtype=complex)


def circular(hand: str) -> Jones:
    """'right' turns clockwise as seen facing the oncoming light: [1, -i] / sqrt(2) for exp(i (k z - w t))."""
    return np.array([1, -1j if hand == "right" else 1j], dtype=complex) / math.sqrt(2)


def normalized(j) -> Jones:
    j = np.asarray(j, dtype=complex)
    return j / np.linalg.norm(j)


def rotation(deg: float) -> Matrix:
    """Turns a vector by deg from x toward y."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]], dtype=complex)


def in_frame(j: Jones, deg: float) -> Jones:
    """The components of j in a frame whose x axis is turned by deg from this one's (toward y)."""
    return rotation(-deg) @ np.asarray(j, dtype=complex)


def to_frame(e_world, x_axis, y_axis) -> Jones:
    """A world field vector's components along a frame's x and y axes (world vectors)."""
    e = np.asarray(e_world, dtype=complex)
    return np.array([np.dot(np.asarray(x_axis, float), e), np.dot(np.asarray(y_axis, float), e)])


def _about(deg: float, diagonal) -> Matrix:
    r = rotation(deg)
    return r @ np.diag(np.asarray(diagonal, dtype=complex)) @ r.T


def polarizer(axis_deg: float, extinction_ratio: float = math.inf, transmittance: float = 1.0) -> Matrix:
    """Passes `transmittance` of the power along its axis and transmittance / extinction_ratio across it."""
    return _about(axis_deg, [math.sqrt(transmittance), math.sqrt(transmittance / extinction_ratio)])


def waveplate_retardance(waves: float, wavelength_nm: float | None = None, design_nm: float | None = None,
                         order: int = 0) -> float:
    """Gamma = 2 pi (order + waves) design / lambda (the contract: dispersion of the birefringence ignored)."""
    scale = 1.0 if wavelength_nm is None or design_nm is None else design_nm / wavelength_nm
    return 2 * math.pi * (order + waves) * scale


def waveplate(waves: float, fast_axis_deg: float, wavelength_nm: float | None = None, design_nm: float | None = None,
              order: int = 0) -> Matrix:
    """Delays the field along the slow axis (fast + 90 deg) by Gamma against the fast axis: exp(+i Gamma) there."""
    gamma = waveplate_retardance(waves, wavelength_nm, design_nm, order)
    return _about(fast_axis_deg, [1, cmath.exp(1j * gamma)])


def faraday(rotation_deg: float) -> Matrix:
    """A Faraday rotator in its own (forward) frame. Non-reciprocal: light along -axis, written in the same frame,
    is turned the same way, so this one matrix serves both directions (a double pass turns 2 x rotation)."""
    return rotation(rotation_deg)


def optical_rotator(rotation_deg: float, forward: bool = True) -> Matrix:
    """A reciprocal rotator (optical activity), for contrast: turned back on the way back, in the forward frame."""
    return rotation(rotation_deg if forward else -rotation_deg)


def pbs_powers(extinction_ratio: float = 1000.0, reflected_extinction_ratio: float = math.inf):
    """(T_p, T_s, R_p, R_s) of a lossless polarizing splitter with T_p / T_s and R_s / R_p as given."""
    et, er = extinction_ratio, reflected_extinction_ratio
    tp = 1.0 if math.isinf(er) else (er - 1) / (er - 1 / et)
    rp = 1 - tp
    ts = tp / et
    return tp, ts, rp, 1 - ts


def pbs(extinction_ratio: float = 1000.0, reflected_extinction_ratio: float = math.inf) -> tuple[Matrix, Matrix]:
    """(transmitted, reflected) Jones matrices on [E_p, E_s]; amplitudes only (no phase is fixed for them)."""
    tp, ts, rp, rs = pbs_powers(extinction_ratio, reflected_extinction_ratio)
    return np.diag([math.sqrt(tp), math.sqrt(ts)]).astype(complex), np.diag([math.sqrt(rp), math.sqrt(rs)]).astype(complex)


def power(j: Jones) -> float:
    return float(np.vdot(j, j).real)


def unpolarized_power(m: Matrix) -> float:
    """What a system of Jones matrix m passes of unpolarized light of power 1: two incoherent halves along any two
    orthogonal directions (the contract's two copies)."""
    return 0.5 * (power(m @ linear(0)) + power(m @ linear(90)))


def stokes(j: Jones, normalize: bool = True) -> np.ndarray:
    """[S0, S1, S2, S3]; S1 > 0 along x, S2 > 0 along +45 deg, S3 > 0 right circular."""
    ex, ey = complex(j[0]), complex(j[1])
    s = np.array([abs(ex) ** 2 + abs(ey) ** 2, abs(ex) ** 2 - abs(ey) ** 2, 2 * (ex * ey.conjugate()).real,
                  2 * (ex * ey.conjugate()).imag])
    return s / s[0] if normalize else s


def linear_angle_deg(j: Jones) -> float:
    """Angle of the major axis of the ellipse, in (-90, 90]."""
    s = stokes(j)
    return math.degrees(0.5 * math.atan2(s[2], s[1]))


# ---------------------------------------------------------------- field vectors in the world


def frame(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A beam's (x, y, z) world axes for direction `axis`, as `scene.frame_from_axis`: x in the table plane, y up."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.array([1.0, 0, 0]) if abs(z[2]) > 1 - 1e-12 else np.cross([0.0, 0, 1], z)
    x = x / np.linalg.norm(x)
    return x, np.cross(z, x), z


def field(j: Jones, axis) -> np.ndarray:
    """The world field vector of Jones vector j on a beam travelling along `axis`."""
    x, y, _ = frame(axis)
    return complex(j[0]) * x + complex(j[1]) * y


def jones_of(e_world, axis) -> Jones:
    """A world field vector's Jones vector in the frame of a beam (or detector) along `axis`."""
    x, y, _ = frame(axis)
    return to_frame(e_world, x, y)


def _s_vector(k: np.ndarray, normal: np.ndarray) -> np.ndarray:
    s = np.cross(k, normal)
    if np.linalg.norm(s) < 1e-12:  # normal incidence: any transverse direction is s
        s = np.cross(k, [0.0, 0, 1]) if abs(k[2]) < 0.9 else np.cross(k, [1.0, 0, 0])
    return s / np.linalg.norm(s)


def reflect_field(e, k, normal, rs: complex, rp: complex) -> tuple[np.ndarray, np.ndarray]:
    """(field, direction) after a reflection with amplitudes r_s, r_p (this module's convention: p before is k x s,
    p after is s x k', so that both are one vector at normal incidence)."""
    k = np.asarray(k, float) / np.linalg.norm(k)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    s = _s_vector(k, n)
    k2 = k - 2 * np.dot(k, n) * n
    e = np.asarray(e, dtype=complex)
    return rs * np.dot(s, e) * s + rp * np.dot(np.cross(k, s), e) * np.cross(s, k2), k2


def refract_field(e, k, normal, n1: float, n2: float) -> tuple[np.ndarray, np.ndarray]:
    """(field, direction) after refraction from n1 into n2 by the Fresnel t_s, t_p (p before k x s, after k' x s)."""
    k = np.asarray(k, float) / np.linalg.norm(k)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    if np.dot(k, n) < 0:
        n = -n
    ci = float(np.dot(k, n))
    _, _, ts, tp = fresnel(n1, n2, math.acos(min(ci, 1.0)))
    eta = n1 / n2
    ct = cos_transmitted(n1, n2, math.acos(min(ci, 1.0))).real
    k2 = eta * k + (ct - eta * ci) * n
    s = _s_vector(k, n)
    e = np.asarray(e, dtype=complex)
    return ts * np.dot(s, e) * s + tp * np.dot(np.cross(k, s), e) * np.cross(k2, s), k2


# ---------------------------------------------------------------- the reference against textbook values


def test_reference_world_fields_reflect_and_refract_as_the_textbook():
    rng = np.random.default_rng(1)
    for _ in range(10):
        k = rng.normal(size=3)
        k /= np.linalg.norm(k)
        e = np.cross(k, rng.normal(size=3)) + 1j * np.cross(k, rng.normal(size=3))
        # an ideal metal (r_s = r_p = -1) keeps the field's normal part and flips its tangential part
        n = np.array([0.3, -0.2, 0.9])
        n /= np.linalg.norm(n)
        out, k2 = reflect_field(e, k, n, -1, -1)
        assert out == pytest.approx(-(e - 2 * np.dot(e, n) * n), abs=1e-14)
        assert np.dot(out, k2) == pytest.approx(0, abs=1e-14)
    # normal incidence on glass: every component times r = (1 - n) / (1 + n), and t = 2 / (1 + n)
    e = np.array([0, 0.6, 0.8j])
    rs, rp, _, _ = fresnel(1.0, 1.5, 0.0)
    assert reflect_field(e, [1, 0, 0], [-1, 0, 0], rs, rp)[0] == pytest.approx(-0.2 * e, abs=1e-15)
    assert refract_field(e, [1, 0, 0], [1, 0, 0], 1.0, 1.5)[0] == pytest.approx(0.8 * e, abs=1e-15)
    # refraction keeps the field transverse and bends the ray by Snell's law
    out, k2 = refract_field(field(linear(30), [1, 0, 0]), [1, 0, 0], [math.cos(0.5), math.sin(0.5), 0], 1.0, 1.5)
    assert np.dot(out, k2) == pytest.approx(0, abs=1e-15)
    assert math.sin(math.acos(np.dot(k2, [math.cos(0.5), math.sin(0.5), 0]))) == pytest.approx(math.sin(0.5) / 1.5)
    # the frame of a beam along +x: x is world +y, y is up
    assert field(linear(0), [1, 0, 0]) == pytest.approx([0, 1, 0]) and jones_of([0, 0, 1], [1, 0, 0]) == pytest.approx(
        [0, 1])



@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0), (1.0, 2.4), (1.33, 1.78)])
def test_reference_normal_incidence_reflects_the_index_contrast(n1, n2):
    rs, rp, ts, tp = fresnel(n1, n2, 0.0)
    assert abs(rs) ** 2 == pytest.approx(((n1 - n2) / (n1 + n2)) ** 2, rel=1e-14)
    assert rp == pytest.approx(rs, abs=1e-15) and tp == pytest.approx(ts, abs=1e-15)


@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0), (1.0, 2.4)])
def test_reference_brewster_angle_reflects_no_p(n1, n2):
    tb = brewster(n1, n2)
    assert math.tan(tb) == pytest.approx(n2 / n1, rel=1e-14)
    rs, rp, _, _ = fresnel(n1, n2, tb)
    assert abs(rp) == pytest.approx(0, abs=1e-15)
    # with p not reflected, the reflected and refracted rays are at right angles
    tt = math.asin(n1 / n2 * math.sin(tb))
    assert tb + tt == pytest.approx(math.pi / 2, abs=1e-14)
    assert abs(rs) ** 2 == pytest.approx(math.cos(2 * tb) ** 2, rel=1e-12)  # R_s = sin^2(i - t), i + t = 90 deg


def test_reference_matches_the_textbook_angle_forms():
    # r_s = -sin(i - t) / sin(i + t), r_p = -tan(i - t) / tan(i + t) (r_p = r_s at normal incidence)
    n1, n2 = 1.0, 1.5
    for deg in (10, 30, 45, 70, 85):
        ti = math.radians(deg)
        tt = math.asin(n1 / n2 * math.sin(ti))
        rs, rp, ts, tp = fresnel(n1, n2, ti)
        assert rs.real == pytest.approx(-math.sin(ti - tt) / math.sin(ti + tt), abs=1e-14)
        assert rp.real == pytest.approx(-math.tan(ti - tt) / math.tan(ti + tt), abs=1e-14)
        assert ts.real == pytest.approx(2 * math.sin(tt) * math.cos(ti) / math.sin(ti + tt), abs=1e-14)
        assert tp.real == pytest.approx(2 * math.sin(tt) * math.cos(ti) / (math.sin(ti + tt) * math.cos(ti - tt)),
                                        abs=1e-14)


@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0), (1.0, 2.4), (1.7, 1.33)])
def test_reference_reflected_and_transmitted_power_add_to_one(n1, n2):
    crit = math.asin(n2 / n1) if n1 > n2 else math.pi / 2
    for f in (0.0, 0.2, 0.5, 0.8, 0.99):
        Rs, Rp, Ts, Tp = fresnel_powers(n1, n2, crit * f)
        assert Rs + Ts == pytest.approx(1, abs=1e-14) and Rp + Tp == pytest.approx(1, abs=1e-14)


def test_reference_total_internal_reflection_reflects_everything_with_the_textbook_phase():
    n1, n2 = 1.5, 1.0
    crit = math.asin(n2 / n1)
    for deg in (45, 50, 60, 75, 89):
        theta = math.radians(deg)
        assert theta > crit
        rs, rp, _, _ = fresnel(n1, n2, theta)
        Rs, Rp, Ts, Tp = fresnel_powers(n1, n2, theta)
        assert abs(rs) == pytest.approx(1, abs=1e-14) and abs(rp) == pytest.approx(1, abs=1e-14)
        assert Ts == 0 and Tp == 0
        # In this convention r_p = -r_s at grazing incidence, so p against s is pi less the textbook delta.
        got = math.pi - retardance(rs, rp) if retardance(rs, rp) > 0 else -math.pi - retardance(rs, rp)
        assert abs(got) == pytest.approx(tir_retardance(n2 / n1, theta), abs=1e-13)
    # the phase of s alone: -2 atan(sqrt(sin^2 - n^2) / cos)
    theta = math.radians(60)
    rs = fresnel(n1, n2, theta)[0]
    want = -2 * math.atan(math.sqrt(math.sin(theta) ** 2 - (n2 / n1) ** 2) / math.cos(theta))
    assert cmath.phase(rs) == pytest.approx(want, abs=1e-14)


def test_reference_fresnel_rhomb_makes_a_quarter_wave():
    # Fresnel's rhomb: two reflections at 54.6 deg inside glass of n = 1.51 (N-BK7-ish) retard p by 90 deg.
    n, theta = 1.51, math.radians(54.6)
    delta = tir_retardance(1 / n, theta)
    assert 2 * delta == pytest.approx(math.pi / 2, abs=2e-3)
    rs, rp, _, _ = fresnel(n, 1.0, theta)
    two = np.diag([rp * rp, rs * rs])  # on [E_p, E_s]
    out = two @ linear(45)
    assert abs(stokes(out)[3]) == pytest.approx(abs(math.sin(2 * delta)), abs=1e-12)
    assert abs(stokes(out)[3]) > 0.99999


def test_reference_polarizers():
    # Malus's law, the extinction ratio, and unpolarized light: half
    for theta in (0, 20, 45, 70, 90):
        assert power(polarizer(theta) @ linear(0)) == pytest.approx(math.cos(math.radians(theta)) ** 2, abs=1e-15)
    er = 1000.0
    assert unpolarized_power(polarizer(90, er) @ polarizer(0, er)) == pytest.approx(1 / er, rel=1e-12)
    assert unpolarized_power(polarizer(30)) == pytest.approx(0.5, abs=1e-15)
    assert power(polarizer(0, er) @ linear(90)) == pytest.approx(1 / er, rel=1e-12)
    assert power(polarizer(0, transmittance=0.8) @ linear(0)) == pytest.approx(0.8, abs=1e-15)
    assert linear_angle_deg(polarizer(30) @ linear(0)) == pytest.approx(30, abs=1e-12)


def test_reference_waveplates():
    # a half-wave plate turns linear light at alpha to 2 theta - alpha
    for alpha, theta in ((0, 15), (10, 30), (-20, 40), (60, -10)):
        out = waveplate(0.5, theta) @ linear(alpha)
        want = (2 * theta - alpha + 90) % 180 - 90
        assert linear_angle_deg(out) == pytest.approx(want, abs=1e-12)
        assert stokes(out)[3] == pytest.approx(0, abs=1e-14)
    # a quarter wave at +45 makes x light right circular, at -45 left
    assert stokes(waveplate(0.25, 45) @ linear(0)) == pytest.approx([1, 0, 0, 1], abs=1e-15)
    assert stokes(waveplate(0.25, -45) @ linear(0)) == pytest.approx([1, 0, 0, -1], abs=1e-15)
    assert stokes(circular("right")) == pytest.approx([1, 0, 0, 1], abs=1e-15)
    # twice through a quarter wave is a half wave
    q = waveplate(0.25, 45)
    assert stokes(q @ q @ linear(0)) == pytest.approx([1, -1, 0, 0], abs=1e-15)
    # retardance against wavelength: zero order and multi order scale with design / lambda
    assert waveplate_retardance(0.5, 633, 633) == pytest.approx(math.pi)
    assert waveplate_retardance(0.5, 532, 633) == pytest.approx(math.pi * 633 / 532)
    assert waveplate_retardance(0.25, 532, 633, order=3) == pytest.approx(2 * math.pi * 3.25 * 633 / 532)
    # between crossed polarizers a plate at 45 passes sin^2(Gamma / 2)
    for wl, order in ((633, 0), (532, 0), (780, 0), (532, 3), (650, 3)):
        g = waveplate_retardance(0.5, wl, 633, order)
        m = polarizer(90) @ waveplate(0.5, 45, wl, 633, order)
        assert power(m @ linear(0)) == pytest.approx(math.sin(g / 2) ** 2, abs=1e-15)


def test_reference_polarizing_beamsplitter():
    for et, er in ((1000.0, math.inf), (1000.0, 100.0), (500.0, 50.0)):
        tp, ts, rp, rs = pbs_powers(et, er)
        assert tp + rp == pytest.approx(1, abs=1e-15) and ts + rs == pytest.approx(1, abs=1e-15)
        assert tp / ts == pytest.approx(et, rel=1e-12)
        assert (rs / rp if rp else math.inf) == pytest.approx(er, rel=1e-12)
    t, r = pbs(math.inf)
    j = waveplate(0.5, 22.5) @ linear(0)  # a half wave at 22.5 deg: linear at 45, split evenly
    assert power(t @ j) == pytest.approx(0.5, abs=1e-15) and power(r @ j) == pytest.approx(0.5, abs=1e-15)
    # a quarter wave at 45, a mirror and the way back: a half wave, p comes back s
    q = waveplate(0.25, 45)
    back = q @ q @ linear(0)
    assert power(r @ back) == pytest.approx(1, abs=1e-15) and power(t @ back) == pytest.approx(0, abs=1e-15)


def test_reference_faraday_isolator():
    er = 1000.0
    p1, f, p2 = polarizer(0, er), faraday(45), polarizer(45, er)
    assert power(p2 @ f @ p1 @ linear(0)) == pytest.approx(1, abs=1e-12)
    backward = unpolarized_power(p1 @ f @ p2)  # same lab-frame turn on the way back
    # half the light is along the analyzer and turned onto the polarizer's blocked axis, half is the analyzer's leak
    # turned onto its pass axis: 1 / er either way
    assert backward == pytest.approx(1 / er, rel=1e-12)
    # a reciprocal rotator undoes itself and isolates nothing
    assert unpolarized_power(p1 @ optical_rotator(45, forward=False) @ p2) > 0.49
    # a double pass through the rotator alone turns 90 deg
    assert linear_angle_deg(f @ f @ linear(0)) == pytest.approx(90, abs=1e-12)


def test_reference_frames_and_stokes():
    j = linear(30)
    assert in_frame(j, 30) == pytest.approx(linear(0), abs=1e-15)
    assert to_frame([0, math.cos(0.3), math.sin(0.3)], [0, 1, 0], [0, 0, 1]) == pytest.approx(
        [math.cos(0.3), math.sin(0.3)], abs=1e-15)
    rng = np.random.default_rng(0)
    for _ in range(20):
        j = normalized(rng.normal(size=2) + 1j * rng.normal(size=2))
        s = stokes(j)
        assert s[1] ** 2 + s[2] ** 2 + s[3] ** 2 == pytest.approx(1, abs=1e-14)
        # a global phase changes nothing; a rotation of the frame turns S1, S2 by twice its angle
        assert stokes(j * cmath.exp(0.7j)) == pytest.approx(s, abs=1e-14)
        t = stokes(in_frame(j, 20))
        c, si = math.cos(math.radians(40)), math.sin(math.radians(40))
        assert t[1:3] == pytest.approx([c * s[1] + si * s[2], -si * s[1] + c * s[2]], abs=1e-14)
        assert t[3] == pytest.approx(s[3], abs=1e-14)
