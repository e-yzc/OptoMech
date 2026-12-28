"""Beams cut on their way: aberrated and clipped couplings against closed forms, edge power, pieces of a beam,
the ISO moments of hard-cut beams."""

import math

import numpy as np
import pytest
from physics_bench import FIBRE, LAM, fibre_pair, gaussian, run, spherically_aberrated_fibre, wave_at

from optomech import scene_from_dict, trace, wave


def test_spherical_aberration_couples_as_its_closed_form():
    # The pupil field exp(-r^2 / w^2 + i alpha t^2) against the matched mode exp(-r^2 / w^2): the coupling is
    # |int_0^inf e^-t e^(i alpha t^2) dt|^2 (t = 2 r^2 / w^2; the perfect lens carries the overlap to its focus).
    # With few rays the beamlets are wide against the aberration: the report flags the spread and asks for the
    # rays that resolve it, and there the coupling is the closed form's.
    alpha = 0.5
    # Gauss-Legendre on [0, 12.5] (the tail beyond is e^-12.5, 4e-6): the phase turns 12 times there, so 400 nodes
    # give the integral to rounding. NumPy only: the test suite does not depend on scipy.
    x, w = np.polynomial.legendre.leggauss(400)
    t = 6.25 * (x + 1)
    integral = 6.25 * np.sum(w * np.exp(-t + 1j * alpha * t * t))
    exact = abs(integral) ** 2
    assert exact == pytest.approx(0.52996, abs=1e-5)
    coarse = wave_at(*spherically_aberrated_fibre(alpha, 250), "fibre")
    assert coarse["beamlet_phase_error_rad"] > 0.5 and abs(coarse["coupling"] - exact) > 0.05
    rays = coarse["rays_needed"]
    assert 1500 <= rays <= 4000
    fine = wave_at(*spherically_aberrated_fibre(alpha, rays), "fibre")
    assert "beamlet_phase_error_rad" not in fine
    assert fine["coupling"] == pytest.approx(exact, abs=3e-3)


@pytest.mark.parametrize("alpha, rays", [(1.0, 250), (1.5, 250)])  # a denser start ends in the same retrace
def test_an_aberrated_beam_the_fibre_face_cuts_is_judged_at_its_closed_form(alpha, rays):
    # At alpha 1 the rays of the beam's rim land beyond the 2 mm face (36 of 250), so the beam counts as cut there.
    # Such a field is flagged at few rays (beamlet phase error) and is judged on the trace with the rays it asks
    # for (rays_needed: about 4000), where it couples as the closed form does. The diffracted focus puts all but
    # 2e-5 of the light on the face (a Hankel transform of the pupil field), so the face cuts nothing the closed form
    # of the whole beam does not hold.
    from optomech.analysis import report as analysis

    x, w = np.polynomial.legendre.leggauss(400)
    t = 6.25 * (x + 1)
    exact = abs(6.25 * np.sum(w * np.exp(-t + 1j * alpha * t * t))) ** 2
    field_rays = wave_at(*spherically_aberrated_fibre(alpha, rays), "fibre")["rays_needed"]
    assert field_rays >= 3000
    got = wave_at(*spherically_aberrated_fibre(alpha, field_rays), "fibre")
    assert "beamlet_phase_error_rad" not in got and got.get("edge_coupling_error", 0) <= analysis.EDGE_LIMIT
    assert got["coupling"] == pytest.approx(exact, abs=3e-3)


@pytest.mark.parametrize("rays", [250, 600, 1000])
def test_a_cut_that_stops_almost_nothing_of_an_aberrated_beam_is_almost_no_edge(rays):
    # The same bench, with beamlets too wide for the aberration (flagged): their field falls short of the light that
    # arrives by the expansion error (half of it at 250 rays), as it does with a face wide enough to cut nothing. That
    # is not the cut's: edge_power is measured in the launch plane, where the beamlets are exact (each piece's own
    # field against the uncut one), so the edge share is what the face cuts, below the 2e-5 of the diffracted focus
    # (the rays that miss carry 3e-4), and the coupling is the uncut face's. Taken from the field (share less field
    # power) the edge share was 0.52, 0.23 and 0.10, and the coupling 0.264, 0.330 and 0.354 against the uncut face's
    # 0.552, 0.431 and 0.392 (closed form 0.3593, which the resolved trace above reaches).
    from optomech import wave

    els, src = spherically_aberrated_fibre(1.0, rays)
    hits = trace(scene_from_dict({"sources": [src], "elements": els})).detector_hits["fibre"]
    (b,) = wave.groups(hits)
    assert hits["beam_edge"].any() and b.kept is not None  # the face cuts the rim's rays
    wide = [dict(e) for e in els]
    wide[-1]["diameter"] = 20
    uncut = trace(scene_from_dict({"sources": [src], "elements": wide})).detector_hits["fibre"]
    assert "beam_kept" not in uncut and not uncut["beam_edge"].any()
    missed = 1 - float(hits["power"].sum()) / float(uncut["power"].sum())
    assert 0 < missed < 5e-4
    assert wave.edge_share(b) < 2e-5
    assert float(wave.total_coupling(hits)[0]) == pytest.approx(float(wave.total_coupling(uncut)[0]), abs=1e-3)


def clipped_fibre(kind, a, rays):
    """A Gaussian beam cut by a round aperture of radius a at a perfect lens f, focused on a fibre whose mode is the
    focus the uncut beam would have, and that coupling in closed form. 'position': a 1 mm waist at the source, the
    aperture 20 mm on. 'angle': a 5 um fibre mode, collimated by a perfect lens 25 mm on (a 1.24 mm beam), cut 100 mm
    further on. The aperture is the lens's pupil, whose housing stops what passes outside it.

    The overlap is taken in the plane just past the cut, where the beam is exp(i k r^2 / 2 q) (q from the ABCD law)
    times the lens's exp(-i k r^2 / 2 f), and the mode, carried back from its waist f past the lens, exp(i k r^2 /
    2 q_m) with q_m = -f - i zR_m: eta = |int_0^a E M* r dr|^2 / (int_0^a |E|^2 r dr int_0^inf |M|^2 r dr). The
    integrand is exp(-alpha r^2), so the radial integral is (1 - exp(-alpha a^2)) / (2 alpha); a trapezoid sum of
    it checks that."""
    k = 2 * math.pi / (780e-6 if kind == "angle" else LAM)
    lam = 2 * math.pi / k
    if kind == "position":
        w0, d, f = 1.0, 20.0, 50.0
        src = gaussian(w0, rays=rays)
        q = d - 1j * math.pi * w0**2 / lam
        wf = lam * f / (math.pi * w0)
        els = []
    else:
        w0, f1, d, f = 0.005, 25.0, 100.0, 25.0
        src = gaussian(w0, wavelength_nm=780, rays=rays)
        q = 1 / (1 / (f1 - 1j * math.pi * w0**2 / lam) - 1 / f1) + d
        wf, d = w0, f1 + d
        els = [{"name": "C", "type": "ideal_lens", "position": [f1, 0, 0], "axis": [1, 0, 0], "focal_length": f1,
                "diameter": 20}]
    els += [{"name": "L", "type": "ideal_lens", "position": [d, 0, 0], "axis": [1, 0, 0], "focal_length": f,
             "diameter": 2 * a, "housing_diameter": 25},
            {"name": "fibre", "type": "detector", "position": [d + f, 0, 0], "axis": [1, 0, 0], "diameter": 2,
             "mode_field_diameter": 2 * wf}]
    qm = -f - 1j * math.pi * wf**2 / lam
    alpha = -0.5j * k * (1 / q - 1 / f - (1 / qm).conjugate())
    overlap = (1 - np.exp(-alpha * a * a)) / (2 * alpha)
    r = np.linspace(0, a, 20001)
    g = np.exp(-alpha * r * r) * r
    assert (g.sum() - (g[0] + g[-1]) / 2) * (r[1] - r[0]) == pytest.approx(overlap, rel=1e-6)
    w2, wm2 = (lam / (math.pi * (1 / x).imag) for x in (q, qm))  # 1/e^2 radii squared, from Im(1/q) = lambda / pi w^2
    exact = abs(overlap) ** 2 / ((1 - math.exp(-2 * a * a / w2)) * w2 / 4 * wm2 / 4)
    return els, src, exact


@pytest.mark.parametrize("kind, a", [("position", 1.0), ("position", 0.6), ("angle", 1.25)])
def test_a_beam_cut_by_an_aperture_couples_as_its_closed_form(kind, a):
    # Each beamlet is a whole Gaussian, so the hard edge of the aperture is blurred over a beamlet width: the field
    # lacks the light the sharp edge diffracts wide (edge_power_share, which goes as the beamlet width, so as
    # rays^-1/2), and normalised to its own power it couples 0.02 to 0.17 too much. Normalised to the light that
    # passed, it couples as the closed form does, closer with more rays. (The aperture stops 13.5% of the light at
    # its 1/e^2 radius, 51% at 0.6 of it.)
    from optomech.analysis import report as analysis

    found = {}
    for rays in (1000, 4000):
        els, src, exact = clipped_fibre(kind, a, rays)
        got = wave_at(els, src, "fibre")
        share = got["edge_power_share"]
        blurred = got["coupling"] / (1 - share)  # the field normalised to its own power
        assert blurred - exact > 0.02 + (0.1 if a < 1 and rays == 1000 else 0)
        assert got["coupling"] == pytest.approx(exact, abs=2e-3)
        found[rays] = (abs(got["coupling"] - exact), share, got)
    assert found[4000][0] < found[1000][0]
    assert found[4000][1] == pytest.approx(found[1000][1] / 2, rel=0.25)  # the share goes as rays^-1/2
    if a < 1:  # a quarter of the light is missing at 1000 rays: more are asked for, and they resolve it
        assert found[1000][2]["edge_coupling_error"] > analysis.EDGE_LIMIT and found[1000][2]["rays_needed"] >= 2000
        assert found[4000][2]["edge_coupling_error"] < analysis.EDGE_LIMIT and "rays_needed" not in found[4000][2]
    else:
        assert all("rays_needed" not in x[2] for x in found.values())


def test_a_cut_field_that_more_rays_resolve_says_so():
    from optomech.analysis import report as analysis

    els, src, _ = clipped_fibre("position", 0.6, 1000)
    out = run(els, source=src)
    assert out["detectors"]["fibre"]["wave"]["edge_coupling_error"] > analysis.EDGE_LIMIT
    (said,) = [d for d in out["diagnostics"] if "blurred where the beam was cut" in d]
    assert f"'rays: {out['detectors']['fibre']['wave']['rays_needed']}'" in said and "'src'" in said


def _cut_focus_iso(a, w0=1.0, f=50.0, lam=LAM):
    """A Gaussian beam (1/e^2 radius w0) cut at radius a by a perfect lens f, at its focus: the ISO 11146-1 4-sigma
    diameter (second moments over a square of three widths about the centre, iterated) of the paraxial focal field
    E(rho) = int_0^a exp(-r^2 / w0^2) J0(k r rho / f) r dr, and the M^2 with the divergence of the cut pupil, whose
    moments are finite (<theta_x^2> = <r^2> / 2 f^2 over the disc)."""
    k = 2 * math.pi / lam
    t = np.linspace(0, math.pi, 241)
    tw = np.full(t.size, t[1] - t[0])
    tw[[0, -1]] /= 2
    r = np.linspace(0, a, 1201)
    rw = np.full(r.size, r[1] - r[0])
    rw[[0, -1]] /= 2
    pupil = np.exp(-r * r / w0 ** 2) * r * rw
    rho = np.linspace(0, 4 * lam * f / a, 700)
    j0 = (np.cos(np.multiply.outer(np.multiply.outer(k * rho / f, r), np.sin(t))) * tw).sum(-1) / math.pi
    intensity = np.abs(j0 @ pupil) ** 2
    s = lam * f / (2 * math.pi * w0)  # the uncut focus's sigma, to start from
    for _ in range(200):
        g = np.linspace(-6 * s, 6 * s, 401)
        X, Y = np.meshgrid(g, g)
        I = np.interp(np.hypot(X, Y), rho, intensity, right=0.0)
        s, last = math.sqrt((I * X * X).sum() / I.sum()), s
        if abs(s - last) < 1e-10 * s:
            break
    assert 6 * s < rho[-1]
    p = np.exp(-2 * r * r / w0 ** 2) * r * rw
    sigma_theta = math.sqrt(0.5 * (p * r * r).sum() / p.sum()) / f
    return 4 * s, 2 * k * s * sigma_theta


def test_a_cut_beam_is_measured_over_three_widths_and_approaches_its_closed_form():
    # The focus of a hard-cut beam has diffraction wings whose second moment is not finite: over the whole field the
    # beamlets' (whose blur of the cut narrows with the rays) grew without bound. ISO 11146-1 takes the moments over
    # three widths, which are finite: for a Gaussian cut at its 1/e^2 radius, a 0.03119 mm focus and M^2 1.283
    # (_cut_focus_iso). The beamlets' field lacks the share of the light the sharp cut diffracts wide
    # (edge_power_share), part of which lies within those widths: their M^2 approaches the closed form from below,
    # short of it by 3 to 4 times that share at this focus (fiber_confocal: 1.07 at 1000 rays to 1.22 at 8000).
    diameter, m2 = _cut_focus_iso(1.0)
    assert diameter == pytest.approx(0.03119, rel=2e-3) and m2 == pytest.approx(1.283, abs=2e-3)
    short = []
    for rays in (1000, 4000):
        els, src, _ = clipped_fibre("position", 1.0, rays)
        hits = trace(scene_from_dict({"elements": els, "sources": [src]})).detector_hits["fibre"]
        group, = wave.groups(hits)
        got = wave.beam(group)
        share = wave.edge_share(group)
        assert 2 * share < m2 - got["m2"][0] < 4.5 * share, rays
        assert got["m2"][0] == pytest.approx(got["m2"][1], abs=0.01)
        assert 0 < diameter - got["beam_diameter_mm"][0] < 2.5 * share * diameter
        short.append(m2 - got["m2"][0])
    assert short[1] < 0.6 * short[0]  # as the share: rays^-1/2


def _knife_focus_iso(a, w0=1.0, f=50.0, lam=LAM):
    """A Gaussian beam (1/e^2 radius w0) cut by a straight knife edge at x = a (light passes x < a) and focused by a
    perfect lens f: along x the ISO 11146-1 4-sigma diameter of the focal field E(u) = int exp(-x^2 / w0^2 - i k x u
    / f) dx over x < a (second moments over +-6 sigma about the centroid, iterated: the rectangle of three widths,
    which along x is a 1-D window since the field is a product of x and y), and the M^2 with the divergence of the
    cut pupil's intensity (its centred <x^2> / f^2). Along y the beam is uncut (M^2 1)."""
    k = 2 * math.pi / lam
    x = np.linspace(-6 * w0, a, 6001)
    xw = np.full(x.size, x[1] - x[0])
    xw[[0, -1]] /= 2
    pupil = np.exp(-x * x / w0 ** 2) * xw
    s, c = lam * f / (2 * math.pi * w0), 0.0
    for _ in range(300):
        u = np.linspace(c - 6 * s, c + 6 * s, 2001)
        intensity = np.abs(np.exp(-1j * k * np.outer(u, x) / f) @ pupil) ** 2
        c2 = (intensity * u).sum() / intensity.sum()
        s2 = math.sqrt((intensity * (u - c2) ** 2).sum() / intensity.sum())
        done = abs(s2 - s) < 1e-11 * s and abs(c2 - c) < 1e-11 * s
        s, c = s2, c2
        if done:
            break
    p = np.exp(-2 * x * x / w0 ** 2) * xw
    mean = (p * x).sum() / p.sum()
    sigma_theta = math.sqrt((p * (x - mean) ** 2).sum() / p.sum()) / f
    return 4 * s, 2 * k * s * sigma_theta


def _knife_focus(a, rays, w0=1.0, d=20.0, f=50.0):
    """A Gaussian beam cut by a straight edge (a wide square block whose edge is at y = a, 1 mm before a perfect lens
    f, 20 mm from the waist), focused on a detector; the edge lies along the detector's local y, so the cut axis is
    its first."""
    return [{"name": "K", "type": "block", "position": [d - 1, a + 20, 0], "axis": [1, 0, 0],
             "aperture": {"rectangle": [40, 40]}},
            {"name": "L", "type": "ideal_lens", "position": [d, 0, 0], "axis": [1, 0, 0], "focal_length": f,
             "diameter": 20},
            {"name": "det", "type": "detector", "position": [d + f, 0, 0], "axis": [1, 0, 0], "diameter": 2}], \
        gaussian(w0, rays=rays)


def test_the_knife_edge_reference_is_a_gaussian_focus_when_nothing_is_cut():
    # The edge far out (5 radii): the focus of the whole Gaussian, 1/e^2 diameter 2 lambda f / (pi w0), and M^2 1.
    diameter, m2 = _knife_focus_iso(5.0)
    assert diameter == pytest.approx(2 * LAM * 50.0 / (math.pi * 1.0), rel=1e-4)
    assert m2 == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("rays", [1000, 4000])
@pytest.mark.parametrize("cut", ["round", "knife"])
def test_a_cut_beams_iso_width_and_m2_are_their_closed_form_at_1000_and_4000_rays(cut, rays):
    if cut == "round":
        diameter, m2 = _cut_focus_iso(1.0)
        els, src, _ = clipped_fibre("position", 1.0, rays)
        els[-1].pop("mode_field_diameter")
        name = "fibre"
    else:
        diameter, m2 = _knife_focus_iso(0.5)
        assert diameter == pytest.approx(0.03651, rel=2e-3) and m2 == pytest.approx(1.438, abs=2e-3)
        els, src = _knife_focus(0.5, rays)
        name = "det"
    got = wave_at(els, src, name)
    if cut == "knife":
        assert got["beam_diameter_mm"][1] == pytest.approx(2 * LAM * 50 / math.pi, rel=0.02)
        assert got["m2"][1] == pytest.approx(1.0, abs=0.01)  # along the edge the beam is uncut
    assert got["beam_diameter_mm"][0] == pytest.approx(diameter, rel=0.02)
    assert got["m2"][0] == pytest.approx(m2, rel=0.02)


@pytest.mark.parametrize("rays", [250, 1000])
def test_a_monitor_edge_across_the_beam_leaves_the_field_as_it_was(rays):
    # A perfectly imaged fibre couples 1. A monitor whose edge runs through the beam axis, in the collimated beam or
    # in the diverging one, stops nothing. Its two sides share one optical path key even though their recorded
    # segments differ. Every ray keeps its beamlet (the axial ray too, whose neighbour traces straddle the edge),
    # nothing is taken for a cut edge, and the coupling is the one without the monitor, to the digit.
    from optomech import wave
    from optomech.analysis import report as analysis

    src = gaussian(FIBRE, wavelength_nm=780, rays=rays)
    plain = trace(scene_from_dict({"sources": [src], "elements": fibre_pair()})).detector_hits["fibre"]
    want = float(wave.total_coupling(plain)[0])
    assert want == pytest.approx(1, abs=2e-4)
    # The edge 0.2 um (0.1 um) off the axis: the axial ray passes it, the neighbour traces of its beamlet do not, and
    # the optical path key matches them across the monitor edge.
    for position, size in (([50, 0, 5 + 2e-7], [20, 10]), ([10, 0, 5 + 1e-7], [20, 10]), ([50, 5 + 2e-7, 0], [10, 20]),
                           ([50, 0, 4.9], [20, 10])):
        edge = {"name": "edge", "type": "monitor", "position": position, "axis": [1, 0, 0], "size": size}
        hits = trace(scene_from_dict({"sources": [src], "elements": [edge, *fibre_pair()]})).detector_hits["fibre"]
        assert len(np.unique(hits["path"])) == 2
        assert (hits["beam_source"] == 0).all() and not hits["beam_edge"].any()
        assert len(np.unique(hits["beam_piece"])) == 1
        (b,) = wave.groups(hits)
        assert wave.edge_power(b) == 0.0 and len(wave.paths(b)) == 1
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(want, abs=1e-9), position
        # one beam, not two that interfere: no port of an interferometer (it read 1.21 and a visibility of 0.21)
        assert float(analysis.measure(hits, "port_power")[0]) == pytest.approx(1.0, abs=1e-12)
        assert float(analysis.measure(hits, "visibility")[0]) == 0.0


@pytest.mark.usefixtures("field_coupling")
def test_a_phase_step_across_half_the_beam_couples_as_its_closed_form():
    # A phase plate over half of a collimated Gaussian beam adds a constant phase c there, and a perfect lens focuses
    # it on the fibre matched to the whole beam: the overlap is (1 + e^ic) / 2, the coupling cos^2(c / 2). The ray
    # map is continuous across the plate's edge, but the optical path steps by c / k: for c a whole number of waves
    # the step is no edge at all (one field across the seam, wave._arrivals), otherwise it diffracts as an edge does,
    # and each side is a piece of the beam cut there. The pieces are judged apart (wave._copies): what each lacks
    # at its blurred edge (edge_power) does not hang on how they interfere at the fibre, which moves light between
    # the fibre and the rest of the plane (taking them as one field gave an edge share of 0.35 at c = pi, twice
    # that at pi / 2). The pieces are disjoint at launch, so the light's own cross term between them integrates to 0;
    # the beamlets' (their blurred edges overlapping, edge_power cos c) is left out of the power the coupling is
    # normalised to (wave.held_power): with it the coupling was 0.690 at c = pi / 3 and 0.274 at 2 pi / 3.
    from optomech import wave
    from optomech.wave.coupling import guided_power

    w, f = 1.0, 100.0
    wf = LAM * f / (math.pi * w)
    shares = {}
    for c in (math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi, 2 * math.pi):
        els = [{"name": "P", "type": "phase_plate", "position": [20, 0, 0], "axis": [1, 0, 0], "reflects": False,
                "aperture": {"polygon": [[0, -20], [20, -20], [20, 20], [0, 20]]}, "phase": {"polynomial": [[0, 0, c]]}},
               {"name": "L", "type": "ideal_lens", "position": [50, 0, 0], "axis": [1, 0, 0], "focal_length": f,
                "diameter": 20},
               {"name": "fibre", "type": "detector", "position": [50 + f, 0, 0], "axis": [1, 0, 0], "diameter": 2,
                "mode_field_diameter": 2 * wf}]
        hits = trace(scene_from_dict({"sources": [gaussian(w)], "elements": els})).detector_hits["fibre"]
        (b,) = wave.groups(hits)
        # Two optical paths, by the plate or by its side, each with two polarization copies. The field calculation
        # joins the sides of a whole-wave step after the ray trace has already chosen those copies.
        assert b.copy is not None and len(np.unique(b.path)) == 4
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(math.cos(c / 2) ** 2, abs=1e-4)
        assert float(wave.port_power(hits)[0]) == pytest.approx(1.0, abs=1e-10)
        assert float(wave.visibility(hits)[0]) == 0.0
        assert float((wave.port_residuals(hits) ** 2).sum()) == pytest.approx(1.0, abs=1e-10)
        assert float(guided_power(hits)[0]) == pytest.approx(math.cos(c / 2) ** 2, abs=1e-4)
        shares[c] = wave.edge_share(b)
        assert len(wave.paths(b)) == len(wave._copies(b)) == (1 if c > 6 else 2)
        if c < 6:  # nothing is lost: what the field holds and what its edges lack is the light that passed
            _, M = wave.path_products(b)
            passed = float(b.share.sum())
            assert 2 * float(M[0, 1].real) == pytest.approx(wave.edge_power(b) * math.cos(c), abs=1e-4 * passed)
            assert wave.held_power(b) + wave.edge_power(b) == pytest.approx(passed, rel=3e-4)
    assert shares[2 * math.pi] == 0.0
    assert 0.1 < shares[math.pi / 2] < 0.25 and shares[math.pi] == pytest.approx(shares[math.pi / 2], rel=1e-3)
    assert shares[math.pi / 3] == pytest.approx(shares[math.pi / 2], rel=1e-3)


@pytest.mark.usefixtures("field_coupling")
def test_half_waveplate_over_half_the_pupil():
    # The fast component is unchanged. The slow component changes sign across
    # the pupil and has zero overlap with a centred Gaussian mode.
    plate = {"name": "P", "type": "waveplate", "position": [1, 0, 0], "axis": [1, 0, 0],
             "aperture": {"polygon": [[0, -5], [5, -5], [5, 5], [0, 5]]},
             "retardance": "half", "fast_axis_deg": 0}
    face = {"name": "fibre", "type": "detector", "position": [2, 0, 0], "axis": [1, 0, 0],
            "diameter": 10, "mode_field_diameter": 1}
    for pol, eta in (({"linear_deg": 0}, 1), ({"linear_deg": 45}, 0.5), ("unpolarized", 0.5)):
        src = gaussian(0.5, polarization=pol)
        hits = trace(scene_from_dict({"sources": [src], "elements": [plate, face]})).detector_hits["fibre"]
        assert len(np.unique(hits["beam_piece"])) == (1 if eta == 1 else 2)
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(eta, abs=1e-4)


def test_half_a_beam_folded_onto_the_other_is_two_pieces():
    # Lloyd's mirror: a mirror at grazing incidence folds part of a beam (tilted 1 mrad onto it) back across the
    # part that passes its end, and both reach the detector, ray-disjoint. The fold turns the light 2 mrad at the
    # mirror's end, many beamlet widths in angle, so that edge is a cut (wave._arrivals), and the two pieces are
    # judged apart (wave._copies): each lacks what its own blurred edge diffracts (in the launch plane: Beamlets.kept,
    # which is what the field of each piece here lacks, the beamlets being exact on this bench). Their cross term,
    # which the beamlets put at 2 Re <E1|E2>, about 4% of the power here, integrates to 0 for the light, the pieces
    # being disjoint at launch: it is neither light lost at an edge nor power the coupling is normalised to
    # (wave.held_power), and the lossless mirror brings all the light that passed. That is of s light (along z, across
    # the plane of the fold); unpolarized light (the scene naming none: trace.paths_meet traces it so) adds p light's
    # fringe, the complement of s light's at one reflection more on one piece, and its cross term sums to 0, with the
    # same edge power.
    from optomech import wave

    alpha, w, end, at = 0.001, 0.5, 480.0, 700.0
    els = [{"name": "M", "type": "mirror", "position": [(end - 20) / 2, 0, 0], "axis": [0, 1, 0],
            "aperture": {"rectangle": [end + 20, 20]}},
           {"name": "det", "type": "detector", "position": [at, 0, 0], "axis": [1, 0, 0], "diameter": 20}]

    def beamlets(polarization):
        src = gaussian(w, rays=1000, position=[-20, 0, 0], axis=[1, -alpha, 0])
        if polarization is not None:
            src["polarization"] = polarization
        (out,) = wave.groups(trace(scene_from_dict({"sources": [src], "elements": els})).detector_hits["det"])
        return out

    b = beamlets({"linear_deg": 90})
    parts = wave._copies(b)
    assert len(wave.paths(b)) == 2 and len(parts) == 2
    assert not np.isin(b.ray[parts[0]], b.ray[parts[1]]).any()  # the old rule joined pieces that share no rays
    _, M = wave.path_products(b)
    each = [float(b.share[m].sum()) - float(wave.field_power(wave.subset(b, m))) for m in parts]
    assert wave.edge_power(b) == pytest.approx(sum(float((b.share - b.kept)[m].sum()) for m in parts), rel=1e-12)
    assert wave.edge_power(b) == pytest.approx(sum(each), rel=1e-8)
    assert 2 * float(M[0, 1].real) > 0.03 * float(b.share.sum())
    assert wave.held_power(b) == pytest.approx(float(np.diagonal(M).real.sum()), rel=1e-9)
    assert wave.held_power(b) + wave.edge_power(b) == pytest.approx(float(b.share.sum()), rel=1e-6)
    u = beamlets(None)
    assert u.copy is not None and len(wave._copies(u)) == 2
    _, Mu = wave.path_products(u)
    assert abs(float(Mu[0, 1].real)) < 1e-9 * float(u.share.sum())
    assert wave.edge_power(u) == pytest.approx(wave.edge_power(b), rel=1e-9)
    assert wave.held_power(u) + wave.edge_power(u) == pytest.approx(float(u.share.sum()), rel=1e-6)


@pytest.mark.parametrize("cut, ratio, masked", [
    ("round", 0.69, False), ("round", 0.70, True), ("round", 1.60, True), ("round", 2.00, True),
    ("round", 3.50, True), ("knife", 0.34, False), ("knife", 0.35, True), ("knife", 3.00, True),
    ("knife", 3.50, True),
])
@pytest.mark.parametrize("rays", [250, 1000, 2000, 4000])
def test_focal_pupil_dispatch(cut, ratio, rays, masked):
    # The geometry decides, never the ray count: the two lower opening limits are where the masked field's M^2 leaves
    # the closed form by more than 2% (see focal_pupil); there is no upper one.
    from optomech.wave.masked import focal_pupil

    stop_z = 20 if cut == "round" else 19
    opening = ratio * math.hypot(1, stop_z * LAM / math.pi)
    if cut == "round":
        els, src, _ = clipped_fibre("position", opening, rays)
    else:
        els, src = _knife_focus(opening, rays)
    scene = scene_from_dict({"elements": els, "sources": [src]})
    assert (focal_pupil(scene, els[-1]["name"]) is not None) == masked


def test_named_source_target_and_report_share_the_same_masked_field(monkeypatch):
    from optomech.analysis import report
    from optomech.optimize.residuals import target_hits
    from optomech.scene import Target
    from optomech.wave import masked

    els, src = _knife_focus(0.5, 1000)
    # Reflect the knife and cut along detector y instead of x.
    els[0]["position"] = [19, 0, -20.5]
    scene = scene_from_dict({"elements": els, "sources": [src]})
    res = trace(scene)
    target = Target("det", "beam_diameter_mm", (0.0365,), 0.001, source="src")
    hits = target_hits(scene, res, target)
    assert hits is res.detector_hits["det"]
    masked.pupil_moments.cache_clear()
    assert report.measure(hits, "power")[0] > 0
    assert masked.pupil_moments.cache_info().misses == 0
    size = report.measure(hits, target.measure)[0]
    assert size == pytest.approx(0.03651, rel=0.02)

    def unexpected(*args):
        pytest.fail("report recalculated the cached moments")

    monkeypatch.setattr(masked, "masked_moments", unexpected)
    monkeypatch.setattr(wave, "beam", unexpected)
    got = report.wave_report(hits)
    assert got["beam_diameter_mm"] == pytest.approx([2 * LAM * 50 / math.pi, size], rel=1e-4)
    assert got["m2"] == pytest.approx([1, 1.438], rel=0.02)


def _hits_and_group(els, src, name):
    hits = trace(scene_from_dict({"elements": els, "sources": [src]})).detector_hits[name]
    return hits, wave.groups(hits)[0]


def test_the_masked_field_is_taken_by_what_the_beamlets_lack_not_by_the_ray_count():
    # A knife through the beam at 0.5 radii: the beamlets lack a large share of the light, so the masked field's
    # moments are reported, the same at 1000, 2000 and 4000 rays (the masked field uses no rays).
    from optomech.analysis.measures import measured_beam
    from optomech.wave.masked import BEAMLET_ERROR_PER_SHARE, MASKED_ABOVE, PupilHits

    got = {}
    for rays in (1000, 2000, 4000):
        els, src = _knife_focus(0.5, rays)
        hits, group = _hits_and_group(els, src, "det")
        assert isinstance(hits, PupilHits)
        assert BEAMLET_ERROR_PER_SHARE * wave.edge_share(group) > MASKED_ABOVE, rays
        got[rays] = measured_beam(hits, group)
        assert got[rays] is hits.pupil.moments
    for rays in (2000, 4000):
        for key in got[1000]:
            assert np.asarray(got[rays][key]) == pytest.approx(np.asarray(got[1000][key]), rel=1e-9, abs=1e-12), key


def test_a_nearly_uncut_beam_takes_the_beamlets_though_it_has_a_pupil():
    # The round pupil at 3.5 radii cuts e^-24.5 of the power: the geometry has a pupil, the beamlets lack next to
    # nothing, so their moments are reported and no masked field is computed.
    from optomech.analysis.measures import measured_beam
    from optomech.wave import masked

    masked.pupil_moments.cache_clear()
    els, src, _ = clipped_fibre("position", 3.5 * math.hypot(1, 20 * LAM / math.pi), 1000)
    els[-1].pop("mode_field_diameter")
    hits, group = _hits_and_group(els, src, "fibre")
    assert isinstance(hits, masked.PupilHits)
    assert masked.BEAMLET_ERROR_PER_SHARE * wave.edge_share(group) < masked.MASKED_ABOVE
    got, beamlets = measured_beam(hits, group), wave.beam(group)
    assert got.keys() == beamlets.keys()
    for key in got:
        assert np.asarray(got[key]) == pytest.approx(np.asarray(beamlets[key]), rel=1e-12, abs=1e-12)
    assert masked.pupil_moments.cache_info().misses == 0


def test_masked_moments_are_computed_once_per_pupil_geometry():
    # Pupil is a frozen dataclass: an equal Pupil from another trace hits the cache and recomputes nothing.
    from optomech.wave import masked

    els, src = _knife_focus(0.5, 250)
    scene = scene_from_dict({"elements": els, "sources": [src]})
    first, second = masked.focal_pupil(scene, "det"), masked.focal_pupil(scene, "det")
    assert first is not second and first == second and hash(first) == hash(second)
    masked.pupil_moments.cache_clear()

    def misses():  # computations, by whichever form (a knife: masked_knife's 1-D)
        return masked.pupil_moments.cache_info().misses

    one = first.moments
    assert second.moments is one and misses() == 1
    other = masked.focal_pupil(scene_from_dict({"elements": _knife_focus(0.6, 250)[0], "sources": [src]}), "det")
    assert other != first
    assert other.moments is not one and misses() == 2


def test_beam_command_preserves_the_masked_pupil_from_trace():
    from optomech.analysis.report import wave_report
    from optomech.view.render import beam_hits, beam_report
    from optomech.wave.masked import PupilHits

    els, src = _knife_focus(0.5, 1000)
    scene = scene_from_dict({"elements": els, "sources": [src]})
    res = trace(scene)
    hits = res.detector_hits["det"]
    assert isinstance(hits, PupilHits)
    reference = wave_report(hits)
    assert reference["m2"] == pytest.approx([1.438, 1], rel=0.02)
    for source in (None, "src"):
        selected = beam_hits(scene, res, "det", source)
        assert selected is hits
        assert beam_report(selected, res, "det", source)["wave"] == reference


@pytest.mark.parametrize("cut", ["round", "knife"])
def test_passive_monitors_preserve_the_masked_focal_pupil(cut):
    from physics_bench import monitor

    from optomech.analysis.report import wave_report
    from optomech.wave.masked import PupilHits

    if cut == "round":
        els, src, _ = clipped_fibre("position", 1.0, 1000)
        els[-1].pop("mode_field_diameter")
        name = "fibre"
    else:
        els, src = _knife_focus(0.5, 1000)
        name = "det"
    plain, _ = _hits_and_group(els, src, name)
    probes = [dict(monitor(10), diameter=1), dict(monitor(40), name="after")]
    monitored, _ = _hits_and_group([*els, *probes], src, name)
    assert isinstance(monitored, PupilHits) and monitored.pupil == plain.pupil
    expected, got = wave_report(plain), wave_report(monitored)
    for key in ("beam_diameter_mm", "waist_diameter_mm", "m2"):
        assert got[key] == expected[key]


def test_clipped_mismatched_fibre_warns_without_changing_the_selected_model():
    import yaml

    from optomech import summarize
    from optomech.optimize.solver import optimize, optimize_dict
    from optomech.view.render import beam_report

    # Twice the matched mode radius at focus means half the matched pupil radius.
    # The paraxial shortcut scales the uncut overlap by throughput. The true overlap
    # integrates the product of the two Gaussians over the illuminated disc.
    els, src, _ = clipped_fibre("position", 0.5, 1000)
    els[-1]["mode_field_diameter"] *= 2
    passed = 1 - math.exp(-2 * 0.5**2)
    exact = 0.64 * (1 - math.exp(-5 * 0.5**2))**2 / passed
    assert exact == pytest.approx(0.828, abs=0.001)
    data = {"elements": els, "sources": [src],
            "optimize": {"variables": [{"of": "fibre", "vary": "x", "range": 1}],
                         "targets": [{"at": "fibre", "measure": "coupling", "target": 0.25, "tolerance": 0.03}]}}
    scene = scene_from_dict(data)
    res = trace(scene)
    report = summarize(scene, res, collisions="primitives")
    beam = beam_report(res.detector_hits["fibre"], res, "fibre", None)
    fiber = report["detectors"]["fibre"]["fiber"]
    assert fiber == beam["fiber"] and fiber["model"] == "paraxial" and fiber["clipped_mismatch"]
    assert fiber["coupling"] == pytest.approx(0.64 * passed, abs=0.005)
    for out in (report, beam):
        assert any("mode mismatch" in msg and "coupling: {model: field}" in msg for msg in out["diagnostics"])
        assert any("blurred where the beam was cut" in msg for msg in out["diagnostics"])

    for out, _ in (optimize_dict(data, max_iterations=0, summarize=False),
                   optimize(yaml.safe_dump(data), max_iterations=0)):
        target, = out["targets"]
        assert target["model"] == "paraxial" and target["met"]
        assert target["value"] == pytest.approx(fiber["coupling"], abs=1e-6)
        assert any("mode mismatch" in msg and "coupling: {model: field}" in msg for msg in out["diagnostics"])

    data["coupling"] = {"model": "field"}
    out, _ = optimize_dict(data, max_iterations=0, summarize=False)
    assert out["targets"][0]["model"] == "field"
    assert out["targets"][0]["value"] == pytest.approx(beam["wave"]["coupling"], abs=1e-6)
    assert not any("Paraxial fibre coupling" in msg for msg in out["diagnostics"])


@pytest.mark.parametrize("offset", [0.0, 0.01])
def test_clipped_beam_sensitivity_requires_one_propagation_model(offset):
    from optomech.optimize.solver import optimize_dict

    # Moving off the exact focal plane by the 10 nm probe loses the pupil correction.
    elements, source, _ = clipped_fibre("position", 1.0, 1000)
    elements[-1]["position"][0] += offset
    data = {"sources": [source], "elements": elements, "optimize": {
        "variables": [{"of": "fibre", "vary": "x", "range": 0.1}],
        "targets": [{"at": "fibre", "measure": "beam_diameter_mm", "target": 0.03119}]}}
    out, _ = optimize_dict(data, max_iterations=0, summarize=False)
    assert (out["sensitivity"] is None) == (offset == 0)
    assert any("masked-pupil" in note for note in out["diagnostics"]) == (offset == 0)
