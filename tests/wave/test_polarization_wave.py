"""The traced field of a polarized scene: each beamlet's amplitude is its
scalar amplitude times the ray's unit Jones vector in the detector's x and y, the field sums both components, a
fibre's LP01 mode takes either (coupling summed over both), and the two copies of an unpolarized ray add in power.
The reflections' phases are those the engine carries in the field (r_s = r_p = -1 at a mirror, i at a plain splitter,
the true phase of total internal reflection), in place of wave._reflection_phase's fixed i and -1.

Closed forms: interferometer ports and visibilities against the scalar ones and against what the field vectors make
of them (s and p fringes, arms whose fields are orthogonal), fibre couplings against exp(-d^2 / w^2), power
conservation at a lossless splitter, and the phase of total internal reflection in the summed field."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from physics_bench import FIBRE, LAM, _mach_zehnder, _michelson_data, fibre_pair

from optomech import wave
from optomech.analysis import report as analysis
from optomech.engine.trace import trace
from optomech.scene import scene_from_dict

EXAMPLES = Path(__file__).parents[2] / "examples"
POLARIZATIONS = ["unpolarized", {"linear_deg": 0}, {"linear_deg": 90}, {"linear_deg": 30}, {"circular": "right"}]
R2 = math.sqrt(0.5)


def gaussian(w0, wavelength_nm=633, rays=200, polarization=None, **kw):
    src = {"name": "src", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0], "waist_diameter": 2 * w0,
           "wavelength_nm": wavelength_nm, "rays": rays, **kw}
    if polarization is not None:
        src["polarization"] = polarization
    return src


def with_polarization(data, polarization):
    """A scene dict with every source given this polarization (None: the key left out, an unpolarized scene)."""
    data = {**data, "sources": [dict(s) for s in data["sources"]]}
    if polarization is not None:
        for s in data["sources"]:
            s["polarization"] = polarization
    return data


def example(name, polarization=None):
    return scene_from_dict(with_polarization(yaml.safe_load((EXAMPLES / name).read_text()), polarization))


def ports(scene, names):
    """port_power at each named detector; at a monitor named 'back', of the light going back towards the source."""
    res = trace(scene)
    out = []
    for name in names:
        h = res.detector_hits[name]
        if name == "back":
            n = h["x"].shape[0]
            m = h["dir"][:, 2] > 0
            h = {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in h.items()}
        out.append(float(analysis.measure(h, "port_power")[0]))
    return out


# ---------------------------------------------------------------- the two copies of unpolarized light


def test_the_copies_of_unpolarized_light_add_in_power_at_a_fibre():
    # examples/fiber_to_fiber.yaml with its source unpolarized in a polarized scene: two copies of each ray, x and y,
    # half the power each. They must add in power: the same coupling as the scalar trace (to the Fresnel s and p
    # difference at the asphere faces, about 1e-6) and one path, not two arms of an interferometer (before: 2 paths,
    # port_power 1.96).
    plain = trace(example("fiber_to_fiber.yaml")).detector_hits["fiber_out"]
    hits = trace(example("fiber_to_fiber.yaml", "unpolarized")).detector_hits["fiber_out"]
    assert "beam_pol" not in plain and "beam_pol" in hits
    assert set(np.unique(hits["pol_copy"]).tolist()) == {0, 1}
    report = analysis.wave_report(hits)
    assert "paths" not in report and "port_power" not in report
    assert report["coupling"] == pytest.approx(analysis.wave_report(plain)["coupling"], abs=3e-6)
    (b,) = wave.groups(hits)
    assert len(wave.paths(b)) == 1
    # the copies of one path share its key without the copy (attach: beam_piece), though their path keys differ
    assert len(np.unique(hits["path"])) == 2 and len(np.unique(hits["beam_piece"])) == 1
    # the optimizer's residuals still square-sum to what misses the mode
    r, eta = wave.coupling_residuals(hits, with_coupling=True)
    assert float((r * r).sum()) == pytest.approx(1 - eta, abs=1e-12)
    assert eta == pytest.approx(float(wave.total_coupling(hits)[0]), rel=1e-12)


@pytest.mark.parametrize("polarization", POLARIZATIONS)
def test_a_fibre_couples_light_of_any_polarization_alike(polarization):
    # A 4f relay of ideal lenses (no Fresnel faces) images a fibre's mode onto a second fibre offset by d: the coupling
    # is exp(-d^2 / w^2) whatever the polarization (an LP01 mode takes both), and equal to the scalar field's.
    d = 0.02
    src = gaussian(FIBRE, wavelength_nm=780, rays=400)
    scalar = trace(scene_from_dict({"sources": [src], "elements": fibre_pair(dy=d)})).detector_hits["fibre"]
    scene = scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780, rays=400, polarization=polarization)],
                             "elements": fibre_pair(dy=d)})
    hits = trace(scene).detector_hits["fibre"]
    eta = float(wave.total_coupling(hits)[0])
    # (circular light: 2e-9 apart, the lenses turning each ray's field about its own axis of bending)
    assert eta == pytest.approx(float(wave.total_coupling(scalar)[0]), abs=1e-8)
    assert eta == pytest.approx(math.exp(-(d / FIBRE) ** 2), abs=1e-3)
    # the moments sum both components: the beam is the scalar one
    got, want = wave.beam(wave.groups(hits)[0]), wave.beam(wave.groups(scalar)[0])
    assert got["waist_diameter_mm"] == pytest.approx(want["waist_diameter_mm"], rel=1e-9)
    assert got["m2"] == pytest.approx(want["m2"], rel=1e-9)


def test_unpolarized_coupled_power_is_the_mean_of_the_x_and_y_linear_ones():
    # A thin window at 56 deg (near Brewster's angle for n = 1.5) between the relay's lenses passes p light whole and s
    # light some 0.73 of it, and shifts the beam, which tilts it at the fibre (coupling about 0.5). Unpolarized light
    # is the two linear lights at half power each: its coupled power is their mean, its coupling their mean weighed
    # by the power each brings.
    window = {"name": "W", "type": "lens", "position": [50, 0, 0], "yaw_deg": 56, "r1": math.inf, "r2": math.inf,
              "thickness": 0.5, "diameter": 25, "material": 1.5}

    def at_fibre(polarization):
        scene = scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780, rays=400, polarization=polarization)],
                                 "elements": [*fibre_pair(), window]})
        hits = trace(scene).detector_hits["fibre"]
        power = float(hits["power"].sum())
        return float(wave.total_coupling(hits)[0]), power

    (ex, px), (ey, py), (eu, pu) = (at_fibre(p) for p in ({"linear_deg": 0}, {"linear_deg": 90}, "unpolarized"))
    assert px == pytest.approx(1.0, abs=1e-3) and py < 0.8  # p (along x, in the table) passes, s loses
    assert 0.3 < ex < 0.8 and 0.3 < ey < 0.8
    assert pu == pytest.approx((px + py) / 2, rel=1e-12)
    assert eu * pu == pytest.approx((ex * px + ey * py) / 2, rel=1e-9)


# ---------------------------------------------------------------- interferometers


@pytest.mark.parametrize("polarization", POLARIZATIONS)
def test_michelson_ports_are_the_scalar_ones_for_any_polarization(polarization):
    # Both arms take one splitter reflection and one mirror (r_s = r_p = -1) and come back along one line: their
    # fields stay parallel, so the ports are the scalar ones, P0 (1 + cos(4 pi dL / lambda)) / 2 at the output and the
    # rest towards the source (a lossless splitter conserves the power in field terms), for linear, circular and
    # unpolarized light alike. The Jones phases replace the fixed i and -1: both applied would move the fringe.
    for frac in (0.0, 0.125, 0.25, 0.375):
        data = _michelson_data(d1=frac * LAM)
        out, back = ports(scene_from_dict(with_polarization(data, polarization)), ("out", "back"))
        assert out + back == pytest.approx(1.0, abs=1e-6)
        assert out == pytest.approx((1 + math.cos(4 * math.pi * frac)) / 2, abs=1e-6)  # the scalar trace's closed
        # form too: physics/test_interferometer_ports.py::test_michelson_ports_share_the_input_at_any_arm_offset


def scalar_ports(scene, names, monkeypatch):
    """ports() of the scalar field, as a scene that names no polarization was traced before it was traced as
    unpolarized light where paths meet (trace.UNPOLARIZED_INTERFERENCE off)."""
    tracemod = importlib.import_module("optomech.engine.trace")

    with monkeypatch.context() as m:
        m.setattr(tracemod, "UNPOLARIZED_INTERFERENCE", False)
        return ports(scene, names)


def test_a_mach_zehnder_with_an_odd_count_of_reflections_between_arms_has_complementary_s_and_p_fringes(monkeypatch):
    # Every reflection is the mirror image H of the field times r, the same r for s and p (contract ruling 3: an ideal
    # mirror -1, a plain splitter i): in the basis that follows the ray, s takes r and p takes -r (H turns the frame
    # over). Arms of 2 and 3 reflections to a port therefore meet in phase for one and pi apart for the other: the
    # s fringe (light along y, out of the table) is the scalar one, which gives every reflection the s phase, and the
    # p fringe its complement; unpolarized light, the mean of the two, shows none (0.5 at each port, visibility 0).
    for frac in (0.0, 0.125, 0.25):
        d = frac * LAM
        scalar = scalar_ports(_mach_zehnder(d), ("out1", "out2"), monkeypatch)
        s = ports(_mach_zehnder(d, polarization={"linear_deg": 90}), ("out1", "out2"))
        p = ports(_mach_zehnder(d, polarization={"linear_deg": 0}), ("out1", "out2"))
        assert s == pytest.approx(scalar, abs=1e-9)
        assert p == pytest.approx(scalar[::-1], abs=1e-9)
        # light at 30 deg from x: cos^2 of it is p, sin^2 s, and they do not interfere with each other at a port
        mixed = ports(_mach_zehnder(d, polarization={"linear_deg": 30}), ("out1", "out2"))
        assert mixed == pytest.approx([0.75 * a + 0.25 * b for a, b in zip(p, s)], abs=1e-9)
        # unpolarized light, named or not, shows no fringe:
        # physics/test_interferometer_ports.py::test_paths_that_meet_in_a_scene_without_polarization_are_traced_as_unpolarized_light


def turned_mach_zehnder(d=0.0, polarization=None, h=100.0):
    """A Mach-Zehnder (0.4 of the light into arm B) whose arm A climbs by a periscope that turns the beam from +x to +y
    (its image and its field turned by 90 deg), and whose arm B climbs straight (a periscope in one plane, no turn) and
    folds in the plane at the top; both arms 300 mm."""
    split = {"type": "beamsplitter", "yaw_deg": 135, "diameter": 25.4}
    mirror = {"type": "mirror", "diameter": 25.4}
    els = [{"name": "BS1", **split, "position": [50, 0, 0], "reflectance": 0.4},
           {"name": "BS2", **split, "position": [150, 100, h]},
           {"name": "out1", "type": "detector", "position": [200, 100, h], "axis": [1, 0, 0], "diameter": 25},
           {"name": "out2", "type": "detector", "position": [150, 150, h], "axis": [0, 1, 0], "diameter": 25},
           {"name": "MA1", **mirror, "position": [150 + d, 0, 0], "axis": [-R2, 0, R2]},
           {"name": "MA2", **mirror, "position": [150 + d, 0, h], "axis": [0, R2, -R2]},
           {"name": "MB1", **mirror, "position": [50, 50, 0], "axis": [0, -R2, R2]},
           {"name": "MB2", **mirror, "position": [50, 50, h], "axis": [0, R2, -R2]},
           {"name": "MB3", **mirror, "position": [50, 100, h], "axis": [R2, -R2, 0]}]
    return scene_from_dict({"sources": [gaussian(0.5, polarization=polarization)], "elements": els})


def test_arms_that_return_orthogonal_fields_do_not_interfere(monkeypatch):
    # Arm A's periscope turns the field by 90 deg, arm B's does not: light along x (or y) reaches the ports as x in
    # one arm and y in the other. Orthogonal fields add in power: each port takes half (a 50:50 BS2) whatever the
    # arm offset, and the visibility is 0. Light at theta from x: the arms' fields overlap by |sin 2 theta|, so the
    # visibility is the scalar one times that. Circular light: the arms' odd count of reflections between them turns
    # one hand into the other, orthogonal again; unpolarized light: each copy is orthogonal to itself in the other
    # arm. The scalar trace, which cannot see a turned field, shows full fringes.
    for frac in (0.0, 0.125, 0.25):
        d = frac * LAM
        with monkeypatch.context() as m:
            tracemod = importlib.import_module("optomech.engine.trace")

            m.setattr(tracemod, "UNPOLARIZED_INTERFERENCE", False)
            res = trace(turned_mach_zehnder(d))
        scalar = [float(analysis.measure(res.detector_hits[n], "visibility")[0]) for n in ("out1", "out2")]
        assert min(scalar) > 0.97
        for polarization in ({"linear_deg": 0}, {"linear_deg": 90}, {"circular": "left"}, "unpolarized", None):
            res = trace(turned_mach_zehnder(d, polarization))
            for name in ("out1", "out2"):
                h = res.detector_hits[name]
                assert float(analysis.measure(h, "port_power")[0]) == pytest.approx(0.5, abs=1e-9)
                assert float(analysis.measure(h, "visibility")[0]) == pytest.approx(0.0, abs=1e-9)
        res = trace(turned_mach_zehnder(d, {"linear_deg": 30}))
        for name, v in zip(("out1", "out2"), scalar):
            h = res.detector_hits[name]
            assert float(analysis.measure(h, "visibility")[0]) == pytest.approx(v * math.sin(math.radians(60)),
                                                                                abs=1e-9)
        a, b = (float(analysis.measure(res.detector_hits[n], "port_power")[0]) for n in ("out1", "out2"))
        assert a + b == pytest.approx(1.0, abs=1e-9)


def test_a_double_passed_quarter_wave_plate_makes_a_michelson_arm_orthogonal():
    # A quarter-wave plate at 45 deg in arm 1, passed twice, is a half-wave plate at 45 deg: light along x comes back
    # along y. The arms no longer interfere: the output port takes half the light at any arm offset, visibility 0.
    for frac in (0.0, 0.25):
        data = with_polarization(_michelson_data(d1=frac * LAM), {"linear_deg": 0})
        data["elements"].append({"name": "Q", "type": "waveplate", "position": [75, 0, 0], "axis": [1, 0, 0],
                                 "diameter": 25.4, "retardance": "quarter", "fast_axis_deg": 45})
        h = trace(scene_from_dict(data)).detector_hits["out"]
        assert float(analysis.measure(h, "port_power")[0]) == pytest.approx(0.5, abs=1e-6)
        assert float(analysis.measure(h, "visibility")[0]) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- the field's components


def test_the_summed_field_keeps_the_phase_of_total_internal_reflection():
    # Light at 45 deg between s and p, totally reflected once inside n = 1.51 at 54.6 deg (a Fresnel rhomb's face):
    # s and p come out delta apart (Born & Wolf), so the field the beamlets sum to at the beam's centre has
    # |S3| = sin(delta) and S1 = 0, as each ray's Jones vector has.
    from test_polarization_engine import tir_phase, tir_prism

    theta, n = 54.6, 1.51
    scene = scene_from_dict({"sources": [gaussian(0.2, rays=300, polarization={"linear_deg": 45})],
                             "elements": tir_prism(theta, n)})
    res = trace(scene)
    assert res.total_internal_reflections > 0
    (b,) = wave.groups(res.detector_hits["det"])
    centre = (b.weight[:, None] * b.q).sum(0) / b.weight.sum()
    E = wave.field(b, centre[None, :])[0][0]
    ex, ey = complex(E[0]), complex(E[1])
    s0 = abs(ex) ** 2 + abs(ey) ** 2
    assert (abs(ex) ** 2 - abs(ey) ** 2) / s0 == pytest.approx(0.0, abs=1e-3)
    assert abs(2 * (ex.conjugate() * ey).imag / s0) == pytest.approx(math.sin(tir_phase(math.radians(theta), n)),
                                                                     abs=1e-3)


def test_the_pair_sums_of_a_polarized_field_do_not_depend_on_the_threads():
    # PAIR_SLICES: the same field power bit for bit on one thread and on all, for the two copies of unpolarized light.
    import numba

    hits = trace(example("fiber_to_fiber.yaml", "unpolarized")).detector_hits["fiber_out"]
    powers = []
    for threads in (1, numba.config.NUMBA_NUM_THREADS):
        numba.set_num_threads(threads)
        try:
            (b,) = wave.groups(hits)
            powers.append(float(wave.field_power(b)))
        finally:
            numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    assert powers[0] == powers[1]
    # and the copies add: the field power of both is the sum of each one's
    (b,) = wave.groups(hits)
    each = [float(wave.field_power(wave.subset(b, b.copy == c))) for c in (0, 1)]
    assert powers[0] == pytest.approx(sum(each), rel=1e-12)
