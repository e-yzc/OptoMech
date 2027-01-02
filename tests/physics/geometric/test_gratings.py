"""Gratings: the grating equation, Littrow, evanescent orders, dispersion, the anamorphic factor, efficiency, every
order a ray, scalar blaze theory."""

import math

import numpy as np
import pytest
from physics_bench import LAM, _grating_scene, _leaving, _toward

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.parts.materials import refractive_index


def _heading(yaw, pitch=0.0):
    y, p = math.radians(yaw), math.radians(pitch)
    return math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)


def _sensor(direction, at, name="det", diameter=20):
    return {"name": name, "type": "detector", "diameter": diameter, "position": [at * c for c in direction],
            "axis": list(direction)}


@pytest.mark.parametrize("reflects", [False, True])
@pytest.mark.parametrize("order", [1, -1, 2])
def test_a_grating_sends_each_order_by_the_grating_equation(reflects, order):
    # In the grating's frame the direction across the grooves gains m lambda / d (n sin(out) = n sin(in) + m lambda /
    # d), the one along them is kept (conical incidence) and the normal one follows from the unit length: on the far
    # side in transmission, back on the near side in reflection. 600 lines/mm, three incidences, two tilts out of the
    # plane, two wavelengths; the orders that do not propagate stop and are counted.
    lines = 600.0
    cases = [(yaw, pitch, wl) for yaw in (0.0, 10.0, -25.0) for pitch in (0.0, 12.0) for wl in (450.0, 800.0)]
    sources = [_toward(f"s{i}", _heading(yaw, pitch), wl) for i, (yaw, pitch, wl) in enumerate(cases)]
    res = trace(_grating_scene({"type": "grating", "lines_per_mm": lines, "order": order, "reflects": reflects},
                               sources))
    checked = 0
    for i, (yaw, pitch, wl) in enumerate(cases):
        d = _heading(yaw, pitch)
        tx, ty = d[1] + order * wl * 1e-6 * lines, d[2]
        if tx * tx + ty * ty >= 1:
            continue
        tz = math.sqrt(1 - tx * tx - ty * ty) * (-1 if reflects else 1)
        assert _leaving(res, f"s{i}") == pytest.approx([tz, tx, ty], abs=1e-12)
        checked += 1
    assert checked >= 10
    assert sum(q["rays"] for q in res.evanescent) == len(cases) - checked


@pytest.mark.parametrize("lines, wl, order", [(1200, 633, -1), (600, 1064, -1), (1800, 405, -1), (300, 532, -3)])
def test_a_grating_in_littrow_returns_its_order_along_the_ray(lines, wl, order):
    # Littrow: 2 sin(theta) = |m| lambda / d, and the order goes back the way the light came.
    theta = math.degrees(math.asin(-order * wl * 1e-6 * lines / 2))
    res = trace(_grating_scene({"type": "grating", "lines_per_mm": lines, "order": order, "reflects": True},
                               [_toward("s", _heading(theta), wl)]))
    assert _leaving(res, "s") == pytest.approx([-c for c in _heading(theta)], abs=1e-12)


def test_an_evanescent_order_stops_the_ray_and_is_reported():
    # 2400 lines/mm at 500 nm, met at 20 deg: sin(out) = 0.342 + 1.2 > 1, so order 1 does not propagate; order 0
    # (the mirror reflection) does.
    d = _heading(20)
    back = (-d[0], d[1], 0.0)
    g = {"type": "grating", "lines_per_mm": 2400, "order": 1, "reflects": True, "efficiency": 0.7}
    src = _toward("s", d, 500.0, diameter=2, rays=30)
    scene = _grating_scene(g, [src], [_sensor(back, 50)])
    res = trace(scene)
    assert res.evanescent == [{"surface": 0, "order": 1.0, "wavelength_nm": 500.0, "rays": 30,
                               "power": pytest.approx(0.7)}]
    out = summarize(scene, res, collisions="primitives")
    assert out["detectors"]["det"]["rays"] == 0
    assert out["elements"]["G"]["evanescent_orders"] == [{"order": 1, "wavelength_nm": 500.0, "rays": 30,
                                                          "power": pytest.approx(0.7)}]
    assert any("'G'" in x and "order 1" in x and "500 nm" in x for x in out["diagnostics"])
    # with a second order that propagates, the ray goes on in it
    scene = _grating_scene({**g, "second_order": {"order": 0, "efficiency": 0.2}}, [src], [_sensor(back, 50)])
    out = summarize(scene, trace(scene), collisions="primitives")
    assert out["detectors"]["det"]["power"] == pytest.approx(0.2)
    assert out["elements"]["G"]["evanescent_orders"][0]["order"] == 1


def test_a_grating_and_lens_spread_wavelengths_by_the_linear_dispersion():
    # Order 1 of a transmission grating (1200 lines/mm) at normal incidence leaves at sin(theta) = lambda / d. A
    # perfect lens (f = 100 mm) on the axis of 600 nm's order focuses a wavelength at f tan(theta - theta0) from it,
    # so two lines 0.5 nm apart lie f m dlambda / (d cos theta0) apart, to first order (the linear dispersion).
    lines, f, wl0 = 1200.0, 100.0, 600.0
    theta = [math.asin(wl * 1e-6 * lines) for wl in (wl0, wl0 + 0.5, wl0 + 20)]
    a = (math.cos(theta[0]), math.sin(theta[0]), 0.0)
    lens = {"name": "L", "type": "ideal_lens", "focal_length": f, "diameter": 20, "position": [50 * c for c in a],
            "axis": list(a)}
    sources = [_toward(f"s{i}", (1, 0, 0), wl, diameter=2, rays=20) for i, wl in enumerate((wl0, wl0 + 0.5, wl0 + 20))]
    scene = _grating_scene({"type": "grating", "lines_per_mm": lines, "order": 1, "reflects": False}, sources,
                           [lens, _sensor(a, 50 + f)])
    hits = trace(scene).detector_hits["det"]
    x = [hits["x"][(hits["ray"] >= 20 * i) & (hits["ray"] < 20 * i + 20)] for i in range(3)]
    assert all(v.size == 20 and np.ptp(v) < 1e-9 for v in x)  # a perfect lens: each line is a point
    assert abs(x[0][0]) < 1e-12
    for i in (1, 2):
        assert abs(x[i][0]) == pytest.approx(f * math.tan(theta[i] - theta[0]), rel=1e-10)
    assert abs(x[1][0]) == pytest.approx(f * lines * 1e-6 * 0.5 / math.cos(theta[0]), rel=1e-3)


def test_a_grating_scales_the_beam_width_by_the_anamorphic_factor():
    # A collimated beam leaves a grating cos(theta_out) / cos(theta_in) times as wide across the grooves, as wide along
    # them. Rays: each ray's offset across the grooves at a plane square to the beam is that factor times its offset in
    # the mirror reflection (order 0). Field: a Gaussian beam with its waist (w0 = 1 mm) on the grating keeps a waist of
    # w0 times the factor there across the grooves, and M^2 = 1.
    lines, wl, yaw = 1200.0, 633.0, 10.0
    d = _heading(yaw)
    s_out = d[1] - wl * 1e-6 * lines
    out_dir = (-math.sqrt(1 - s_out ** 2), s_out, 0.0)
    mirror_dir = (-d[0], d[1], 0.0)
    factor = math.sqrt(1 - s_out ** 2) / d[0]
    g = {"type": "grating", "lines_per_mm": lines, "reflects": True}
    beam = _toward("s", d, wl, diameter=4, rays=60)
    order = trace(_grating_scene({**g, "order": -1}, [beam], [_sensor(out_dir, 40)])).detector_hits["det"]
    mirror = trace(_grating_scene({**g, "order": 0}, [beam], [_sensor(mirror_dir, 40)])).detector_hits["det"]
    assert np.array_equal(order["ray"], mirror["ray"])
    assert np.abs(order["x"]) == pytest.approx(factor * np.abs(mirror["x"]), abs=1e-12)
    assert np.abs(order["y"]) == pytest.approx(np.abs(mirror["y"]), abs=1e-12)
    w0 = 1.0
    src = {"name": "s", "type": "gaussian", "position": [-60 * c for c in d], "axis": list(d), "waist_diameter": 2 * w0,
           "waist_position": 60, "wavelength_nm": wl, "rays": 400}
    scene = _grating_scene({**g, "order": -1}, [src], [_sensor(out_dir, 40)])
    wave = summarize(scene, trace(scene), collisions="primitives")["detectors"]["det"]["wave"]
    grow = [math.sqrt(1 + (40 / (math.pi * w ** 2 / LAM)) ** 2) for w in (w0 * factor, w0)]
    assert wave["beam_diameter_mm"] == pytest.approx([2 * w0 * factor * grow[0], 2 * w0 * grow[1]], rel=1e-3)
    assert wave["m2"] == pytest.approx([1, 1], abs=5e-3)


def test_a_grating_passes_each_order_its_efficiency():
    # Order 1 takes 0.6 and order -1 (the second order, a ray of its own) 0.3 of the light; an efficiency given as an
    # edge in wavelength passes 0.8 at 500 nm and 0.4 at 700 nm.
    lines = 600.0
    up, down = ([math.sqrt(1 - s * s), s, 0.0] for s in (500e-6 * lines, -500e-6 * lines))
    g = {"type": "grating", "lines_per_mm": lines, "order": 1, "reflects": False, "efficiency": 0.6,
         "second_order": {"order": -1, "efficiency": 0.3}}
    scene = _grating_scene(g, [_toward("s", (1, 0, 0), 500.0, diameter=2, rays=40)],
                           [_sensor(up, 50, "plus", 10), _sensor(down, 50, "minus", 10)])
    res = trace(scene)
    out = summarize(scene, res, collisions="primitives")
    assert out["detectors"]["plus"]["power"] == pytest.approx(0.6)
    assert out["detectors"]["minus"]["power"] == pytest.approx(0.3)
    assert out["detectors"]["plus"]["rays"] == out["detectors"]["minus"]["rays"] == 40
    assert res.hit_power[0] == pytest.approx(1.0)
    with pytest.raises(SceneError, match="efficiency"):
        _grating_scene({**g, "efficiency": 0.8}, [_toward("s", (1, 0, 0), 500.0)])
    edge = {"type": "grating", "lines_per_mm": lines, "order": 0, "reflects": False,
            "efficiency": {"edge_nm": 600, "below": 0.8, "above": 0.4}}
    scene = _grating_scene(edge, [_toward("a", (1, 0, 0), 500.0), _toward("b", (1, 0, 0), 700.0)],
                           [_sensor((1, 0, 0), 50)])
    hits = trace(scene).detector_hits["det"]
    assert hits["power"].tolist() == pytest.approx([0.8, 0.4])


@pytest.mark.parametrize("groove_deg", [90.0, 30.0])
def test_a_grating_turned_about_its_axis_disperses_across_its_grooves(groove_deg):
    # groove_deg turns the grooves, and the direction across them, about the axis from local x toward local y: at 90
    # the order leaves upward.
    s, a = 500e-6 * 600, math.radians(groove_deg)
    res = trace(_grating_scene({"type": "grating", "lines_per_mm": 600, "order": 1, "reflects": False,
                                "groove_deg": groove_deg}, [_toward("s", (1, 0, 0), 500.0)]))
    assert _leaving(res, "s") == pytest.approx([math.sqrt(1 - s * s), s * math.cos(a), s * math.sin(a)], abs=1e-12)


@pytest.mark.parametrize("reflects", [False, True])
def test_the_path_a_grating_adds_keeps_the_diffracted_wavefront_flat(reflects):
    # Malus-Dupin: the rays of a collimated beam reach a plane square to the diffracted beam with one optical path. The
    # path m lambda x / d the grating adds makes up the tilt of the order; with the other sign it would double it
    # (here some 9 mm across the 6 mm beam).
    lines, wl, yaw = 1200.0, 633.0, 15.0
    d = _heading(yaw)
    s_out = d[1] - wl * 1e-6 * lines
    out_dir = ((-1 if reflects else 1) * math.sqrt(1 - s_out ** 2), s_out, 0.0)
    scene = _grating_scene({"type": "grating", "lines_per_mm": lines, "order": -1, "reflects": reflects},
                           [_toward("s", d, wl, diameter=6, rays=50)], [_sensor(out_dir, 100, diameter=10)])
    opl = trace(scene).detector_hits["det"]["opl"]
    assert opl.size == 50 and np.ptp(opl) < 1e-9


def _after(res, bounce=1):
    """Every segment leaving the surface met on that bounce: power, ray id and unit direction."""
    m = res.seg_bounce == bounce
    d = res.seg_end[m] - res.seg_start[m]
    return res.seg_power[m], res.seg_ray[m], d / np.linalg.norm(d, axis=1)[:, None]


FIVE_ORDERS = [{"order": 0, "efficiency": 0.2}, {"order": 1, "efficiency": 0.25}, {"order": -1, "efficiency": 0.25},
               {"order": 2, "efficiency": 0.1}, {"order": -2, "efficiency": 0.1}, {"order": 4, "efficiency": 0.05}]


@pytest.mark.parametrize("reflects", [False, True])
def test_a_grating_makes_every_listed_order_a_ray_of_its_own(reflects):
    # 600 lines/mm at 500 nm met at 10 deg: orders 0, +-1, +-2 each leave by the grating equation (sin out = sin in + m
    # lambda / d) with their own efficiency; order 4 (sin 0.17 + 1.2 > 1) does not propagate and is reported with the
    # power it would have carried. Each order's rays reach a plane square to it with one optical path (its own phase
    # m phi lambda / 2 pi: the second order once took the first's), and they sum to the light in.
    lines, wl, yaw = 600.0, 500.0, 10.0
    d = _heading(yaw)
    src = _toward("s", d, wl, diameter=4, rays=30)
    g = {"type": "grating", "lines_per_mm": lines, "reflects": reflects, "orders": FIVE_ORDERS}
    dets = []
    for m in (0, 1, -1, 2, -2):
        s = d[1] + m * wl * 1e-6 * lines
        out = ((-1 if reflects else 1) * math.sqrt(1 - s * s), s, 0.0)
        dets.append(_sensor(out, 80, f"m{m}", 8))
    scene = _grating_scene(g, [src], dets)
    res = trace(scene)
    for m, eff in ((0, 0.2), (1, 0.25), (-1, 0.25), (2, 0.1), (-2, 0.1)):
        h = res.detector_hits[f"m{m}"]
        assert h["ray"].size == 30
        assert h["power"] == pytest.approx(np.full(30, eff / 30), rel=1e-12)
        assert np.abs(h["dir"][:, 2]) == pytest.approx(np.ones(30), abs=1e-12)  # along the detector's axis
        assert np.ptp(h["opl"]) < 1e-9
    assert res.evanescent == [{"surface": 0, "order": 4.0, "wavelength_nm": wl, "rays": 30,
                               "power": pytest.approx(0.05)}]
    assert len(set(np.concatenate([res.detector_hits[f"m{m}"]["path"] for m in (0, 1, -1, 2, -2)]).tolist())) == 5


def test_each_order_of_a_grating_carries_its_own_gaussian_field():
    # A Gaussian beam (w0 = 1 mm at the grating) into orders 0, 1 and -1: each order's field is a Gaussian of M^2 1
    # (a child order with the first order's phase would leave tilted wavefronts across it), its power its efficiency,
    # and its width across the grooves w0 cos(out) / cos(in) grown over the 80 mm to the sensor.
    lines, wl = 600.0, 633.0
    d = _heading(10)
    src = {"name": "s", "type": "gaussian", "position": [-60 * c for c in d], "axis": list(d), "waist_diameter": 2.0,
           "waist_position": 60, "wavelength_nm": wl, "rays": 400}
    g = {"type": "grating", "lines_per_mm": lines, "reflects": False,
         "orders": [{"order": 0, "efficiency": 0.5}, {"order": 1, "efficiency": 0.3}, {"order": -1, "efficiency": 0.2}]}
    outs = {}
    for m in (0, 1, -1):
        s = d[1] + m * wl * 1e-6 * lines
        outs[m] = (math.sqrt(1 - s * s), s, 0.0)
    scene = _grating_scene(g, [src], [_sensor(outs[m], 80, f"m{m}", 10) for m in outs])
    dets = summarize(scene, trace(scene), collisions="primitives")["detectors"]
    for m, eff in ((0, 0.5), (1, 0.3), (-1, 0.2)):
        w = dets[f"m{m}"]["wave"]
        assert dets[f"m{m}"]["power"] == pytest.approx(eff)
        assert w["m2"] == pytest.approx([1, 1], abs=5e-3)
        w0 = outs[m][0] / d[0]
        grow = math.sqrt(1 + (80 / (math.pi * w0 ** 2 / (wl * 1e-6))) ** 2)
        assert w["beam_diameter_mm"][0] == pytest.approx(2 * w0 * grow, rel=2e-3)


def test_more_orders_respect_min_child_power_and_max_rays():
    g = {"type": "grating", "lines_per_mm": 600.0, "reflects": False, "orders": FIVE_ORDERS}
    scene = _grating_scene(g, [_toward("s", (1, 0, 0), 500.0, diameter=2, rays=20)])
    power, _, _ = _after(trace(scene))
    assert power.size == 100 and power.sum() == pytest.approx(0.9 / 20 * 20)
    power, _, _ = _after(trace(scene, min_child_power=0.15))  # the orders of 0.1 are not made
    assert power.size == 60 and power.sum() == pytest.approx(0.7)
    res = trace(scene, max_rays=50)
    assert any("max_rays=50" in n for n in res.notes)
    # the ray goes on in the first order that propagates; a list longer than eight orders is refused
    first = {**g, "orders": [{"order": 4, "efficiency": 0.3}, {"order": 1, "efficiency": 0.3},
                             {"order": 0, "efficiency": 0.3}]}
    power, _, d = _after(trace(_grating_scene(first, [_toward("s", (1, 0, 0), 500.0)])))
    assert power.tolist() == pytest.approx([0.3, 0.3]) and d[:, 1] == pytest.approx([0.3, 0.0], abs=1e-12)
    with pytest.raises(SceneError, match="1 to 8 orders"):
        _grating_scene({**g, "orders": list(range(-4, 5))}, [_toward("s", (1, 0, 0), 500.0)])
    with pytest.raises(SceneError, match="sum to 1.05"):
        _grating_scene({**g, "orders": [*FIVE_ORDERS, {"order": 3, "efficiency": 0.1}]},
                       [_toward("s", (1, 0, 0), 500.0)])
    with pytest.raises(SceneError, match="not both"):
        _grating_scene({**g, "order": 1}, [_toward("s", (1, 0, 0), 500.0)])


def _blaze_delta(tan_b, lines, wl, cos_in, cos_out, ng=None):
    """The facet's delay over one period, in waves (scalar blaze theory, thin facet of depth d tan(blaze))."""
    h = tan_b / lines
    if ng is None:
        return h * (cos_in + cos_out) / (wl * 1e-6)
    return h * (math.sqrt(ng * ng - 1 + cos_in * cos_in) - cos_out) / (wl * 1e-6)


@pytest.mark.parametrize("wl", [400.0, 500.0, 650.0])
def test_a_blazed_grating_peaks_at_its_littrow_blaze_wavelength(wl):
    # Blazed for 500 nm in Littrow (sin theta_B = lambda_B / 2d, 1200 lines/mm): order 1 met in Littrow at 500 nm takes
    # the peak, 0.9, exactly; at 400 and 650 nm (each in its own Littrow) the peak times sinc^2(1 - delta), delta = 2 d
    # tan(theta_B) cos(theta) / lambda.
    lines, blaze = 1200.0, 500.0
    tan_b = math.tan(math.asin(blaze * 1e-6 * lines / 2))
    theta = math.asin(wl * 1e-6 * lines / 2)
    g = {"type": "grating", "lines_per_mm": lines, "reflects": True, "order": 1,
         "blaze": {"wavelength_nm": blaze, "peak": 0.9}}
    power, _, d = _after(trace(_grating_scene(g, [_toward("s", _heading(180 + math.degrees(theta)), wl)])))
    assert d[0] == pytest.approx([-c for c in _heading(180 + math.degrees(theta))], abs=1e-12)  # back along the ray
    delta = _blaze_delta(tan_b, lines, wl, math.cos(theta), math.cos(theta))
    assert power[0] == pytest.approx(0.9 * np.sinc(1 - delta) ** 2, rel=1e-12)
    if wl == blaze:
        assert power[0] == pytest.approx(0.9, rel=1e-12)
    else:
        assert power[0] < 0.9 - 0.1


@pytest.mark.parametrize("reflects", [True, False])
@pytest.mark.parametrize("yaw", [5.0, -25.0])
def test_a_blazed_order_falls_off_as_the_sinc_squared_of_its_facet(reflects, yaw):
    # Off Littrow, at two incidences: order 1 (and order 2, traced alone) carries sinc^2(m - delta) with delta from the
    # actual angles of incidence and of the order: n h (cos i + cos m) / lambda on a reflection grating (facet angle
    # 12 deg), h (sqrt(n_g^2 - sin^2 i) - cos m) / lambda on a transmission one (N-BK7 teeth, blazed for 633 nm).
    lines, wl = 600.0, 550.0
    d = _heading(yaw)
    blaze = {"angle_deg": 12.0} if reflects else {"wavelength_nm": 633.0, "material": "N-BK7"}
    ng = None if reflects else float(refractive_index("N-BK7", wl / 1000))
    if reflects:
        tan_b = math.tan(math.radians(12.0))
    else:
        n633 = float(refractive_index("N-BK7", 0.633))
        tan_b = 633e-6 / (n633 - math.sqrt(1 - (633e-6 * lines) ** 2)) * lines
    for m in (1, 2):
        g = {"type": "grating", "lines_per_mm": lines, "reflects": reflects, "order": m, "blaze": blaze}
        power, _, out = _after(trace(_grating_scene(g, [_toward("s", d, wl)])))
        s = d[1] + m * wl * 1e-6 * lines
        delta = _blaze_delta(tan_b, lines, wl, d[0], math.sqrt(1 - s * s), ng)
        assert out[0][1] == pytest.approx(s, abs=1e-12)
        assert power[0] == pytest.approx(np.sinc(m - delta) ** 2, rel=1e-10)
    # the transmission grating is at its peak at normal incidence and its blaze wavelength
    if not reflects:
        g = {"type": "grating", "lines_per_mm": lines, "reflects": False, "order": 1, "blaze": blaze}
        power, _, _ = _after(trace(_grating_scene(g, [_toward("s", (1, 0, 0), 633.0)])))
        assert power[0] == pytest.approx(1.0, rel=1e-12)


def test_a_blazed_grating_never_passes_more_than_the_light_in():
    # Eight orders (-3..4) of a blazed grating at several incidences and wavelengths: what leaves sums to at most 1, and
    # to exactly 1 where the facet's shares of the orders that propagate sum above 1 (they are scaled to 1; the rest of
    # the light is absorbed where they sum below). A peak of 0.8 scales it all by 0.8.
    lines = 300.0
    for peak in (1.0, 0.8):
        g = {"type": "grating", "lines_per_mm": lines, "reflects": True, "orders": list(range(-3, 5)),
             "blaze": {"angle_deg": 6.0, "peak": peak}}
        cases = [(yaw, wl) for yaw in (180.0, 190.0, 205.0) for wl in (450.0, 700.0, 1000.0)]
        res = trace(_grating_scene(g, [_toward(f"s{i}", _heading(yaw), wl) for i, (yaw, wl) in enumerate(cases)]))
        power, ray, _ = _after(res)
        for i, (yaw, wl) in enumerate(cases):
            d = _heading(yaw)
            shares = []
            for m in range(-3, 5):
                s = d[1] + m * wl * 1e-6 * lines
                if s * s < 1:
                    shares.append(np.sinc(m - _blaze_delta(math.tan(math.radians(6.0)), lines, wl, abs(d[0]),
                                                           math.sqrt(1 - s * s))) ** 2)
            total = power[ray == i].sum()
            assert total <= peak + 1e-12
            assert total == pytest.approx(peak * min(1.0, sum(shares)), rel=1e-12)
            assert (ray == i).sum() == len(shares)


def _linear_along(d, target):
    """The linear_deg of a source travelling along d whose field lies along `target` (square to d)."""
    from optomech.scene import frame_from_axis

    x, y, _ = (np.array(v) for v in frame_from_axis(d))
    return math.degrees(math.atan2(float(y @ target), float(x @ target)))


def test_a_blazed_grating_passes_s_and_p_their_own_peak():
    # Peak 0.9 for light polarized along the grooves (world z here), 0.5 across them: order 1 at the blaze carries
    # 0.9 of s light, 0.5 of p light, their mean of unpolarized light (polarized scene or not), and 0.9 cos^2 + 0.5 sin^2
    # of light at 30 deg from the grooves; the field leaves turned toward the stronger, s.
    lines, blaze = 1200.0, 500.0
    theta = math.degrees(math.asin(blaze * 1e-6 * lines / 2))
    d = _heading(180 + theta)
    g = {"type": "grating", "lines_per_mm": lines, "reflects": True, "order": 1,
         "blaze": {"wavelength_nm": blaze, "peak": {"s": 0.9, "p": 0.5}}}
    groove, across = np.array([0.0, 0.0, 1.0]), np.cross(d, [0.0, 0.0, 1.0])
    a_s = _linear_along(d, groove)
    a_p = _linear_along(d, across)
    for pol, expected in (({"linear_deg": a_s}, 0.9), ({"linear_deg": a_p}, 0.5), ("unpolarized", 0.7), (None, 0.7),
                          ({"linear_deg": a_s + 30}, 0.9 * 0.75 + 0.5 * 0.25)):
        src = _toward("s", d, blaze, **({} if pol is None else {"polarization": pol}))
        res = trace(_grating_scene(g, [src]))
        power, _, _ = _after(res)
        assert power.sum() == pytest.approx(expected, rel=1e-12)
    d = _heading(170 + theta)  # off Littrow, so that a sensor on the order does not shade the light coming in
    s = d[1] + blaze * 1e-6 * lines
    sensor = _sensor((math.sqrt(1 - s * s), s, 0.0), 30)
    a_s = _linear_along(d, groove)
    res = trace(_grating_scene(g, [_toward("s", d, blaze, polarization={"linear_deg": a_s + 45})], [sensor]))
    jones = res.detector_hits["det"]["jones"][0]
    ex, ey = abs(jones[0]) ** 2, abs(jones[1]) ** 2
    assert max(ex, ey) / min(ex, ey) == pytest.approx(0.9 / 0.5, rel=1e-9)


def test_a_catalog_grating_brings_its_blaze(monkeypatch):
    # A record's optical.blaze (in place of its efficiency) is the part's: the scene picks the orders, not the blaze.
    from optomech.parts import catalog

    record = {"part_number": "TEST-BLZ", "vendor": "Generic", "kind": "grating",
              "optical": {"lines_per_mm": 1200, "reflects": True, "blaze": {"wavelength_nm": 500, "peak": 0.8}},
              "mechanical": {"diameter": 25.4, "thickness": 6.0}, "source": {}}
    monkeypatch.setattr(catalog, "load_part", lambda pn, kind=None: record)
    theta = math.degrees(math.asin(500e-6 * 1200 / 2))
    src = [_toward("s", _heading(180 + theta), 500.0)]
    scene = scene_from_dict({"sources": src, "elements": [{"name": "G", "part": "TEST-BLZ", "position": [0, 0, 0],
                                                            "yaw_deg": 0, "orders": [1, 0]}]})
    power, _, _ = _after(trace(scene))
    tan_b = math.tan(math.radians(theta))
    zero = np.sinc(-_blaze_delta(tan_b, 1200, 500, math.cos(math.radians(theta)), math.cos(math.radians(theta)))) ** 2
    # in Littrow at its blaze wavelength delta is 1: order 1 takes the peak, order 0 (sinc^2(-1)) nothing
    assert power.tolist() == pytest.approx([0.8 / (1 + zero), 0.8 * zero / (1 + zero)], abs=1e-12)
    assert power[0] == pytest.approx(0.8, rel=1e-12)
    with pytest.raises(SceneError, match="cannot be overridden"):
        scene_from_dict({"sources": src, "elements": [{"name": "G", "part": "TEST-BLZ", "position": [0, 0, 0],
                                                       "yaw_deg": 0, "order": 1, "blaze": {"angle_deg": 3}}]})


def test_each_order_carries_the_field_in_a_polarized_scene():
    # Light polarized along the grooves (world z) into orders 0, 1 and -1 of a transmission grating in the table plane:
    # each order keeps its efficiency and leaves polarized along the grooves still (turned with the ray about z).
    d = _heading(10)
    g = {"type": "grating", "lines_per_mm": 600, "reflects": False,
         "orders": [{"order": 0, "efficiency": 0.5}, {"order": 1, "efficiency": 0.3}, {"order": -1, "efficiency": 0.2}]}
    src = _toward("s", d, 633.0, polarization={"linear_deg": _linear_along(d, np.array([0.0, 0.0, 1.0]))})
    dets = []
    for m in (0, 1, -1):
        s = d[1] + m * 633e-6 * 600
        dets.append(_sensor((math.sqrt(1 - s * s), s, 0.0), 50, f"m{m}", 8))
    res = trace(_grating_scene(g, [src], dets))
    for m, eff in ((0, 0.5), (1, 0.3), (-1, 0.2)):
        h = res.detector_hits[f"m{m}"]
        assert h["power"].sum() == pytest.approx(eff, rel=1e-12)
        jones = h["jones"][0]
        assert abs(jones[0]) == pytest.approx(0, abs=1e-12) and abs(jones[1]) == pytest.approx(1, rel=1e-12)


def test_blaze_is_checked():
    src = [_toward("s", (1, 0, 0), 500.0)]
    g = {"type": "grating", "lines_per_mm": 600, "reflects": False, "order": 1}
    for blaze, words in (({"wavelength_nm": 500}, "material"), ({"angle_deg": 10, "wavelength_nm": 500}, "angle_deg"),
                         ({"angle_deg": 10, "material": "N-BK7", "peak": 1.2}, "peak"),
                         ({"angle_deg": 10, "material": "unobtainium"}, "unobtainium")):
        with pytest.raises(SceneError, match=words):
            _grating_scene({**g, "blaze": blaze}, src)
    with pytest.raises(SceneError, match="drop 'efficiency'"):
        _grating_scene({**g, "efficiency": 0.5, "blaze": {"angle_deg": 5, "material": "N-BK7"}}, src)
    with pytest.raises(SceneError, match="material"):
        _grating_scene({**g, "reflects": True, "blaze": {"angle_deg": 5, "material": "N-BK7"}}, src)
    with pytest.raises(SceneError, match="Littrow"):
        _grating_scene({**g, "lines_per_mm": 2400, "reflects": True, "blaze": {"wavelength_nm": 900}}, src)
