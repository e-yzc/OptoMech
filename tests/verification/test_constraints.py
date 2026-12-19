"""Physical laws the engine must obey, each checked against a closed form computed here from scratch
(vector reflection and refraction, exact sphere geometry, energy bookkeeping, symmetry). No optiland needed."""

import math

import engine as E
import numpy as np
import pytest

RNG = np.random.default_rng(20261203)


# --- reflection -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", range(8))
def test_law_of_reflection_for_any_mirror_orientation(k, record):
    """A flat mirror at a random 3D orientation: the ray leaves along d - 2 (d.n) n, from the hit point."""
    yaw, pitch = RNG.uniform(100, 260), RNG.uniform(-35, 35)
    n = E.rotation(yaw, pitch) @ np.array([1.0, 0, 0])
    d = np.array([1.0, 0, 0])
    m = np.array([100.0, 0, 0])
    out = E.reflect(d, n)
    det_pos = m + 60 * out
    scene, res, _ = E.run([E.ray("r", [0, 0.3, -0.2], d)],
                          [{"name": "M", "type": "mirror", "position": list(m), "axis": list(n), "diameter": 25},
                           E.detector(0, 50, position=list(det_pos), axis=list(out))], report=False)
    hit = E.rays_at(scene, res, "det")["r"]
    p0 = np.array([0, 0.3, -0.2])
    t = ((m - p0) @ n) / (d @ n)
    q = p0 + t * d
    s = ((det_pos - q) @ out)
    record(f"mirror yaw {yaw:.1f} pitch {pitch:.1f}: reflected direction", hit["dir"], out, 1e-12)
    record(f"mirror yaw {yaw:.1f} pitch {pitch:.1f}: landing point (mm)", hit["pos"], q + s * out, 1e-9)
    record(f"mirror yaw {yaw:.1f} pitch {pitch:.1f}: optical path (mm)", hit["opl"], t + s, 1e-9)


@pytest.mark.parametrize("R", [100.0, 250.0])
def test_concave_mirror_rays_follow_exact_sphere_geometry(R, record):
    """Parallel rays at height h meet a concave sphere at C + R (cos a, sin a), sin a = h/R, and reflect about
    the radius there: the exact spherical aberration, not just f = R/2."""
    M = 300.0
    C = np.array([M - R, 0, 0])
    # Rays at |h| >= 5 pass outside the 4 mm detector on their way to the mirror (a detector also takes light
    # that reaches it from behind) and land within 1 mm of the axis on their way back.
    hs = [s * h for s in (-1, 1) for h in np.linspace(5, 0.35 * R / 2, 4)]
    plane = M - R / 2
    rays = [E.ray(f"r{i}", [0, h, 0], [1, 0, 0]) for i, h in enumerate(hs)]
    scene, res, _ = E.run(rays, [{"name": "M", "type": "mirror", "radius": R, "position": [M, 0, 0], "axis": [-1, 0, 0],
                                  "diameter": 0.8 * R},
                                 E.detector(0, 4, position=[plane, 0, 0], axis=[-1, 0, 0])], report=False)
    hits = E.rays_at(scene, res, "det")
    want_pos, want_opl = [], []
    for h in hs:
        P = C + np.array([math.sqrt(R * R - h * h), h, 0])
        out = E.reflect([1, 0, 0], P - C)
        s = (plane - P[0]) / out[0]
        want_pos.append(P + s * out)
        want_opl.append(P[0] + s)
    record(f"concave R={R}: landing points in the paraxial focal plane (mm)",
           [hits[r["name"]]["pos"] for r in rays], want_pos, 1e-9)
    record(f"concave R={R}: optical paths (mm)", [hits[r["name"]]["opl"] for r in rays], want_opl, 1e-9)


# --- refraction -------------------------------------------------------------------------------------------

R_SPH, N_GLASS = 10.0, 1.5


def _hemisphere(x=20.0):
    """Flat face first, then a sphere of radius 10: a ray at height h meets it at sin(i) = h / R."""
    return E.lens("L", x, math.inf, -R_SPH, 8.0, N_GLASS, diameter=19.0)


def test_snell_law_at_a_curved_exit_face(record):
    x, t = 20.0, 8.0
    C = np.array([x + t / 2 - R_SPH, 0, 0])
    hs = [0.5, 2.0, 4.0, 5.5, 6.3, 6.6]  # up to just below the critical height R / n = 6.667
    rays = [E.ray(f"r{i}", [0, h, 0], [1, 0, 0]) for i, h in enumerate(hs)]
    scene, res, _ = E.run(rays, [_hemisphere(x), E.detector(60, 400)], report=False)
    hits = E.rays_at(scene, res, "det")
    want_dir, want_pos = [], []
    for h in hs:
        P = C + np.array([math.sqrt(R_SPH ** 2 - h * h), h, 0])
        out = E.refract([1, 0, 0], P - C, N_GLASS, 1.0)
        want_dir.append(out)
        want_pos.append(P + (60 - P[0]) / out[0] * out)
    record("hemisphere: exit directions from vector Snell's law", [hits[r["name"]]["dir"] for r in rays],
           want_dir, 1e-12)
    record("hemisphere: landing points (mm)", [hits[r["name"]]["pos"] for r in rays], want_pos, 1e-9)
    assert res.total_internal_reflections == 0


def test_total_internal_reflection_starts_at_the_critical_angle(record):
    """Rays above h = R / n meet the sphere beyond the critical angle asin(1/n) and are reflected inside."""
    crit = R_SPH / N_GLASS
    above = [crit + 0.01, crit + 0.5, 8.0, 9.0]
    rays = [E.ray(f"r{i}", [0, h, 0], [1, 0, 0]) for i, h in enumerate(above)]
    _, res, _ = E.run(rays, [_hemisphere(), E.detector(60, 400)], report=False)
    first_tir = min(res.total_internal_reflections, len(above))
    record("hemisphere: rays above the critical height that reflect internally", first_tir, len(above), 0)
    rays = [E.ray("b", [0, crit - 0.01, 0], [1, 0, 0])]
    _, res, _ = E.run(rays, [_hemisphere(), E.detector(60, 400)], report=False)
    record("hemisphere: TIR for a ray just below the critical height", res.total_internal_reflections, 0, 0)


@pytest.mark.parametrize("yaw, pitch, n", [(25.0, 0.0, 1.5), (20.0, 15.0, 1.5168), (-40.0, 30.0, 1.8)])
def test_tilted_plate_in_3d_shifts_the_ray_and_keeps_its_direction(yaw, pitch, n, record):
    t, X = 6.0, 50.0
    axis = E.rotation(yaw, pitch) @ np.array([1.0, 0, 0])
    d = np.array([1.0, 0, 0])
    p0 = np.array([0.0, 0.4, 0.3])
    plate = {"name": "W", "type": "lens", "position": [X, 0, 0], "axis": list(axis), "r1": math.inf,
             "r2": math.inf, "thickness": t, "diameter": 40, "material": n}
    scene, res, _ = E.run([E.ray("r", p0, d)], [plate, E.detector(100, 60)], report=False)
    hit = E.rays_at(scene, res, "det")["r"]
    c = np.array([X, 0, 0])
    f1, f2 = c - t / 2 * axis, c + t / 2 * axis
    a = ((f1 - p0) @ axis) / (d @ axis)
    q1 = p0 + a * d
    inside = E.refract(d, axis, 1.0, n)
    b = ((f2 - q1) @ axis) / (inside @ axis)
    q2 = q1 + b * inside
    out = E.refract(inside, axis, n, 1.0)
    s = (100 - q2[0]) / out[0]
    record(f"plate yaw {yaw} pitch {pitch} n {n}: exit direction", hit["dir"], d, 1e-12)
    record(f"plate yaw {yaw} pitch {pitch} n {n}: landing point (mm)", hit["pos"], q2 + s * out, 1e-9)
    record(f"plate yaw {yaw} pitch {pitch} n {n}: optical path (mm)", hit["opl"], a + n * b + s, 1e-9)
    theta = math.acos(abs(axis @ d))
    shift = t * math.sin(theta) * (1 - math.cos(theta) / math.sqrt(n * n - math.sin(theta) ** 2))
    record(f"plate yaw {yaw} pitch {pitch} n {n}: lateral shift (mm)",
           np.linalg.norm((hit["pos"] - p0)[1:]), shift, 1e-9, "textbook plate formula")


@pytest.mark.parametrize("t, n", [(5.0, 1.5), (10.0, 1.7)])
def test_plate_in_a_converging_beam_moves_the_focus_by_t_times_1_minus_1_over_n(t, n, record):
    lensd = {"name": "O", "type": "ideal_lens", "focal_length": 100, "diameter": 20, "position": [0, 0, 0],
             "axis": [1, 0, 0]}
    plate = {"name": "W", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
             "r2": math.inf, "thickness": t, "diameter": 30, "material": n}
    src = E.beam(0.05, 200, position=(-10, 0, 0))
    focus = []
    for els in ([lensd], [lensd, plate]):
        _, _, rep = E.run([src], [*els, E.detector(103)])
        focus.append(103 + rep["detectors"]["det"]["best_focus_shift_mm"])
    record(f"plate t={t} n={n}: paraxial focal shift (mm)", focus[1] - focus[0], t * (1 - 1 / n), 2e-5)


# --- energy -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("R, T", [(0.5, 0.5), (0.1, 0.9), (0.92, 0.08), (0.4, 0.45)])
def test_beamsplitter_sends_R_and_T_of_the_power(R, T, record):
    _, _, rep = E.run([E.beam(2, 500)], [
        {"name": "BS", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25,
         "reflectance": R, "transmittance": T},
        E.detector(100, 30, name="t"), E.detector(0, 30, name="r", position=[50, 50, 0], axis=[0, 1, 0])])
    d = rep["detectors"]
    record(f"splitter R={R} T={T}: reflected, transmitted power", [d["r"]["power"], d["t"]["power"]], [R, T], 1e-9)


def test_reflectances_multiply_along_a_path(record):
    rs = [0.9, 0.8, 0.95]
    els = [{"name": "M1", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25, "reflectance": rs[0]},
           {"name": "M2", "type": "mirror", "position": [50, 50, 0], "yaw_deg": -45, "diameter": 25, "reflectance": rs[1]},
           {"name": "M3", "type": "mirror", "position": [100, 50, 0], "yaw_deg": -135, "diameter": 25,
            "reflectance": rs[2]},
           E.detector(0, 30, position=[100, 0, 0], axis=[0, -1, 0])]
    _, _, rep = E.run([E.beam(2, 300)], els)
    record("three mirrors: delivered power", rep["detectors"]["det"]["power"], math.prod(rs), 1e-9)


def test_lossless_system_delivers_all_launched_power(record):
    # lenses with a perfect anti-reflection coating (bare faces lose their Fresnel reflection)
    els = [E.lens("L1", 30, 50, -50, 5, ar_reflectance=0.0), {"name": "BS", "type": "beamsplitter",
                                                              "position": [80, 0, 0], "yaw_deg": 135, "diameter": 25},
           E.lens("L2", 130, -60, 60, 3, ar_reflectance=0.0), E.detector(180, 100, name="a"),
           E.detector(0, 100, name="b", position=[80, 60, 0], axis=[0, 1, 0])]
    _, _, rep = E.run([{**E.beam(8, 3000), "power": 2.5}], els)
    d = rep["detectors"]
    record("lens + splitter: power on both detectors (W)", d["a"]["power"] + d["b"]["power"], 2.5, 1e-9)


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.8])
def test_round_obscuration_takes_its_area_fraction_of_a_uniform_beam(ratio, record):
    D = 10.0
    _, _, rep = E.run([E.beam(D, 20000)], [
        {"name": "stop", "type": "block", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": ratio * D},
        E.detector(100, 30)])
    record(f"central block {ratio} D: transmitted fraction", rep["detectors"]["det"]["power"], 1 - ratio ** 2, 5e-4,
           "area ratio")


@pytest.mark.parametrize("ratio", [0.4, 0.7])
def test_small_fold_mirror_reflects_the_area_of_its_projection(ratio, record):
    """A round mirror of diameter a at 45 deg presents an ellipse a x a cos 45 to the beam."""
    D = 10.0
    _, _, rep = E.run([E.beam(D, 20000)], [
        {"name": "M", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "diameter": ratio * D},
        E.detector(0, 40, position=[50, 50, 0], axis=[0, 1, 0])])
    record(f"45 deg mirror {ratio} D: reflected fraction", rep["detectors"]["det"]["power"],
           ratio ** 2 * math.cos(math.pi / 4), 5e-4, "projected area ratio")


# --- symmetry ---------------------------------------------------------------------------------------------

def test_rays_retrace_their_path_backwards(record):
    """Reversibility: from where a ray ends, sent back the other way, it returns to its start with the same path."""
    els = [E.lens("L1", 20, 50, -50, 5), E.lens("L2", 40, 30, 60, 4, "N-SF11")]
    starts = [(np.array([0.0, RNG.uniform(-5, 5), RNG.uniform(-5, 5)]),
               np.array([1.0, RNG.uniform(-0.05, 0.05), RNG.uniform(-0.05, 0.05)])) for _ in range(12)]
    fwd = [E.ray(f"r{i}", p, d) for i, (p, d) in enumerate(starts)]
    scene, res, _ = E.run(fwd, [*els, E.detector(90, 200)], report=False)
    ends = E.rays_at(scene, res, "det")
    back = [E.ray(f"r{i}", ends[f"r{i}"]["pos"], -ends[f"r{i}"]["dir"]) for i in range(len(starts))]
    scene, res, _ = E.run(back, [*els, E.detector(0, 200, axis=[-1, 0, 0])], report=False)
    home = E.rays_at(scene, res, "det")
    record("reversed rays: return point (mm)", [home[f"r{i}"]["pos"] for i in range(len(starts))],
           [p for p, _ in starts], 1e-9)
    record("reversed rays: optical path (mm)", [home[f"r{i}"]["opl"] for i in range(len(starts))],
           [ends[f"r{i}"]["opl"] for i in range(len(starts))], 1e-9)


def _bench(Rm: np.ndarray, shift: np.ndarray):
    """A lens, a fold mirror, a second lens and a detector, moved rigidly by rotation Rm and shift."""
    move = lambda p: list(Rm @ np.asarray(p, float) + shift)  # noqa: E731
    turn = lambda a: list(Rm @ np.asarray(a, float))  # noqa: E731
    src = {**E.beam(6, 1500, 633), "position": move([0, 0, 0]), "axis": turn([1, 0, 0])}
    n_m = np.array([-1.0, 1.0, 0]) / math.sqrt(2)
    els = [{**E.lens("L1", 30, 50, -50, 5), "position": move([30, 0, 0]), "axis": turn([1, 0, 0])},
           {"name": "M", "type": "mirror", "position": move([80, 0, 0]), "axis": turn(n_m), "diameter": 25},
           {**E.lens("L2", 0, 40, math.inf, 4, "N-SF11"), "position": move([80, 30, 0]), "axis": turn([0, 1, 0])},
           {**E.detector(0, 50), "position": move([80, 60, 0]), "axis": turn([0, 1, 0])}]
    return [src], els


def test_results_do_not_depend_on_where_or_how_the_bench_is_placed(record):
    keys = ["power", "rms_radius_mm", "divergence_rms_mrad", "wavefront_rms_waves", "mean_opl_mm",
            "best_focus_shift_mm", "rms_radius_at_best_focus_mm"]
    _, _, base = E.run(*_bench(np.eye(3), np.zeros(3)))
    want = [base["detectors"]["det"][k] for k in keys]
    for yaw, pitch, shift in [(37.0, 0.0, [12, -40, 75]), (-120.0, 23.0, [0, 0, 300]), (200.0, -61.0, [-5, 7, 9])]:
        _, _, rep = E.run(*_bench(E.rotation(yaw, pitch), np.array(shift, float)))
        record(f"bench turned yaw {yaw} pitch {pitch}, moved {shift}: {', '.join(keys)}",
               [rep["detectors"]["det"][k] for k in keys], want, 2e-6, "same bench unmoved")


# --- invariants -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("f1, f2", [(50.0, 150.0), (100.0, 40.0)])
def test_keplerian_telescope_conserves_the_lagrange_invariant(f1, f2, record):
    """Two ideal lenses f1 + f2 apart: the beam grows by M = f2/f1 and the field slope shrinks by -1/M, so
    beam size x slope (the Lagrange invariant, etendue in 1D) is unchanged."""
    slope = 0.02
    src = {**E.beam(4, 3000), "axis": [1, slope, 0], "position": [-50, -50 * slope, 0]}
    els = [{"name": "O1", "type": "ideal_lens", "focal_length": f1, "diameter": 40, "position": [0, 0, 0],
            "axis": [1, 0, 0]},
           {"name": "O2", "type": "ideal_lens", "focal_length": f2, "diameter": 60, "position": [f1 + f2, 0, 0],
            "axis": [1, 0, 0]},
           E.detector(f1 + f2 + 1, 200, name="out"), ]
    _, _, rep = E.run([src], els)
    out = rep["detectors"]["out"]
    record(f"telescope {f1}/{f2}: output slope (mrad, local x = world y)", out["tilt_mrad"][0],
           -1e3 * slope * f1 / f2, 1e-6)
    _, _, rep_in = E.run([src], [E.detector(-0.01, 200, name="out")])
    record(f"telescope {f1}/{f2}: beam radius ratio", out["rms_radius_mm"] / rep_in["detectors"]["out"]["rms_radius_mm"],
           f2 / f1, 1e-5)
    record(f"telescope {f1}/{f2}: output collimated (divergence mrad)", out["divergence_rms_mrad"], 0.0, 1e-6)
