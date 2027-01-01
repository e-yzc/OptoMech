"""Lenses: catalog focal lengths, the ideal lens, aspheres and their root search, per-source detectors, scene errors."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, _asphere_at_origin, culled_surface_rays, det, ideal, run

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.parts.audit import bfl_tolerance_mm
from optomech.parts.catalog import list_parts


def test_point_source_is_collimated_by_lens_at_its_focus():
    r, t, n = 50.0, 4.0, 1.5
    # Plano-convex, flat side toward the source: front focal distance from the flat vertex is f - t/n.
    ffl = r / (n - 1)
    src = {"name": "src", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0],
           "half_angle_deg": 0.01, "wavelength_nm": 633, "rays": 50}
    x_flat = ffl - t / n
    out = run([
        {"name": "L", "type": "lens", "position": [x_flat + t / 2, 0, 0], "axis": [1, 0, 0], "r1": math.inf, "r2": -r,
         "thickness": t, "diameter": 25, "material": n},
        det(300),
    ], source=src)
    assert out["detectors"]["det"]["divergence_rms_mrad"] == pytest.approx(0, abs=1e-5)


# How far the computed back focal length may sit from the quoted one, in mm (1% with a 0.06 mm floor). The vendor
# rounds: these singlets' radii are quoted to 0.1 mm; AC254-100-A's table rounds a paraxial 97.16 mm to 97.1; the
# AC254-030-A table's 22.9 mm is best focus over the full aperture, 0.67 mm past the paraxial 22.23 mm; LA4545's
# table goes with its printed 10.7 mm centre thickness, where the vendor's body and Zemax entry have 10.64 mm.
_BFL_TOLERANCE_MM = {
    "AC254-030-A": 0.7,
    "AC254-100-A": 0.1,
    "LA4545": 0.1,
    "LA1540": 0.1,  # V21 rounds both radius and thickness to 0.1 mm.
    **{f"{family}{variant}": 0.15
       for family in ("LA1027", "LA1134", "LA1433", "LA1484", "LA1951", "LC1120", "LC1582", "LC1715")
       for variant in ("", "-A", "-B", "-C")},
    **{f"LA1708{variant}": 0.15 for variant in ("", "-A", "-C")},
}


@pytest.mark.parametrize("part", [p for p in list_parts() if p["kind"] == "lens" and "nominal" in p],
                         ids=lambda p: p["part_number"])
def test_catalog_lens_matches_vendor_focal_length(part):
    o = part["optical"]
    t = o["thickness"] if "thickness" in o else sum(o["thicknesses"])  # a cemented lens: vertex to vertex
    src = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
           "diameter": 0.02, "wavelength_nm": part["nominal"]["wavelength_nm"], "rays": 50}
    scene = scene_from_dict({"sources": [src], "elements": [
        {"name": "L", "part": part["part_number"], "position": [20, 0, 0], "axis": [1, 0, 0]}, det(60)]})
    out = summarize(scene, trace(scene))
    bfl = 60 + out["detectors"]["det"]["best_focus_shift_mm"] - (20 + t / 2)
    # Compare at the design wavelength using the precision of the published prescription.
    target = part["nominal"]["bfl"]
    tolerance = max(bfl_tolerance_mm(target), _BFL_TOLERANCE_MM.get(part["part_number"], 0.))
    assert bfl == pytest.approx(target, abs=tolerance)


def test_ideal_lens_focuses_a_wide_beam_to_a_point():
    f = 3.0
    out = run([ideal(10, f), det(10 + f, diameter=1)], source={**CHIEF_ONLY, "diameter": 4.9, "rays": 400})
    d = out["detectors"]["det"]
    assert d["power"] == pytest.approx(1.0)
    assert d["rms_radius_mm"] == pytest.approx(0, abs=1e-12)
    assert d["max_radius_mm"] == pytest.approx(0, abs=1e-12)


def test_ideal_lens_puts_a_field_angle_at_f_tan_angle():
    f, angle = 3.0, math.radians(2.0)
    src = {**CHIEF_ONLY, "axis": [math.cos(angle), math.sin(angle), 0], "diameter": 2, "rays": 200}
    d = run([ideal(10, f), det(10 + f, diameter=2)], source=src)["detectors"]["det"]
    assert abs(d["centroid_mm"][0]) == pytest.approx(f * math.tan(angle), abs=1e-6)  # the report rounds to 1 nm
    assert d["rms_radius_mm"] == pytest.approx(0, abs=1e-12)


def test_ideal_lens_collimates_light_coming_back_from_its_focus():
    f = 3.0
    src = {"name": "src", "type": "point", "position": [10 + f, 0, 0], "axis": [-1, 0, 0], "half_angle_deg": 35,
           "wavelength_nm": 780, "rays": 300}
    d = run([ideal(10, f), det(0, axis=(-1, 0, 0))], source=src)["detectors"]["det"]
    assert d["power"] == pytest.approx(1.0)
    assert d["divergence_rms_mrad"] == pytest.approx(0, abs=1e-9)


def test_ideal_lens_housing_stops_what_overfills_its_aperture():
    # Sunflower rays fill the 10 mm beam evenly by index: ray i sits at radius 5 sqrt(i / (n - 1)).
    n = 401
    out = run([{**ideal(10, 3.0), "housing_diameter": 20}, det(13, diameter=1)],
              source={**CHIEF_ONLY, "diameter": 10, "rays": n})
    inside = (n - 1) // 4 + 1  # radius <= 2.5 mm
    assert out["detectors"]["det"]["rays"] == inside
    assert out["elements"]["O"]["rays_stopped_by_housing"] == n - inside
    assert out["elements"]["O"]["rays_hit"] == inside
    assert any("housing of 'O'" in d for d in out["diagnostics"])


@pytest.mark.parametrize("spec", [
    {"r1": math.inf, "r2": math.inf, "asphere1": [2e-4]},
    {"r1": math.inf, "r2": math.inf, "asphere2": [-2e-4], "flip": True},  # the same lens, turned around
], ids=["as-given", "flipped"])
def test_aspheric_term_refracts_at_its_local_slope(spec):
    h, a4, t, n, x0, x_det = 5.0, 2e-4, 4.0, 1.5, 20.0, 100.0
    src = {**CHIEF_ONLY, "position": [0, h, 0]}
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, **spec}
    d = run([lens, det(x_det, diameter=40)], source=src)["detectors"]["det"]
    # Closed form: the face is x = x0 - t/2 + a4 r^4; its normal leans by the slope 4 a4 r^3.
    x1 = x0 - t / 2 + a4 * h ** 4
    slope = 4 * a4 * h ** 3
    normal = (-1 / math.hypot(1, slope), slope / math.hypot(1, slope))  # (x, y), facing the incoming ray
    cos_i = -normal[0]
    sin_t2 = (1 - cos_i ** 2) / n ** 2
    inside = tuple((1 / n) * di + ((1 / n) * cos_i - math.sqrt(1 - sin_t2)) * ni for di, ni in zip((1, 0), normal))
    x2 = x0 + t / 2
    y2 = h + (x2 - x1) * inside[1] / inside[0]
    sin_out = n * inside[1] / math.hypot(*inside)
    y_det = y2 + (x_det - x2) * sin_out / math.sqrt(1 - sin_out ** 2)
    assert d["centroid_mm"][0] == pytest.approx(y_det, abs=1e-6)  # the report rounds to 1 nm


@pytest.mark.parametrize("flip", [False, True])
def test_hyperbolic_face_focuses_without_spherical_aberration(flip):
    # Collimated light inside glass leaving through a hyperboloid with conic -n^2 meets at R / (n - 1).
    r, n, t, x0 = 25.0, 1.5, 6.0, 20.0
    face = {"r1": r, "conic1": -n * n, "r2": math.inf, "flip": True} if flip else {"r1": math.inf, "r2": -r, "conic2": -n * n}
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, **face}
    src = {**CHIEF_ONLY, "diameter": 16, "rays": 500}
    d = run([lens, det(x0 + t / 2 + r / (n - 1))], source=src)["detectors"]["det"]
    assert d["rms_radius_mm"] == pytest.approx(0, abs=1e-9)
    spherical = run([{**lens, "conic1": 0.0, "conic2": 0.0}, det(x0 + t / 2 + r / (n - 1))], source=src)
    assert spherical["detectors"]["det"]["rms_radius_mm"] > 0.05



def test_detector_reports_each_source_on_its_own():
    a = {**CHIEF_ONLY, "name": "a", "position": [0, 2, 0], "power": 1.0}
    b = {**CHIEF_ONLY, "name": "b", "position": [0, -3, 0], "power": 0.5, "rays": 7, "diameter": 1e-6}
    scene = scene_from_dict({"sources": [a, b], "elements": [det(100)]})
    d = summarize(scene, trace(scene))["detectors"]["det"]
    assert d["power"] == pytest.approx(1.5)
    assert d["by_source"]["a"]["power"] == pytest.approx(1.0)
    assert d["by_source"]["b"]["rays"] == 7
    assert abs(d["by_source"]["a"]["centroid_mm"][0]) == pytest.approx(2.0)
    assert abs(d["by_source"]["b"]["centroid_mm"][0]) == pytest.approx(3.0)


def test_cube_splits_light_entering_anywhere_on_its_face():
    # 10 mm off centre in the table plane: inside the 25.4 mm face, but outside a 25.4 mm disc seen at 45 deg
    # (its projected half width is 12.7 cos 45 = 9.0 mm).
    src = {**CHIEF_ONLY, "position": [0, 10, 0], "diameter": 1e-6}
    out = run([{"name": "BS", "part": "BS014", "position": [100, 0, 0], "yaw_deg": 45},
               det(200, 10, name="T", diameter=5), det(90, -100, axis=(0, -1, 0), name="R", diameter=30)], source=src)
    assert out["detectors"]["T"]["power"] == pytest.approx(0.47)
    assert out["detectors"]["R"]["power"] == pytest.approx(0.47)



def test_missed_element_is_reported_with_distance():
    out = run([{"name": "M", "type": "mirror", "position": [100, 30, 0], "yaw_deg": 135, "diameter": 25.4}, det(200)])
    assert any("'M' is not hit" in d and "30.00 mm" in d for d in out["diagnostics"])


def test_clipping_is_reported():
    src = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
           "diameter": 20, "wavelength_nm": 633, "rays": 400}
    out = run([{"name": "M", "type": "mirror", "position": [50, 0, 0], "axis": [-1, 0, 0], "diameter": 12.7}], source=src)
    assert out["elements"]["M"]["rays_clipped"] > 0
    assert any("pass outside" in d for d in out["diagnostics"])


@pytest.mark.parametrize("bad, text", [
    ({"name": "L", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "r1": 50, "r2": -50, "thickness": 5,
      "diameter": 25, "material": "N-BK7", "focal": 3}, "unknown key"),
    ({"name": "L", "part": "NOPE", "position": [0, 0, 0], "axis": [1, 0, 0]}, "unknown part"),
    ({"name": "L", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "r1": 20, "r2": -20, "thickness": 1,
      "diameter": 25, "material": "N-BK7"}, "edge thickness"),
    ({"name": "M", "type": "mirror", "position": [0, 0, 0], "diameter": 25}, "orientation"),
])
def test_scene_errors_say_what_to_fix(bad, text):
    with pytest.raises(SceneError, match=text):
        run([bad])


def test_collimated_beam_reports_no_focus_shift():
    src = {**CHIEF_ONLY, "diameter": 5, "rays": 100}
    d = run([det(100)], source=src)["detectors"]["det"]
    assert d["collimated"] is True and d["best_focus_shift_mm"] is None
    focused = run([{"name": "L", "part": "LA1509", "position": [20, 0, 0], "axis": [1, 0, 0]}, det(60)], source=src)
    assert focused["detectors"]["det"]["collimated"] is False


def test_asphere_search_skips_only_rays_that_cannot_meet_it():
    """The asphere search first culls the rays that cannot meet the surface (kernels._asphere_span): those that miss
    its bounding sphere, and those that stay above (or below) its sag bound along their way through it, such as the
    rays leaving the lens behind it. Exact: no ray it culls crosses the surface within twice its aperture (where a
    near miss is reported), found by sampling z - sag(r) densely along each ray; and some rays are culled."""

    from optomech.engine import kernels as K

    asph = (1.842989761529e-6, -3.817225154451e-9, -2.434545726277e-11, 3.173049559587e-14,
            -3.700237030871e-15, 6.510782069663e-17, -4.960414659811e-19)  # AL1225-B
    c, conic, radius = 1 / 12.780, -0.6, 6.25
    _, (sf, si, sa, sp) = _asphere_at_origin(c, conic, asph, radius)
    t = np.linspace(1e-9, 60, 200001)
    culled, met = culled_surface_rays((sf, si, sa, sp), 400)
    for p, d in culled:
        h = p + t[:, None] * d[None]
        u = h[:, 0] ** 2 + h[:, 1] ** 2
        arg = 1 - (1 + conic) * c * c * u
        ok = (arg > 0) & (u <= (2 * radius) ** 2)
        sag = c * u / (1 + np.sqrt(np.clip(arg, 0, None))) + sum(a * u ** (i + 2) for i, a in enumerate(asph))
        f = (h[:, 2] - sag)[ok]
        assert not (f[:-1] * f[1:] <= 0).any(), f"a culled ray from {p} along {d} crosses the surface"
        assert K._surface(0, *p, *d, 1e-9, sf, si, sa, sp) == (math.inf, math.inf)
    assert len(culled) > 100 and met > 10


def test_asphere_bracket_finds_the_root_newton_finds():
    # A strongly aspheric face met by steep rays. Where Newton's method does not converge, the root is bracketed
    # (kernels._asphere_bracket): on its own the bracket must find the same first crossing as Newton does when it
    # converges.

    from optomech.engine import kernels as K

    _, (sf, si, sa, sp) = _asphere_at_origin(1 / 30, -0.6, (-4e-5, 3e-8), 10.0)
    rng = np.random.default_rng(1)
    found = 0
    for _ in range(50):
        p = np.array([*rng.uniform(-8, 8, 2), -5.0])
        d = np.array([*rng.uniform(-0.3, 0.3, 2), 1.0])
        d /= np.linalg.norm(d)
        ta, tb = K._asphere_span(0, *p, *d, 1e-9, sf, si, sa)
        bracket = K._asphere_bracket(0, *p, *d, ta, tb, sf, si, sa) if tb > ta else math.inf
        newton = K._surface(0, *p, *d, 1e-9, sf, si, sa, sp)[0]
        found += math.isfinite(bracket)
        if math.isfinite(newton):
            assert bracket == pytest.approx(newton, abs=1e-9)
    assert found > 40


def test_lens_faces_must_not_cross_between_centre_and_rim():
    # 1 mm thick at the centre and 0.9 mm at the rim, but the aspheric terms take 1.5 mm off near r = 8 mm.
    lens = {"name": "L", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "thickness": 1, "diameter": 20,
            "material": 1.5, "r1": math.inf, "r2": math.inf, "asphere1": [1e-3, -9.9e-6]}
    sag = lambda r: 1e-3 * r ** 4 - 9.9e-6 * r ** 6
    assert 1 - sag(10) > 0 and min(1 - sag(r / 10) for r in range(101)) < 0
    with pytest.raises(SceneError, match="faces cross"):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [lens, det(100)]})

def test_edmund_pcx_conflicts_use_independent_effective_focal_length():
    from optomech.parts.materials import refractive_index

    parts = [p for p in list_parts() if "published_bfl" in p["source"]]
    assert len(parts) == 8
    for part in parts:
        o, n = part["optical"], part["nominal"]
        index = float(refractive_index(o["material"], n["wavelength_nm"]/1000))
        assert math.isinf(o["r2"])
        assert o["r1"]/(index-1) == pytest.approx(n["efl"], abs=.01)
        assert n["efl"] - o["thickness"]/index == pytest.approx(n["bfl"])
        assert abs(n["bfl"] - part["source"]["published_bfl"]) > bfl_tolerance_mm(n["bfl"])
