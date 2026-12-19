"""Fresnel loss at faces, AR coatings, ghost rays (the incoherent series of reflections) and which child rays are made."""

import math
from pathlib import Path

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, entry_face, fold, monitor, run, window

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech import load_scene as load_scene_file


def test_window_at_normal_incidence_loses_fresnel_reflection_at_both_faces():
    n = 1.5
    r0 = ((n - 1) / (n + 1)) ** 2  # 4% per face
    out = run([window(n), det(100)])
    assert out["detectors"]["det"]["power"] == pytest.approx((1 - r0) ** 2, abs=1e-6)


def fresnel_rs_rp(n1, n2, theta):
    """Textbook Fresnel power reflectances (s, p) from n1 into n2 at incidence angle theta."""
    ci = math.cos(theta)
    ct = math.sqrt(1 - (n1 / n2 * math.sin(theta)) ** 2)
    return ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)) ** 2, ((n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)) ** 2


@pytest.mark.parametrize("theta_deg", [20.0, 50.0])
def test_tilted_face_loses_the_unpolarized_fresnel_reflectance(theta_deg):
    n = 1.7
    rs, rp = fresnel_rs_rp(1.0, n, math.radians(theta_deg))
    r0 = ((n - 1) / (n + 1)) ** 2
    out = run([entry_face(n, theta_deg), det(60, diameter=200)], source=CHIEF_ONLY)
    assert out["detectors"]["det"]["power"] == pytest.approx((1 - (rs + rp) / 2) * (1 - r0), abs=1e-6)


def test_face_at_brewster_angle_reflects_only_s_light():
    # tan(theta_B) = n: p light passes without reflection, s light reflects ((n^2 - 1) / (n^2 + 1))^2
    n = 1.5
    rs = ((n * n - 1) / (n * n + 1)) ** 2
    assert fresnel_rs_rp(1.0, n, math.atan(n))[1] == pytest.approx(0, abs=1e-15)
    r0 = ((n - 1) / (n + 1)) ** 2
    out = run([entry_face(n, math.degrees(math.atan(n))), det(60, diameter=200)], source=CHIEF_ONLY)
    assert out["detectors"]["det"]["power"] == pytest.approx((1 - rs / 2) * (1 - r0), abs=1e-6)


def test_anti_reflection_coating_holds_its_reflectance_inside_its_band_only():
    inside = run([window(1.5, ar_reflectance=0.01, ar_band_nm=[500, 700]), det(100)])
    assert inside["detectors"]["det"]["power"] == pytest.approx(0.99 ** 2, abs=1e-6)
    outside = run([window(1.5, ar_reflectance=0.01, ar_band_nm=[800, 1000]), det(100)])
    assert outside["detectors"]["det"]["power"] == pytest.approx((1 - 0.04) ** 2, abs=1e-6)
    everywhere = run([window(1.5, ar_reflectance=0.0), det(100)])
    assert everywhere["detectors"]["det"]["power"] == pytest.approx(1.0, abs=1e-6)


def test_catalog_coating_applies_over_the_records_band():
    from optomech.parts.catalog import element_params, load_part

    params = element_params("LA1708-B")
    assert params["ar_reflectance"] == load_part("LA1708-B")["optical"]["ar_reflectance"]
    assert params["ar_band_nm"] == [650, 1050]
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [
        {"name": "L", "part": "LA1708-B", "position": [50, 0, 0], "axis": [1, 0, 0]}]})
    assert all(s.coating_reflectance == params["ar_reflectance"] and s.coating_band_nm == (650, 1050)
               for s in scene.elements[0].surfaces)


def _window_ghosts(order, n=1.5, **coating):
    """A window at normal incidence with a detector behind it and a monitor in front, traced with ghosts."""
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "rays": 20}],
                             "elements": [monitor(20), window(n, **coating), det(100)]})
    return scene, trace(scene, ghost_order=order)


def test_window_ghosts_are_the_incoherent_series_of_its_reflections():
    # Each pass through the window bounces between its faces: the k-th ghost leaving forward carries T^2 R^2k, the
    # light leaving backward R, then T^2 R^(2k - 1). Ghost order m traces up to m reflections.
    R = (0.5 / 2.5) ** 2
    T = 1 - R
    _, res = _window_ghosts(3)
    assert float(res.detector_hits["det"]["power"].sum()) == pytest.approx(T * T, abs=1e-12)
    forward, back = res.ghost_hits["det"], res.ghost_hits["back"]
    assert np.unique(forward["order"]).tolist() == [2]
    assert float(forward["power"].sum()) == pytest.approx(T * T * R * R, rel=1e-12)
    for k, expected in ((1, R + T * T * R), (3, T * T * R ** 3)):
        assert float(back["power"][back["order"] == k].sum()) == pytest.approx(expected, rel=1e-12)
    # The monitor's own record is the light passing it on the way in: ghosts never enter it.
    assert float(res.detector_hits["back"]["power"].sum()) == pytest.approx(1.0, abs=1e-12)


def test_ghosts_conserve_power_at_every_reflection():
    # Traced deep enough, what leaves the window forward and backward is all the light: R + T = 1.
    _, res = _window_ghosts(8)
    out = sum(float(h["power"].sum()) for h in (res.detector_hits["det"], res.ghost_hits["det"],
                                                 res.ghost_hits["back"]))
    assert out == pytest.approx(1.0, abs=1e-12)


def test_coated_window_ghosts_take_the_coatings_reflectance():
    _, res = _window_ghosts(2, ar_reflectance=0.01, ar_band_nm=[500, 700])
    assert float(res.ghost_hits["det"]["power"].sum()) == pytest.approx(0.99 ** 2 * 1e-4, rel=1e-12)


def test_ghost_light_is_kept_apart_from_the_light_itself():
    scene = load_scene_file(Path(__file__).parents[2] / "examples" / "beam_expander.yaml")
    plain, ghosts = trace(scene), trace(scene, ghost_order=2)
    assert plain.ghost_order == 0 and not plain.ghost_hits and not plain.ghost_segments
    assert ghosts.ghost_hits and ghosts.ghost_segments["order"].min() >= 1
    for f in ("surface_hits", "surface_clipped", "surface_stopped", "hit_power", "clipped_power", "escaped",
              "total_internal_reflections"):
        assert getattr(plain, f) == getattr(ghosts, f), f
    assert [b["rays"] for b in plain.blockers] == [b["rays"] for b in ghosts.blockers]
    for name, h in plain.detector_hits.items():
        for f in ("ray", "path", "x", "y", "power"):
            assert np.array_equal(h[f], ghosts.detector_hits[name][f]), (name, f)
    for f in ("seg_ray", "seg_surface", "seg_start"):
        assert np.array_equal(getattr(plain, f), getattr(ghosts, f)), f
    a = summarize(scene, plain, collisions="primitives")
    b = summarize(scene, ghosts, collisions="primitives")
    assert b.pop("ghost_order") == 2
    for d in b["detectors"].values():
        d.pop("ghosts")
    assert a == b


def test_ghost_report_names_the_surfaces_that_reflected_it():
    scene, res = _window_ghosts(2)
    g = summarize(scene, res, collisions="primitives")["detectors"]["det"]["ghosts"]
    R = (0.5 / 2.5) ** 2
    assert g["order_traced"] == 2 and g["share_of_signal"] == pytest.approx(R * R, rel=1e-3)
    (path,) = g["paths"]
    assert path["reflections"] == ["W.s2", "W.s1"] and path["orders"] == [2]
    # The ghost lies on the signal, as wide: its irradiance is its share of the power.
    assert path["irradiance_vs_signal"] == pytest.approx(R * R, rel=1e-3)


def test_a_bright_ghost_on_a_detector_is_a_diagnostic():
    weak = summarize(*_window_ghosts(2), collisions="primitives")["diagnostics"]
    assert not any("ghost" in d for d in weak)  # R^2 = 0.0016 of the signal
    scene, res = _window_ghosts(2, n=3.0)  # R = 0.25 a face: the ghost has R^2 = 0.0625 of the signal's irradiance
    (msg,) = [d for d in summarize(scene, res, collisions="primitives")["diagnostics"] if "ghost" in d]
    assert "'det'" in msg and "'W.s2' then 'W.s1'" in msg and "0.062" in msg


def test_fresnel_block_sets_the_ghost_order_commands_trace():
    from optomech.engine.trace import GHOST_ORDER_DEFAULT, ghost_orders

    base = {"sources": [CHIEF_ONLY], "elements": [window(1.5), det(100)]}
    assert ghost_orders(scene_from_dict(base)) == GHOST_ORDER_DEFAULT == 2
    assert ghost_orders(scene_from_dict({**base, "fresnel": {"ghost_order": 0}})) == 0
    for bad in ({"ghost_order": 9}, {"ghost_order": 1.5}, {"order": 2}, 2):
        with pytest.raises(SceneError, match="fresnel"):
            scene_from_dict({**base, "fresnel": bad})
    with pytest.raises(SceneError, match="ghost_order"):
        trace(scene_from_dict(base), ghost_order=20)


# ------------------------------------------------------------- children: rays too weak to trace are not made


def _dark_splitter_scene(reflectance, **scene):
    return scene_from_dict({"sources": [{**CHIEF_ONLY, "name": "s", "wavelength_nm": 532.0, "diameter": 2.0,
                                         "rays": 200}],
                            "elements": [fold("BS", "beamsplitter", reflectance=reflectance), det(200, name="T"),
                                         det(100, 100, axis=(0, 1, 0), name="R")], **scene})


def test_a_split_that_reflects_nothing_makes_no_reflected_rays():
    """The smallest case of the former KNOWN_ISSUES entry: a dichroic reflecting 0 at 532 nm. 200 rays leave it, not 400, with the same
    power; a plain reflectance 0 as well."""
    for refl in ({"edge_nm": 600, "below": 0.0, "above": 0.5}, 0.0):
        res = trace(_dark_splitter_scene(refl))
        assert "R" not in res.detector_hits
        assert res.detector_hits["T"]["power"].size == 200
        assert res.detector_hits["T"]["power"].sum() == pytest.approx(1.0)
        assert res.seg_ray.size == 400  # source to splitter, splitter to detector: no third piece per ray
    # Above the edge both halves go on.
    res = trace(_dark_splitter_scene({"edge_nm": 500, "below": 0.0, "above": 0.5}))
    assert res.detector_hits["R"]["power"].size == res.detector_hits["T"]["power"].size == 200


def test_min_child_power_drops_children_below_a_share_of_their_parent():
    # A 30% reflection is traced at 0.29 and dropped at 0.3 (it must exceed the share); the light is then lost.
    for share, reflected in ((0.29, 200), (0.3, 0)):
        res = trace(_dark_splitter_scene(0.3), min_child_power=share)
        assert res.detector_hits.get("R", {"power": np.zeros(0)})["power"].size == reflected
        assert res.detector_hits["T"]["power"].sum() == pytest.approx(0.7)
    # The scene's own children: {min_power} is what trace takes where it is not given.
    assert "R" not in trace(_dark_splitter_scene(0.3, children={"min_power": 0.5})).detector_hits
    assert "R" in trace(_dark_splitter_scene(0.3, children={"min_power": 0.5}), min_child_power=0.0).detector_hits
    # Ghosts too: an uncoated N-BK7 face reflects about 4% at normal incidence.
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "rays": 20}], "elements": [window("N-BK7"), det(100)]})
    assert trace(scene, ghost_order=1).ghost_segments["ray"].size
    assert trace(scene, ghost_order=1, min_child_power=0.03).ghost_segments["ray"].size
    assert not trace(scene, ghost_order=1, min_child_power=0.05).ghost_segments
    with pytest.raises(SceneError, match="'min_power' is the share"):
        _dark_splitter_scene(0.3, children={"min_power": 1.5})


# ------------------------------------------------------------- the ghost budget: ghosts bounded, the light unchanged


def _gratings_and_doublet():
    """Two crossed 3-order transmission gratings and a doublet: each crossing of the gratings multiplies a ghost by 9."""
    orders = [{"order": 0, "efficiency": 0.4}, {"order": 1, "efficiency": 0.25}, {"order": -1, "efficiency": 0.25}]
    grating = {"type": "grating", "axis": [1, 0, 0], "diameter": 25.4, "period_um": 15, "reflects": False,
               "orders": orders}
    return scene_from_dict({
        "sources": [{**CHIEF_ONLY, "diameter": 4, "wavelength_nm": 550, "rays": 30}],
        "elements": [{**grating, "name": "gx", "position": [20, 0, 0], "groove_deg": 0},
                     {**grating, "name": "gy", "position": [27, 0, 0], "groove_deg": 90},
                     {"name": "L", "part": "AC254-030-A", "position": [55, 0, 0], "axis": [1, 0, 0], "flip": True},
                     det(100, diameter=40)]})


def test_ghost_budget_stops_ghosts_and_leaves_the_light_alone():
    scene = _gratings_and_doublet()
    full = trace(scene, ghost_order=2)
    n_full = full.ghost_segments["ray"].size
    assert not any("ghost" in note for note in full.notes)
    budget = n_full // 4
    capped = trace(scene, ghost_order=2, ghost_budget=budget)
    # At most the budget of ghost ray-bounces, so of ghost segments; a note with the number and the remedy.
    assert 0 < capped.ghost_segments["ray"].size <= budget
    (note,) = [n for n in capped.notes if "ghost" in n]
    assert f"{budget:,}" in note and "ghost_order" in note and "min_power" in note
    # The light itself as without the budget, bit for bit.
    for f in ("surface_hits", "surface_clipped", "surface_stopped", "hit_power", "clipped_power", "escaped",
              "escaped_power", "total_internal_reflections"):
        assert getattr(full, f) == getattr(capped, f), f
    for name, h in full.detector_hits.items():
        for f in ("ray", "path", "x", "y", "power", "opl"):
            assert np.array_equal(h[f], capped.detector_hits[name][f]), (name, f)
    for f in ("seg_ray", "seg_surface", "seg_start", "seg_end", "seg_power"):
        assert np.array_equal(getattr(full, f), getattr(capped, f)), f
    # Under the budget nothing changes, ghosts included.
    roomy = trace(scene, ghost_order=2, ghost_budget=2 * n_full)
    assert not any("ghost" in note for note in roomy.notes)
    for f, x in full.ghost_segments.items():
        assert np.array_equal(x, roomy.ghost_segments[f]), f


def test_faint_focused_ghost_warns_even_outside_the_five_displayed_paths():
    scene, res = _window_ghosts(2)
    signal = res.detector_hits["det"]
    for k in ("x", "y"):
        signal[k] *= 100  # keep even the concentrated spot above the 1 um measurement floor
    # Five diffuse ghosts each at 0.1% of the signal. The last has 0.01% of the
    # signal power but 1/20 of its radius, so its irradiance ratio is 4%.
    pairs = [(1, 1), (2, 2), (0, 0), (0, 1), (0, 2), (2, 1)]
    n = len(signal["power"])
    ghost = {k: np.concatenate([v] * 6) for k, v in signal.items()}
    ghost["via"] = np.repeat(pairs, n, axis=0)
    ghost["order"] = np.full(6 * n, 2)
    ghost["power"] *= np.repeat([0.001] * 5 + [0.0001], n)
    for k in ("x", "y"):
        ghost[k][-n:] /= 20
    res.ghost_hits["det"] = ghost
    report = summarize(scene, res, collisions="primitives")
    block = report["detectors"]["det"]["ghosts"]
    assert len(block["paths"]) == 5 and block["other_paths"]["count"] == 1
    assert all(p["irradiance_vs_signal"] == pytest.approx(0.001) for p in block["paths"])
    assert any("'W.s2' then 'W.s1'" in msg and "0.04 of the signal" in msg for msg in report["diagnostics"])
