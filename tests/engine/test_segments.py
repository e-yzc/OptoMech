"""What the trace keeps per segment (status, optical path, index, power, clipping, field), the child rays a wave
source's neighbour traces make, the light a polarizer passes, and the viewer's ray inspector that reads them."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech.analysis.report import summarize
from optomech.engine import kernels as K
from optomech.engine.trace import trace
from optomech.parts.materials import refractive_index
from optomech.scene import scene_from_dict
from optomech.view import server as viewer

trace_mod = importlib.import_module("optomech.engine.trace")  # the module (the package exports the function by its name)
ROOT = Path(__file__).resolve().parents[2]
CHIEF_ONLY = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
              "diameter": 0.02, "wavelength_nm": 587.6, "rays": 1}


def det(x, y=0.0, axis=(1, 0, 0), name="det", diameter=20):
    return {"name": name, "type": "detector", "position": [x, y, 0], "axis": list(axis), "diameter": diameter}


def window(material="N-BK7", x=50.0, diameter=25.0):
    return {"name": "W", "type": "lens", "position": [x, 0, 0], "axis": [1, 0, 0], "r1": math.inf, "r2": math.inf,
            "thickness": 10, "diameter": diameter, "material": material}


# ------------------------------------------------------------- children of a wave source, in its neighbour traces


def _dichroic_on_its_edge(rays=200):
    """A Gaussian beam at 600 nm on a long-pass dichroic whose edge, at 45 deg, is at 600 nm: R = (0.9 + 0.05) / 2,
    and its neighbour traces, met 1e-7 rad off, see R a hair either side."""
    return scene_from_dict({
        "sources": [{"name": "src", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "waist_diameter": 1.0, "waist_position": 0.0, "wavelength_nm": 600, "rays": rays}],
        "elements": [{"name": "DM", "type": "beamsplitter", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4,
                      "reflectance": {"edge_nm": 600, "below": 0.9, "above": 0.05, "width_nm": 20, "n_eff": 2.0,
                                      "aoi_deg": 45}},
                     det(200, name="T"), det(100, 100, axis=(0, 1, 0), name="R")]})


def test_neighbour_traces_make_the_children_their_ray_made(monkeypatch):
    """The former KNOWN_ISSUES entry: a child whose share lies within a hair of min_child_power was made for a ray and
    not for a neighbour (or the other way), so that ray had no beamlet. A cut just under R = 0.475 makes every
    reflected ray in the trace itself; decided once per ray and carried to the neighbours, every one has a beamlet."""
    scene = _dichroic_on_its_edge()
    cut = 0.475 - 1e-12
    monkeypatch.setattr(trace_mod, "AGREE_CHILDREN", False)
    before = trace(scene, min_child_power=cut).detector_hits["R"]
    assert before["power"].size == 200
    assert (before["beam_source"] == -2).sum() > 0  # the inconsistency: rays whose neighbours dropped the child
    monkeypatch.setattr(trace_mod, "AGREE_CHILDREN", True)
    after = trace(scene, min_child_power=cut).detector_hits["R"]
    assert after["power"].size == 200 and (after["beam_source"] == 0).all()
    assert after["power"].sum() == pytest.approx(0.475, rel=1e-6)
    # Just over R the trace itself makes none, and the neighbours follow it.
    assert "R" not in trace(scene, min_child_power=0.475 + 1e-12).detector_hits
    # At the default cut (0) nothing changes: the same hits, bit for bit.
    on = trace(scene).detector_hits["R"]
    monkeypatch.setattr(trace_mod, "AGREE_CHILDREN", False)
    off = trace(scene).detector_hits["R"]
    for key in ("power", "opl", "beam_c"):
        assert np.array_equal(on[key], off[key])


# ------------------------------------------------------------------------------- what each segment carries


def test_segments_carry_their_index_optical_path_power_and_status():
    # One ray through a 10 mm N-BK7 window (faces at 45 and 55 mm): three pieces, in air, glass and air; the optical
    # path at the detector is 45 + 10 n + 145 mm, each piece's index the medium's, and the power falls by each face's Fresnel loss.
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [window(), det(200)]})
    res = trace(scene)
    n = float(refractive_index("N-BK7", np.array([0.5876]))[0])
    order = np.argsort(res.seg_bounce)
    assert res.seg_index[order] == pytest.approx([1.0, n, 1.0], abs=1e-12)
    assert res.seg_opl[order] == pytest.approx([0.0, 45.0, 45.0 + 10 * n], abs=1e-9)
    length = np.linalg.norm(res.seg_end - res.seg_start, axis=1)
    arrival = res.detector_hits["det"]
    assert float((res.seg_opl + res.seg_index * length)[order[-1]]) == pytest.approx(float(arrival["opl"][0]), abs=1e-9)
    assert float(arrival["opl"][0]) == pytest.approx(45 + 10 * n + 145, abs=1e-9)
    r = ((n - 1) / (n + 1)) ** 2
    assert res.seg_power[order] == pytest.approx([1.0, 1 - r, (1 - r) ** 2], rel=1e-12)
    assert res.seg_power[order[-1]] == pytest.approx(float(arrival["power"][0]), rel=1e-12)
    assert res.seg_status[order].tolist() == [K.CONTINUES, K.CONTINUES, K.DETECTED]
    assert (res.seg_clipped == -1).all()
    assert res.seg_field.shape == (0, 3)  # not a polarized scene
    # Without recorded segments there are none of these either; with the chief rays only, theirs.
    bare = trace(scene, record_segments=False)
    assert all(getattr(bare, f).shape[0] == 0 for f in ("seg_status", "seg_opl", "seg_index", "seg_power",
                                                         "seg_clipped"))
    chief = trace(scene, record_segments="chief")
    assert np.array_equal(chief.seg_opl, res.seg_opl) and np.array_equal(chief.seg_status, res.seg_status)


def test_a_split_child_carries_its_share_and_a_blocked_or_escaped_end_says_so():
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "rays": 1}],
                             "elements": [{"name": "BS", "type": "beamsplitter", "position": [100, 0, 0],
                                           "yaw_deg": 135, "diameter": 25.4, "reflectance": 0.3}, det(200)]})
    res = trace(scene)
    reflected = (res.seg_bounce == 1) & (res.seg_surface == -1)  # the reflected child escapes up +y
    assert reflected.sum() == 1
    assert float(res.seg_power[reflected][0]) == pytest.approx(0.3, rel=1e-12)
    assert int(res.seg_status[reflected][0]) == K.ESCAPED
    assert int(res.seg_status[res.seg_bounce == 0][0]) == K.SPLIT
    # The clipped beam: a post stops some rays (surface -2, status BLOCKED).
    raw = yaml.safe_load((ROOT / "examples" / "clipped_beam.yaml").read_text())
    res = trace(scene_from_dict(raw))
    assert ((res.seg_surface == -2) == (res.seg_status == K.BLOCKED)).all()
    assert ((res.seg_surface == -1) == (res.seg_status == K.ESCAPED)).all()


def test_an_ideal_lens_adds_its_optical_path_between_segments():
    # A perfect thin lens of f = 50 focuses a collimated beam: every ray's optical path from the lens plane to the focus
    # is the same, so its addition at the lens is f minus the ray's own length to the focus (OPL to the focus equal).
    src = {**CHIEF_ONLY, "diameter": 4.0, "rays": 20}
    scene = scene_from_dict({"sources": [src], "elements": [
        {"name": "O", "type": "ideal_lens", "position": [10, 0, 0], "axis": [1, 0, 0], "focal_length": 50.0,
         "diameter": 5.0}, det(60, diameter=1.0)]})
    res = trace(scene)
    after = res.seg_bounce == 1
    length = np.linalg.norm(res.seg_end - res.seg_start, axis=1)
    at_focus = res.seg_opl[after] + res.seg_index[after] * length[after]
    assert at_focus == pytest.approx(60.0, abs=1e-6)  # 10 to the lens, then f, for every ray
    jump = res.seg_opl[after] - 10.0  # what the lens added: f - sqrt(f^2 + h^2) at height h
    assert jump.min() < -1e-3


def test_rays_passing_outside_a_bare_aperture_are_marked_clipped():
    # A 10 mm beam on a 4 mm window without a mount: the rays outside it pass by and go on to the detector.
    src = {**CHIEF_ONLY, "diameter": 10.0, "rays": 100}
    scene = scene_from_dict({"sources": [src], "elements": [window(diameter=4.0), det(200)]})
    res = trace(scene)
    rep = summarize(scene, res)
    outside = np.unique(res.seg_ray[res.seg_clipped >= 0])
    assert outside.size == rep["elements"]["W"]["rays_clipped"] > 0
    assert {scene.traced_surfaces[k].element for k in res.seg_clipped[res.seg_clipped >= 0]} == {"W"}
    fates = viewer.ray_status(scene, res, np.arange(100))
    assert sum(f[1] == "clipped" for f in fates.values()) == outside.size
    assert sum(f[1] == "arriving" for f in fates.values()) == 100 - outside.size
    path = viewer.ray_path(scene, res, int(outside[0]))
    assert path["status"] == "clipped" and path["segments"][0]["clipped_by"] == "W"


# ----------------------------------------------------------------------------------------- polarized segments


def _polarized(elements, jones):
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": elements})
    for s in scene.sources:
        s.polarization, s.polarization_given = jones, True
    return scene


def _element(kind, x, **params):
    return {"name": kind[0].upper() + str(int(x)), "type": kind, "position": [x, 0, 0], "axis": [1, 0, 0],
            "diameter": 25, **params}


def test_each_segment_of_a_polarized_scene_carries_its_field():
    # Light along y (world z: the source's local y is up for a beam along +x) through a half-wave plate with its fast
    # axis at 22.5 deg: it leaves at 45 deg to the axis, i.e. turned by 45 deg; the segment after the plate holds the
    # field a monitor there records.
    hw = _element("waveplate", 50, retardance=0.5, fast_axis_deg=22.5, design_wavelength_nm=587.6)
    scene = _polarized([hw, {"name": "mon", "type": "monitor", "position": [80, 0, 0], "axis": [1, 0, 0],
                             "diameter": 20}, det(100)], (1 + 0j, 0j))
    res = trace(scene)
    assert res.seg_field.shape == (res.seg_ray.size, 3)
    first = res.seg_field[res.seg_bounce == 0][0]
    after = res.seg_field[res.seg_bounce == 1][0]
    x_local = np.array(scene.sources[0].frame[0])
    assert abs(first @ x_local) == pytest.approx(1.0, abs=1e-12)
    j = res.detector_hits["det"]["jones"][0]
    det_frame = np.array(scene.traced_surfaces[-1].frame)  # rows: the detector's axes in world coordinates
    local = after @ det_frame[:2].T
    assert np.abs(local) == pytest.approx(np.abs(j), abs=1e-12)
    assert abs(local[1]) / abs(local[0]) == pytest.approx(1.0, abs=1e-9)  # at 45 deg: equal parts
    # The inspector shows it, with its Stokes vector: linear at +-45 deg (S2 = +-1).
    path = viewer.ray_path(scene, res, 0)
    s = path["segments"][1]["stokes"]
    assert abs(s[1]) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------------------------- crossed polarizers


def test_a_polarizer_crossed_to_its_light_is_named_and_an_isolators_input_is_not():
    crossed = _element("polarizer", 50, transmission_axis_deg=90, extinction_ratio=1e5, transmittance=0.9)
    res = trace(_polarized([crossed, det(100)], (1 + 0j, 0j)))
    (q,) = res.polarizer_light
    assert q["met"] == pytest.approx(1.0) and q["passed"] == pytest.approx(0.9 / 1e5, rel=1e-9)
    rep = summarize(_polarized([crossed, det(100)], (1 + 0j, 0j)), res)
    named = [d for d in rep["diagnostics"] if "Polarizer 'P50'" in d]
    assert len(named) == 1 and "0.0009%" in named[0] and "(90 deg)" in named[0]
    assert rep["elements"]["P50"]["forward_transmission"] == pytest.approx(9e-6)
    # Along its axis it passes 0.9 and is not named.
    along = {**crossed, "transmission_axis_deg": 0}
    scene = _polarized([along, det(100)], (1 + 0j, 0j))
    rep = summarize(scene, trace(scene))
    assert not [d for d in rep["diagnostics"] if "Polarizer" in d]
    # The isolator's input polarizer stops the returning light by design: that light met it on the way out, so only
    # the forward light is judged, and it passes.
    raw = yaml.safe_load((ROOT / "examples" / "isolator.yaml").read_text())
    scene = scene_from_dict(raw)
    res = trace(scene)
    rep = summarize(scene, res)
    assert not [d for d in rep["diagnostics"] if "Polarizer" in d]
    assert {scene.traced_surfaces[q["surface"]].element for q in res.polarizer_light} == {"polarizer", "analyzer"}
    assert rep["elements"]["polarizer"]["forward_transmission"] > 0.5
