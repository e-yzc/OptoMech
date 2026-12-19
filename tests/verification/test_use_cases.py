"""Bench setups a user would build, with the numbers they would read off the report checked against the same
setup in optiland. Beams are dense (20 000 rays) so that sampling, which differs between the engine and the
reference, stays well inside the tolerances (relative 0.3 % on spot sizes)."""

import math
from pathlib import Path

import engine as E
import numpy as np
import pytest
import reference as ref
import yaml

from optomech import scene_from_dict, summarize, trace
from optomech.parts.catalog import element_params

EXAMPLES = Path(__file__).parents[2] / "examples"
N = 20000


def part(name, part_number, x, flip=False):
    d = {"name": name, "position": [x, 0, 0], "axis": [1, 0, 0], **element_params(part_number)}
    return {**d, "flip": True} if flip else d


def close(record, quantity, engine, reference, rel, abs_=0.0, src="optiland"):
    record(quantity, engine, reference, max(rel * abs(reference), abs_), src)


# --- 1. the beam expander example -------------------------------------------------------------------------

def test_beam_expander_example_matches_optiland(record):
    """examples/beam_expander.yaml: LA1131-A then LA1509-A (flipped, coated 350-700 nm), fold mirror, 47:47 cube onto two cameras.
    Unfolded, both cameras are 500 mm from the laser."""
    data = yaml.safe_load((EXAMPLES / "beam_expander.yaml").read_text())
    data["sources"][0]["rays"] = N
    scene = scene_from_dict(data)
    rep = summarize(scene, trace(scene, device="cpu", dtype="float64"), use_vendor=False)
    els = {e["name"]: e for e in data["elements"]}
    lenses = [part("L1", els["L1"]["part"], els["L1"]["position"][0]),
              part("L2", els["L2"]["part"], els["L2"]["position"][0], flip=True)]
    assert [els[n]["part"] for n in ("L1", "L2")] == ["LA1131-A", "LA1509-A"]
    src = data["sources"][0]
    o = ref.coaxial(lenses, 500.0, src["wavelength_nm"])
    pupil = ref.sunflower_disc(N, src["diameter"] / 2)
    hits = ref.trace(o, np.c_[np.zeros(N), pupil], np.tile([1.0, 0, 0], (N, 1)), src["wavelength_nm"])
    r_in = src["diameter"] / 2 / math.sqrt(2)  # RMS radius of a uniform disc
    split, fold = element_params("BS013"), element_params("BB1-E02").get("reflectance", 1.0)
    # the four lens faces: a coated face its residual (the example's -A parts at 633 nm), a bare one the Fresnel
    # equations at the angles of the reference rays, averaged over the pupil
    if all("ar_reflectance" in spec for spec in lenses):
        faces = float(np.prod([(1 - spec["ar_reflectance"]) ** 2 for spec in lenses]))
    else:
        faces = float(ref.fresnel_transmission(o, lenses, src["wavelength_nm"])["mean"].mean())
    for cam, share in [("cam_transmitted", split["transmittance"]), ("cam_reflected", split["reflectance"])]:
        d = rep["detectors"][cam]
        record(f"beam expander {cam}: power (W)", d["power"], fold * share * faces, 1e-5,
               "BB1-E02 and BS013 records, Fresnel equations at optiland's angles")
        close(record, f"beam expander {cam}: RMS beam radius (mm)", d["rms_radius_mm"], ref.rms_radius(hits), 3e-3)
        close(record, f"beam expander {cam}: magnification", d["rms_radius_mm"] / r_in, ref.rms_radius(hits) / r_in,
              3e-3)
        close(record, f"beam expander {cam}: residual divergence (mrad)", d["divergence_rms_mrad"],
              ref.divergence_mrad(hits), 0.02, 2e-5)
        close(record, f"beam expander {cam}: wavefront error vs plane (waves)", d["wavefront_rms_waves"],
              ref.wavefront_rms_plane(hits, src["wavelength_nm"]), 0.02, 2e-4)
    assert rep["blocked"] == [], "no hardware may cut the expanded beam"


# --- 2. collimating a single-mode fibre with an asphere ---------------------------------------------------

def test_fibre_collimator_matches_optiland(record):
    """780HP fibre (5.69 deg 1/e^2 half angle) at the back focus of a flipped AL1225-B, as in the confocal example."""
    wl, half = 780.0, 5.69
    lens = part("C", "AL1225-B", 24.354, flip=True)
    src = {"name": "fiber", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0], "half_angle_deg": half,
           "wavelength_nm": wl, "rays": N}
    _, _, rep = E.run([src], [lens, E.detector(100, 30)])
    d = rep["detectors"]["det"]
    hits = ref.trace(ref.coaxial([lens], 100.0, wl), np.zeros((N, 3)), ref.tan_disc(N, half), wl)
    assert d["collimated"] is True
    close(record, "fibre collimator: RMS beam radius (mm)", d["rms_radius_mm"], ref.rms_radius(hits), 3e-3)
    close(record, "fibre collimator: 1/e^2 beam diameter estimate 2*sqrt(2)*rms (mm)",
          2 * math.sqrt(2) * d["rms_radius_mm"], 2 * math.sqrt(2) * ref.rms_radius(hits), 3e-3)
    close(record, "fibre collimator: residual divergence (mrad)", d["divergence_rms_mrad"], ref.divergence_mrad(hits),
          0.02, 2e-4)
    close(record, "fibre collimator: wavefront error vs plane (waves)", d["wavefront_rms_waves"],
          ref.wavefront_rms_plane(hits, wl), 0.02, 2e-3)


# --- 3. focusing a laser with a plano-convex lens ---------------------------------------------------------

LA1131_X, WL, BEAM = 20.0, 632.8, 10.0


def _focusing():
    lens = part("L", "LA1131", LA1131_X)
    paraxial = ref.axis_crossing(ref.coaxial([lens], 200, WL), 0, 1e-4, 0, WL)
    return lens, paraxial


def _ref_hits_at(lens, x, beam=BEAM):
    pupil = ref.sunflower_disc(N, beam / 2)
    return ref.trace(ref.coaxial([lens], x, WL), np.c_[np.zeros(N), pupil], np.tile([1.0, 0, 0], (N, 1)), WL)


@pytest.mark.parametrize("beam", [10.0, 2.5], ids=["f5", "f20"])
def test_focused_spot_matches_optiland(beam, record):
    lens, fp = _focusing()
    _, _, rep = E.run([E.beam(beam, N, WL)], [lens, E.detector(fp, 20)])
    d = rep["detectors"]["det"]
    hits = _ref_hits_at(lens, fp, beam)
    shift = ref.best_focus_shift(hits)
    moved = {**hits, "pos": hits["pos"] + shift * hits["dir"] / hits["dir"][:, :1]}
    tag = f"LA1131 {beam:g} mm beam"
    close(record, f"{tag}: RMS spot at the paraxial focus (mm)", d["rms_radius_mm"], ref.rms_radius(hits), 3e-3)
    close(record, f"{tag}: best-focus shift from paraxial (mm)", d["best_focus_shift_mm"], shift, 3e-3, 2e-5)
    close(record, f"{tag}: RMS spot at best focus (mm)", d["rms_radius_at_best_focus_mm"], ref.rms_radius(moved),
          3e-3, 2e-6)
    # The engine takes each ray's path at its closest approach to the image point: the OPD on a reference
    # sphere of infinite radius. The textbook OPD is on a sphere through the exit pupil (here the lens,
    # 46 mm away). The two differ by (transverse ray error)^2 / 2R per ray, so they agree for a beam near the
    # diffraction limit and part by about 2 % for the 0.65 waves of the f/5 beam.
    pupil = fp - (LA1131_X + lens["thickness"] / 2)
    close(record, f"{tag}: wavefront error at the paraxial focus (waves, far reference sphere)",
          d["wavefront_rms_waves"], ref.wavefront_rms_sphere(hits, WL, [fp, 0, 0], 1e5), 3e-3, 1e-5)
    close(record, f"{tag}: wavefront error at the paraxial focus (waves, exit-pupil sphere)",
          d["wavefront_rms_waves"], ref.wavefront_rms_sphere(hits, WL, [fp, 0, 0], pupil), 0.03, 1e-4)


@pytest.mark.parametrize("measure, extra", [("rms_radius_mm", {}), ("wavefront_rms_waves", {"reference": "focus"})],
                         ids=["smallest_spot", "best_wavefront"])
def test_optimizer_lands_on_optiland_best_focus(measure, extra, record):
    """The optimizer's answer for 'put the camera at focus' is the physical one: the plane of least RMS spot, or
    of least wavefront error on a reference sphere, found here by scipy on optiland rays."""
    from optomech.optimize.solver import optimize

    lens, fp = _focusing()
    text = yaml.safe_dump({"sources": [E.beam(BEAM, 5000, WL)], "elements": [lens, E.detector(fp - 1.0, 20)],
                           "optimize": {"variables": [{"of": "det", "vary": "x", "range": 4}],
                                        "targets": [{"at": "det", "measure": measure, **extra}]}})
    result, solved = optimize(text, use_vendor=False)
    got = yaml.safe_load(solved)["elements"][1]["position"][0]
    back_vertex = LA1131_X + lens["thickness"] / 2
    if measure == "rms_radius_mm":
        hits = _ref_hits_at(lens, fp)
        want = fp + ref.best_focus_shift(hits)
    else:
        from scipy.optimize import minimize_scalar  # here, not at collection: scipy.optimize takes seconds to load

        def wfe(x):
            return ref.wavefront_rms_sphere(_ref_hits_at(lens, x), WL, [x, 0, 0], x - back_vertex)
        want = minimize_scalar(wfe, bounds=(fp - 2, fp + 0.5), method="bounded", options={"xatol": 1e-6}).x
    record(f"optimizer, {measure}: solved detector x (mm)", got, want, 3e-3, "optiland + scipy")
    assert result["converged"]


# --- 4. a 4f relay imaging an off-axis point --------------------------------------------------------------

def test_4f_relay_image_matches_optiland(record):
    """Two LA1509 (f = 100) as a 4f relay, collimated space between them: a point 2 mm off axis images
    inverted at about -2 mm, blurred by the lenses' spherical aberration and field curvature."""
    wl, y0, half = 587.6, 2.0, 3.0
    lenses = [part("L1", "LA1509", 98.0, flip=True), part("L2", "LA1509", 302.0)]
    x_img = ref.axis_crossing(ref.coaxial(lenses, 600, wl), 0, 0, 1e-5, wl)
    src = {"name": "pt", "type": "point", "position": [0, y0, 0], "axis": [1, 0, 0], "half_angle_deg": half,
           "wavelength_nm": wl, "rays": N}
    _, _, rep = E.run([src], [*lenses, E.detector(x_img, 30)])
    d = rep["detectors"]["det"]
    hits = ref.trace(ref.coaxial(lenses, x_img, wl), np.tile([0, y0, 0], (N, 1)), ref.tan_disc(N, half), wl)
    centroid = hits["pos"][:, 1].mean()
    record("4f relay: image centroid (mm; detector local x = world y)", d["centroid_mm"][0], centroid, 2e-4)
    record("4f relay: magnification", d["centroid_mm"][0] / y0, centroid / y0, 1e-4)
    close(record, "4f relay: RMS blur in the paraxial image plane (mm)", d["rms_radius_mm"], ref.rms_radius(hits), 3e-3)
