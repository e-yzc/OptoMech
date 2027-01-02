"""The paraxial fibre coupling (wave.paraxial, the default `coupling: {model: paraxial}`): the chief ray's Gaussian
beam against the closed forms of offset, defocus, size and tilt; the Marechal factor of spherical aberration; a beam
cut on its way; and that it traces no field."""

import math

import numpy as np
import pytest
from physics_bench import FIBRE, fibre_pair, gaussian, run, spherically_aberrated_fibre

from optomech import SceneError, scene_from_dict, trace
from optomech.engine.trace import rays_traced
from optomech.scene import needs_field


def fiber_at(elements, source, name="fibre", **scene):
    out = run(elements, source=source, wave=False, **scene)
    return out["detectors"][name]["fiber"]


def spherical_closed_form(alpha):
    # |int_0^inf e^-t e^(i alpha t^2) dt|^2, Gauss-Legendre on [0, 12.5] (as tests/physics/wave/test_wave_cut_beams.py).
    x, w = np.polynomial.legendre.leggauss(400)
    t = 6.25 * (x + 1)
    return abs(6.25 * np.sum(w * np.exp(-t + 1j * alpha * t * t))) ** 2


def test_paraxial_coupling_matches_the_closed_forms():
    src = gaussian(FIBRE, wavelength_nm=780, rays=250)
    zr = math.pi * FIBRE**2 / 780e-6
    assert fiber_at(fibre_pair(), src)["coupling"] == pytest.approx(1, abs=1e-6)
    # lateral offset d: exp(-d^2 / w^2)
    assert fiber_at(fibre_pair(dy=0.02), src)["coupling"] == pytest.approx(math.exp(-(0.02 / FIBRE) ** 2), abs=1e-6)
    # defocus dz: 1 / (1 + (dz / (2 zR))^2)
    assert fiber_at(fibre_pair(dx=2.0), src)["coupling"] == pytest.approx(1 / (1 + (2.0 / (2 * zr)) ** 2), abs=1e-6)
    # mismatched mode radii w1, w2 at a common waist: (2 w1 w2 / (w1^2 + w2^2))^2
    w2 = 1.5 * FIBRE
    expect = (2 * FIBRE * w2 / (FIBRE**2 + w2**2)) ** 2
    assert fiber_at(fibre_pair(mfd=2 * w2), src)["coupling"] == pytest.approx(expect, abs=1e-6)


def test_a_tilted_fibre_couples_as_exp_of_the_tilt():
    # A face turned by theta about its centre, at the matched waist: exp(-(pi w theta / lambda)^2).
    theta = 0.004
    els = fibre_pair()
    els[-1]["axis"] = [math.cos(theta), math.sin(theta), 0]
    got = fiber_at(els, gaussian(FIBRE, wavelength_nm=780, rays=250))["coupling"]
    assert got == pytest.approx(math.exp(-(math.pi * FIBRE * theta / 780e-6) ** 2), abs=1e-4)


@pytest.mark.parametrize("alpha, tol", [(0.03, 2e-3), (0.1, 5e-3), (0.3, 0.015)])
def test_spherical_aberration_costs_its_closed_form(alpha, tol):
    # The pupil phase alpha t^2 (t = 2 r^2 / w^2) against the mode matched to the paraxial focus couples
    # |<exp(i alpha t^2)>|^2 under the beam's intensity e^-t, which the rays sample at the task's 250 rays (the field
    # needs some 2000 to resolve it). Its rms is sqrt(20) alpha rad: the focus shift the aberration brings counts.
    els, src = spherically_aberrated_fibre(alpha, 250)
    got = fiber_at(els, src)
    assert got["beam_coupling"] == pytest.approx(1, abs=1e-4)  # the plate's glass moves the focus a little
    if alpha <= 0.1:  # stronger, the plate's own refraction adds to it
        assert (2 * math.pi * got["aberration_waves"]) ** 2 == pytest.approx(20 * alpha**2, rel=0.1)
    assert got["coupling"] == pytest.approx(spherical_closed_form(alpha), abs=tol)


def test_a_strong_aberration_is_said_to_be_rough():
    els, src = spherically_aberrated_fibre(1.0, 250)
    got = fiber_at(els, src)
    assert got["rough"] and got["aberration_waves"] > 0.25
    assert got["coupling"] == pytest.approx(spherical_closed_form(1.0), abs=0.03)  # 0.36


def test_a_matched_beam_cut_by_an_aperture_couples_the_share_that_passes():
    # A matched beam cut at radius a where it is w wide passes T = 1 - exp(-2 a^2 / w^2) of its power, and that light
    # is the mode's own: it couples T of what arrives (the field gives the same within its edge error).
    w1 = 780e-6 * 25 / (math.pi * FIBRE)  # the collimated beam between the lenses
    a = 1.0 * w1
    els = fibre_pair()
    els.insert(1, {"name": "stop", "type": "block", "position": [50, 0, 0], "axis": [1, 0, 0],
                   "aperture": {"annulus": [2 * a, 20]}})  # diameters
    got = fiber_at(els, gaussian(FIBRE, wavelength_nm=780, rays=2000))
    T = 1 - math.exp(-2 * a * a / (w1 * w1))
    assert "clipped_mismatch" not in got
    assert got["passed"] == pytest.approx(T, abs=0.01)
    assert got["coupling"] == pytest.approx(T, abs=0.01)


def test_a_paraxial_coupling_traces_no_field_and_a_handful_of_rays():
    data = {"sources": [gaussian(FIBRE, wavelength_nm=780, rays=250)], "elements": fibre_pair()}
    scene = scene_from_dict(data)
    assert scene.paraxial_coupling and not needs_field(scene, ["coupling"])
    assert needs_field(scene, ["beam_diameter_mm"])
    assert rays_traced(scene, False) == 250 + 5
    hits = trace(scene, wave=False).detector_hits["fibre"]
    assert "beam_c" not in hits and hits["chief_ok"].all()
    field = scene_from_dict({**data, "coupling": {"model": "field"}})
    assert not field.paraxial_coupling and needs_field(field, ["coupling"])
    assert "chief_Q" not in trace(field).detector_hits["fibre"]


def test_the_coupling_model_must_be_one_of_two():
    with pytest.raises(SceneError, match="'paraxial'.*'field'"):
        scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780)], "elements": fibre_pair(),
                         "coupling": {"model": "exact"}})


def test_an_unrelated_polarized_source_preserves_both_chief_copies():
    from optomech import wave

    guide = gaussian(FIBRE, wavelength_nm=780, rays=250)
    other = {"name": "away", "type": "collimated", "axis": [-1, 0, 0], "position": [-10, 0, 0],
             "polarization": {"linear_deg": 40}, "wavelength_nm": 633, "diameter": 2, "rays": 10}
    scene = scene_from_dict({"sources": [other, guide], "elements": fibre_pair()})
    hits = trace(scene, wave=False).detector_hits["fibre"]
    assert set(hits["pol_copy"]) == {0, 1}
    assert hits["chief_ok"].all()
    assert wave.total_coupling(hits)[0] == pytest.approx(1, abs=1e-6)


def _fibre_problem(elements, source):
    return {"sources": [source], "elements": elements,
            "optimize": {"variables": [{"of": "fibre", "vary": "x", "range": 0.1}],
                         "targets": [{"at": "fibre", "measure": "coupling"}]}}


def test_a_rough_paraxial_objective_warns_about_the_field_in_the_report():
    import yaml

    from optomech import summarize
    from optomech.optimize.solver import optimize, optimize_dict

    data = _fibre_problem(*spherically_aberrated_fibre(1.0, 250))
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene), collisions="primitives")
    fiber = report["detectors"]["fibre"]["fiber"]
    assert fiber["rough"] and fiber["model"] == "field"
    assert abs(fiber["coupling"] - fiber["paraxial_coupling"]) > 0.1
    assert any("rough" in msg and "paraxial_coupling" in msg for msg in report["diagnostics"])
    for result, _ in (optimize_dict(data, max_iterations=0, summarize=False),
                      optimize(yaml.safe_dump(data), max_iterations=0)):
        target, = result["targets"]
        assert target["model"] == "paraxial" and target["rough"]
        assert target["value"] == pytest.approx(fiber["paraxial_coupling"], abs=1e-6)
        assert any("rough" in msg and "field coupling" in msg and "paraxial objective" in msg
                   for msg in result["diagnostics"])
    data["coupling"] = {"model": "field"}
    result, _ = optimize_dict(data, max_iterations=0, summarize=False)
    target, = result["targets"]
    assert "rough" not in target and target["value"] == pytest.approx(fiber["coupling"], abs=1e-6)
    assert not any("paraxial objective" in msg for msg in result["diagnostics"])


def test_a_cut_leaving_too_few_rays_skips_the_fit_with_a_warning():
    from optomech import summarize
    from optomech.optimize.solver import optimize_dict

    elements, src = spherically_aberrated_fibre(1.0, 200)
    elements.insert(0, {"name": "stop", "type": "block", "position": [10, 0, 0], "axis": [1, 0, 0],
                        "aperture": {"annulus": [0.8, 20]}})
    data = _fibre_problem(elements, src)
    scene = scene_from_dict(data)
    res = trace(scene, wave=False)
    count = int((res.detector_hits["fibre"]["power"] > 0).sum())
    assert 0 < count < 8
    report = summarize(scene, res, collisions="primitives")
    fiber = report["detectors"]["fibre"]["fiber"]
    assert fiber["aberration_waves"] is None and fiber["insufficient_fit_rays"] == count
    assert fiber["coupling"] == pytest.approx(fiber["beam_coupling"] * fiber["passed"], abs=2e-6)
    result, _ = optimize_dict(data, max_iterations=0, summarize=False)
    target, = result["targets"]
    assert target["insufficient_fit_rays"] == count and target["model"] == "paraxial"
    for out in (report, result):
        assert any("aberration" in msg and "8 illuminated rays" in msg for msg in out["diagnostics"])


def test_only_illuminated_rows_constrain_the_aberration_fit():
    from optomech.analysis.report import fiber_report

    data = _fibre_problem(*spherically_aberrated_fibre(1.0, 250))
    hits = trace(scene_from_dict(data), wave=False).detector_hits["fibre"]
    hits["power"][7:] = 0
    got = fiber_report(hits)
    assert got["insufficient_fit_rays"] == 7 and got["aberration_waves"] is None
    hits["power"][7] = 0.01
    got = fiber_report(hits)
    assert "insufficient_fit_rays" not in got and got["aberration_waves"] is not None
    # A steep apodizer leaves many nonzero tails but just one resolved sample.
    hits["power"][1:] = 1e-100
    got = fiber_report(hits)
    assert got["rank_deficient_fit"] and got["aberration_waves"] is None
    assert got["coupling"] == pytest.approx(got["beam_coupling"] * got["passed"], abs=2e-6)
