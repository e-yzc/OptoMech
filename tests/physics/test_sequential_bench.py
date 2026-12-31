"""Sequential singlets on the native bench against the thick-lens equation and paraxial defocus."""

import json
import math

import pytest
import yaml

from optomech import scene_from_dict, trace
from optomech.analysis.report import detector_report
from optomech.scene.sequential import prescription_from_dict
from optomech.sequential.bench import to_bench
from optomech.sequential.design import PreparedPrescription, prescription_data
from optomech.sequential.model import Lens, Prescription


@pytest.mark.parametrize("strategy", ["active-set", "trust-region"])
def test_even_asphere_marginal_ray_and_coefficient_fit(strategy):
    # Flip a paraboloid with an A4 departure onto the back of a plano lens.
    # The entrance face then leaves each ray at its original pupil radius.
    lens = dict(name="L", r1=50., r2=".inf", thickness=4., diameter=12., material=1.5, gap_after=90.,
                conic1=-1., asphere1=[-1.e-6], flip=True)
    variables = [dict(of="L", vary="asphere2.A4", bounds=[-1.e-5, 1.e-5]),
                 dict(of="L", vary="gap_after", bounds=[85., 110.])]
    spec = prescription_from_dict(dict(kind="sequential", name="asphere", lenses=[lens],
                                       wavelengths_nm=[550.], entrance_pupil_mm=10., optimize=dict(variables=variables)))
    prepared = PreparedPrescription(spec, rays=257)
    row = prepared.trace(detailed=True)["by_source"]["source_1"]["rays"][-1]
    r = 5.
    sag = -r*r/100 + 1.e-6*r**4
    normal = math.atan(-r/50 + 4.e-6*r**3)
    angle = math.asin(1.5*math.sin(normal)) - normal
    assert math.hypot(*row[:2]) == pytest.approx(r+(90-sag)*math.tan(angle), abs=1e-11)
    assert row[6] == pytest.approx(12+1.5*(4+sag)+(90-sag)/math.cos(angle), abs=1e-11)
    solved, report = prepared.optimize(strategy=strategy)
    assert prescription_from_dict(prescription_data(solved)) == solved
    assert solved.lenses[0].asphere2 != spec.lenses[0].asphere2
    rms = PreparedPrescription(solved, rays=257).trace()["by_source"]["source_1"]["rms_radius_mm"]
    assert rms < 1e-4
    assert rms**2 == pytest.approx(report["merit"], rel=1e-8, abs=1e-18)


def test_thick_lens_back_focus_and_defocused_spot():
    r1, r2, t, n = 40.0, -60.0, 7.0, 1.5
    efl = 1 / ((n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2)))
    bfl = efl * (1 - (n - 1) * t / (n * r1))
    # A small pupil isolates the paraxial limit. Put the detector 10 mm before focus so a mistake
    # in the vertex convention would change both the shift to best focus and the observed spot.
    gap = bfl - 10
    spec = Prescription("singlet", (Lens("L", r1, r2, t, 20, n, gap),), (633.0,), 0.02)
    scene = scene_from_dict(yaml.safe_load(yaml.safe_dump(to_bench(spec))))
    assert scene.elements[-1].position[0] == pytest.approx(t + gap)
    det = detector_report(trace(scene).detector_hits["image"])
    assert det["rays"] == scene.sources[0].rays
    assert gap + det["best_focus_shift_mm"] == pytest.approx(bfl, abs=1e-4)
    # A uniformly filled disk of radius a has RMS radius a / sqrt(2).
    rms = spec.entrance_pupil_mm / (2 * math.sqrt(2)) * (bfl - gap) / efl
    assert det["rms_radius_mm"] == pytest.approx(rms, rel=0.01)


def test_two_lenses_flat_faces_and_multiple_wavelengths():
    spec = Prescription("pair", (
        Lens("image", -40.0, math.inf, 3, 10, "N-BK7", 8),
        Lens("source_1", math.inf, -30.0, 5, 14, 1.5, 60),
    ), (486.1, 656.3), 4)
    data = to_bench(spec)
    json.dumps(data, allow_nan=False)
    assert [el["position"][0] for el in data["elements"]] == [1.5, 13.5, 76]
    assert [s["wavelength_nm"] for s in data["sources"]] == list(spec.wavelengths_nm)
    assert [s["power"] for s in data["sources"]] == [0.5, 0.5]
    assert [s["diameter"] for s in data["sources"]] == [4, 4]
    scene = scene_from_dict(data)
    hits = trace(scene).detector_hits[scene.elements[-1].name]
    assert hits["power"].size == sum(s.rays for s in scene.sources)
