"""Sequential singlets on the native bench against the thick-lens equation and paraxial defocus."""

import json
import math

import pytest
import yaml

from optomech import scene_from_dict, trace
from optomech.analysis.report import detector_report
from optomech.sequential.bench import to_bench
from optomech.sequential.model import Lens, Prescription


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
