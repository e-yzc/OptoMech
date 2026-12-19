"""Optiland adapter checked against paraxial powers and a uniform pupil's second moment."""

import importlib.util
import json
import math
from dataclasses import replace

import pytest

from optomech.parts.materials import refractive_index
from optomech.sequential.model import Lens, Prescription
from optomech.sequential.optiland import analyze

pytestmark = pytest.mark.skipif(importlib.util.find_spec("optiland") is None, reason="requires the verify group")

PLANO = Lens("L", 50.0, math.inf, 3.0, 10.0, 1.5, 98.0)


def test_singlet_colour_and_fixed_plane(record):
    lens = replace(PLANO, material="N-BK7")
    spec = Prescription("singlet", (lens,), (486.1, 656.3), 4.0)
    out = analyze(spec)
    assert out["backend"] == "optiland" and out["version"]
    assert [row["wavelength_nm"] for row in out["wavelengths"]] == list(spec.wavelengths_nm)
    for row in out["wavelengths"]:
        nm = row["wavelength_nm"]
        n = float(refractive_index(lens.material, nm / 1000))
        f = lens.r1 / (n - 1)
        record(f"{nm} nm EFL", row["effective_focal_length_mm"], f, 1e-10)
        record(f"{nm} nm BFL", row["back_focal_length_mm"], f - lens.thickness / n, 1e-10)
    # Moving the image plane by 10 mm defocuses this f/25 lens by ~0.2 mm at the pupil rim.
    focused = analyze(Prescription("focus", (PLANO,), (500.0,), 4.0))["wavelengths"][0]
    shifted = analyze(Prescription("shift", (replace(PLANO, gap_after=108.0),), (500.0,), 4.0))["wavelengths"][0]
    assert focused["rms_spot_radius_mm"] < 0.001
    assert shifted["rms_spot_radius_mm"] == pytest.approx(0.2 / math.sqrt(2), abs=0.001)


def test_two_air_spaced_singlets(record):
    # Each powered face has power 1/100. Reduced separation = 3/1.5 + 8 = 10 mm.
    spec = Prescription("pair", (replace(PLANO, name="A", gap_after=8.0), PLANO), (550.0,), 4.0)
    row = analyze(spec)["wavelengths"][0]
    record("pair EFL", row["effective_focal_length_mm"], 1 / 0.019, 1e-10)
    record("pair BFL", row["back_focal_length_mm"], 0.9 / 0.019 - 2, 1e-10)


def test_flat_windows_crop_the_pupil(record):
    # A 4 mm second window passes 1/4 of an 8 mm pupil. Uniform disc RMS = radius / sqrt(2).
    first = replace(PLANO, r1=math.inf)
    second = replace(first, name="B", diameter=4.0)
    out = analyze(Prescription("windows", (first, second), (550.0,), 8.0))
    json.dumps(out, allow_nan=False)
    row = out["wavelengths"][0]
    assert row["effective_focal_length_mm"] is None and row["back_focal_length_mm"] is None
    record("passed pupil area", row["pupil_fraction"], 0.25, 1e-12)
    record("disc RMS", row["rms_spot_radius_mm"], math.sqrt(2), 1e-12)


def test_example_cli_to_bench(tmp_path, capsys, record):
    from pathlib import Path

    from optomech import load_scene, main, trace
    from optomech.analysis.measures import measure
    from optomech.scene import set_rays

    example = Path(__file__).parents[2] / "examples/sequential/singlet.yaml"
    out = tmp_path / "singlet.yaml"
    assert main(["sequential", str(example), "--bench", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    scene = load_scene(out)
    set_rays(scene, 20000)
    hits = trace(scene, record_segments=False).detector_hits["image"]
    assert len(report["wavelengths"]) == 3
    for row in report["wavelengths"]:
        nm = row["wavelength_nm"]
        mask = hits["wavelength_nm"] == nm
        rms = measure({k: v[mask] for k, v in hits.items()}, "rms_radius_mm")[0]
        record(f"exported spot at {nm} nm", rms, row["rms_spot_radius_mm"], 1e-6, "Optiland")
