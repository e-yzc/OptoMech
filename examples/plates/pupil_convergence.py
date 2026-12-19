"""Compare fixed-radius energy and full-grid second moments as sampling changes.

Run with uv run --extra wave python examples/plates/pupil_convergence.py.
"""

import json
import math
from pathlib import Path

import numpy as np

from optomech import load_scene, trace
from optomech.analysis.diffraction import focus
from optomech.analysis.pupil import sample_pupil


def sweep():
    scene = load_scene(Path(__file__).with_name("pupil.yaml"))
    result = trace(scene, wave=True, record_segments=False)
    masks = {"clear": {}, "slit": {"slit_mm": (1, 4)}, "circle": {"diameter_mm": 2}}
    for n in (64, 128, 256):
        p = sample_pupil(scene, result, "pupil", source="green", width_mm=8, samples=n)
        for padding in ((4, 8) if n == 128 else (4,)):
            for name, stop in masks.items():
                image = focus(p.field, pitch_mm=p.pitch_mm, wavelength_nm=p.wavelength_nm,
                              focal_length_mm=100, padding=padding, **stop)
                line = image.irradiance.sum(axis=0)
                x = image.axis_mm
                centre = np.average(x, weights=line)
                variance = np.average((x - centre)**2, weights=line)
                yield dict(mask=name, samples=n, padding=padding, half_window_mm=-x[0],
                           transmission=image.transmitted_power/image.input_power,
                           energy_fraction_20um=image.encircled_energy(.02),
                           rms_x_um=1000 * math.sqrt(variance))


if __name__ == "__main__":
    print(json.dumps(list(sweep()), indent=2))
