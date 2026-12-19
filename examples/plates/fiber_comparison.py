"""Compare an axial scan with independent full-field traces on the bundled singlet."""

import json
from pathlib import Path

import yaml

from optomech import scene_from_dict, trace, wave
from optomech.analysis.axisymmetric import fiber_scan
from optomech.scene import set_rays


def compare():
    data = yaml.safe_load(Path(__file__).with_name("fiber_scan.yaml").read_text())
    scene = scene_from_dict(data)
    offsets = [i / 100 for i in range(-6, 7)]
    scans = [fiber_scan(scene, "fiber", src.name, offsets) for src in scene.sources]
    face = data["elements"][1]["position"]
    initial = face[0]
    rows = []
    for i, dz in enumerate(offsets):
        face[0] = initial + dz
        trial = scene_from_dict(data)
        rays = trace(trial, wave=False, record_segments=False).detector_hits["fiber"]
        paraxial = wave.paraxial.path_couplings(rays)
        set_rays(trial, 4600)
        hits = trace(trial.without_couplings(), wave=True, record_segments=False).detector_hits["fiber"]
        for scan, approx, group in zip(scans, paraxial, wave.groups(hits), strict=True):
            full = float(wave.coupling(group, wave.mode_radius(hits, group)))
            rows.append(dict(offset_mm=dz, wavelength_nm=scan["wavelength_nm"],
                             angular=scan["samples"][i]["coupling"], paraxial=float(approx["coupling"]),
                             field=full, expansion_error_rad=float(wave.expansion_error(group))))
    return rows


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
