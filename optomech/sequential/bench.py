"""Place air-spaced singlets and an on-axis collimated pupil in a native bench scene."""

from __future__ import annotations

import math

from .model import Prescription


def to_bench(spec: Prescription) -> dict:
    """Return editable scene data in mm, with the first front vertex at the origin and light along +x.

    Each gap runs from a rear vertex to the next front vertex, or to the sensor for the final gap.
    Lens positions in a bench are vertex midpoints. Radius signs already agree with the bench convention.

    Parallel rays keep the same pupil diameter in air. Launch one first-lens diameter upstream (at
    least 1 mm) to clear even a concave front face. This extra air path counts towards the reported OPL.
    Each wavelength gets equal power, totalling one. The round sensor spans the largest optic or twice
    the final gap, whichever is larger. Enlarge it for very divergent light.
    """
    names = {lens.name for lens in spec.lenses}

    def unique(name: str) -> str:
        while name in names:
            name += "_"
        names.add(name)
        return name

    launch = -max(1.0, spec.lenses[0].diameter)
    sources = [
        {"name": unique(f"source_{i}"), "type": "collimated", "position": [launch, 0, 0], "axis": [1, 0, 0],
         "wavelength_nm": wavelength, "power": 1.0 / len(spec.wavelengths_nm), "diameter": spec.entrance_pupil_mm}
        for i, wavelength in enumerate(spec.wavelengths_nm, start=1)
    ]
    elements: list[dict] = []
    front = 0.0
    for lens in spec.lenses:
        elements.append({
            "name": lens.name, "type": "lens", "axis": [1, 0, 0],
            "position": [front + lens.thickness / 2, 0, 0],
            "r1": ".inf" if math.isinf(lens.r1) else lens.r1,
            "r2": ".inf" if math.isinf(lens.r2) else lens.r2,
            "thickness": lens.thickness, "diameter": lens.diameter, "material": lens.material,
        })
        front += lens.thickness + lens.gap_after
    diameter = max(max(lens.diameter for lens in spec.lenses), 2 * spec.lenses[-1].gap_after)
    elements.append({"name": unique("image"), "type": "detector", "axis": [1, 0, 0],
                     "position": [front, 0, 0], "diameter": diameter})
    return {"name": spec.name, "sources": sources, "elements": elements}
