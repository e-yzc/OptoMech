"""Full two-column Jones transfer against Optiland's per-ray 3D propagation matrix."""

import engine
import numpy as np
from test_polarization_vs_optiland import LOSSLESS_BK7, WL, _optiland_rays

from optomech import scene_from_dict
from optomech.analysis.jones import jones_pupil


def test_biconvex_jones_pupil(record):
    starts = [(0, 0, 0), (0, 5, 0), (0, 0, -6), (0, 4, 4), (0, -7, 3), (0, 8, -8)]
    faces = [(16., 40., LOSSLESS_BK7), (24., -40., "air")]
    transfer, flux, k = _optiland_rays(faces, 60, starts, [(1, 0, 0)] * len(starts))
    # Launch H,V along world y,z. Rotate the output field (transverse to k)
    # to the detector's +x normal along the shorter arc and read y,z again.
    field = transfer[:, :, 1:]
    transverse = field[:, 1:] - k[:, 1:, None] * field[:, :1] / (1 + k[:, 0, None, None])
    expected = np.sqrt(flux[:, None, None]) * transverse

    source = dict(name="src", type="rays", axis=[1, 0, 0], position=[0, 0, 0], wavelength_nm=WL,
                  launch=[dict(offset=[y, z, 0], direction=[0, 0, 1]) for _, y, z in starts])
    lens = engine.lens("L", 20, 40, -40, 8, diameter=30)
    scene = scene_from_dict(dict(sources=[source], elements=[lens, engine.detector(60)]))
    pupil = jones_pupil(scene, "src", "det")
    assert pupil.present.all()
    record("N-BK7 Jones pupil, real", pupil.matrix.real, expected.real, 1e-12, "optiland")
    record("N-BK7 Jones pupil, imaginary", pupil.matrix.imag, expected.imag, 1e-12, "optiland")
