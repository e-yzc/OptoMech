"""Compare scalar FFT diffraction against an independently constructed singlet."""

import math
from importlib.metadata import version

import numpy as np
import pytest

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System


@pytest.mark.parametrize("gap", [98.0, 99.0])
def test_scalar_fft(gap, record):
    pytest.importorskip("optiland")
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.psf.fft import ScalarFFTPSF

    lens = Optic()
    lens.surfaces.add(index=0, thickness=math.inf)
    lens.surfaces.add(index=1, radius=50, thickness=3, material=IdealMaterial(1.5), is_stop=True)
    lens.surfaces.add(index=2, thickness=gap)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 4.0)
    lens.fields.set_type("angle")
    lens.fields.add(x=0.0, y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    # Both transforms place the pupil across 128 intervals in a 288 grid.
    ref = ScalarFFTPSF(lens, (0.0, 0.0), 0.55, num_rays=129, grid_size=288)
    target = np.asarray(ref.psf)
    system = System(
        "PCX",
        4.0,
        [550.0],
        [
            Face(thickness=math.inf),
            Face(stop=True, radius=50, thickness=3, material=1.5),
            Face(thickness=gap),
            Face(),
        ],
    )
    image = PreparedPrescription(system).imaging(samples=288)
    psf = np.array(image["psf_per_mm2"])
    source = f"Optiland {version('optiland')} ScalarFFTPSF"
    record(f"Strehl at {gap} mm", image["strehl"], float(target.max()) / 100.0, 0.01, source)
    core = np.s_[138:151, 138:151]
    record(f"Peak-normalized PSF core at {gap} mm", psf[core] / psf.max(), target[core] / target.max(), 0.01, source)
    # Optiland calibrates pitch from the image-space ray direction grid.
    # Our reference-sphere projection changes pitch slightly with defocus.
    # Interpolate the band-limited reference by its Fourier series so both
    # profiles are checked at identical physical positions.
    pitch_um = float(ref._get_psf_units(target)[0]) / len(target)
    record(f"Pixel pitch at {gap} mm (µm)", image["pixel_mm"] * 1000, pitch_um, 0.08, source)
    x_um = np.arange(-6, 7) * image["pixel_mm"] * 1000
    spectrum = np.fft.fft(np.fft.ifftshift(target[144] / target.max())) / len(target)
    frequency = np.fft.fftfreq(len(target), d=pitch_um)
    profile = (np.exp(2j * np.pi * np.outer(x_um, frequency)) @ spectrum).real
    record(f"Common-grid PSF profile at {gap} mm", psf[144, 138:151] / psf.max(), profile, 0.01, source)
