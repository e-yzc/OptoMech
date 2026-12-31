"""Test the polynomial powers on a real Optiland geometry after interchange."""

import math
from pathlib import Path

import pytest

from optomech.sequential.exchange import convert


@pytest.mark.parametrize("suffix", [".seq", ".zmx"])
def test_vendor_asphere_sag_in_optiland(tmp_path, suffix):
    io = pytest.importorskip("optiland.fileio")
    vendor = tmp_path / ("doublet" + suffix)
    dest = tmp_path / "doublet.json"
    convert(Path("examples/sequential/doublet.yaml"), vendor, strict=True)
    convert(vendor, dest, strict=True)
    direct = io.load_codev_file if suffix == ".seq" else io.load_zemax_file
    surfaces = [optic.surfaces[4].geometry for optic in (io.load_optiland_file(str(dest)), direct(str(vendor)))]
    for r in (0.25, 2.5, 5.0):
        conic = r**2 / (-80 * (1 + math.sqrt(1 - 0.5 * (r / 80) ** 2)))
        expected = conic + 1e-7 * r**4 - 2e-10 * r**6
        for surface in surfaces:
            assert float(surface.sag(r, 0.0)) == pytest.approx(expected, abs=1e-14)
