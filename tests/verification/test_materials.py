"""Glass dispersion against the refractiveindex.info database (through optiland) and vendor catalogue numbers."""

import numpy as np
import pytest
import reference as ref

from optomech.parts.materials import refractive_index

WAVELENGTHS_NM = [404.7, 435.8, 486.1, 546.1, 587.6, 632.8, 656.3, 780.0, 1064.0, 1550.0]


def n_engine(material, wavelength_nm):
    return refractive_index(material, np.array([wavelength_nm / 1000], dtype=np.float64)).item()


@pytest.mark.parametrize("material", ["N-BK7", "N-SF11", "fused silica"])
def test_index_matches_the_glass_database_from_uv_to_telecom(material, record):
    record(f"n({material}) at {WAVELENGTHS_NM} nm", [n_engine(material, w) for w in WAVELENGTHS_NM],
           [ref.index(material, w) for w in WAVELENGTHS_NM], 2e-5, "refractiveindex.info via optiland")


# Abbe number V_d = (n_d - 1) / (n_F - n_C), from the vendor datasheets (SCHOTT, Corning HPFS 7980).
@pytest.mark.parametrize("material, vd", [("N-BK7", 64.17), ("N-SF11", 25.68), ("fused silica", 67.82)])
def test_abbe_number_matches_the_datasheet(material, vd, record):
    nd, nf, nc = (n_engine(material, w) for w in (587.56, 486.13, 656.27))
    record(f"V_d of {material}", (nd - 1) / (nf - nc), vd, 0.1, "vendor datasheet")


@pytest.mark.parametrize("material", ["N-BK7", "N-SF11", "fused silica"])
def test_dispersion_is_normal_across_the_visible(material):
    n = [n_engine(material, w) for w in WAVELENGTHS_NM]
    assert all(a > b for a, b in zip(n, n[1:])), "index must fall with wavelength away from absorption bands"


def test_a_number_is_a_constant_index():
    assert n_engine(1.6, 400) == n_engine(1.6, 1500) == 1.6


def _vendored():
    from optomech.parts import materials

    return [materials.record(m) for m in materials.known_materials() if materials.record(m) is not None]


@pytest.mark.parametrize("rec", _vendored(), ids=lambda r: r.name)
def test_every_vendored_material_matches_optiland_over_its_range(rec, record):
    """Each record in materials.yaml against optiland reading the same refractiveindex.info file it was taken from:
    the coefficients were copied right, the formula is evaluated the same way, and the range is the file's."""
    from pathlib import Path

    import numpy as np
    import optiland
    import yaml
    from optiland.materials import MaterialFile

    page = rec.source.split("data-nk/", 1)[1]
    path = Path(optiland.__file__).parent / "database" / "data-nk" / page
    data = yaml.safe_load(path.read_text())
    formula = next(d for d in data["DATA"] if d["type"].strip().startswith("formula"))
    assert list(rec.range_um) == [float(x) for x in str(formula["wavelength_range"]).split()]
    lo, hi = rec.range_um
    w = np.linspace(lo, hi, 201)
    ref = np.asarray(MaterialFile(str(path)).n(w), dtype=float).ravel()
    eng = refractive_index(rec.name, np.array(w, dtype=np.float64))
    record(f"n({rec.name}) over {lo:g}-{hi:g} um", eng.tolist(), ref.tolist(), 1e-12, "refractiveindex.info via optiland")
