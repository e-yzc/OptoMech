"""The glass and crystal data (materials.yaml) against vendor datasheets and closed forms."""

import math

import numpy as np
import pytest

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.parts import materials
from optomech.parts.materials import refractive_index

D, F, C = 0.5875618, 0.4861327, 0.6562725  # the d, F and C lines, um


def n_at(material, wavelength_um):
    return refractive_index(material, np.array([wavelength_um], dtype=np.float64)).item()


# n_d and V_d from the vendors' datasheets (SCHOTT, OHARA, CDGM, HIKARI; Corning HPFS 7980; Corning/Hellma CaF2).
DATASHEET = [
    ("N-BK7", 1.51680, 64.17), ("N-SF11", 1.78472, 25.68), ("N-SF6", 1.80518, 25.36), ("N-SF6HT", 1.80518, 25.36),
    ("N-SF5", 1.67271, 32.25), ("N-SF10", 1.72828, 28.53), ("N-SF57", 1.84666, 23.78), ("N-SF2", 1.64769, 33.82),
    ("N-SF66", 1.92286, 20.88), ("N-BAF10", 1.67003, 47.11), ("N-BAK1", 1.57250, 57.55), ("N-BAK4", 1.56883, 55.98),
    ("N-LAK22", 1.65113, 55.89), ("N-LASF9", 1.85025, 32.17), ("N-LASF44", 1.80420, 46.50), ("N-F2", 1.62005, 36.43),
    ("N-SSK8", 1.61773, 49.83), ("N-K5", 1.52249, 59.48), ("N-SK16", 1.62041, 60.32), ("N-FK51A", 1.48656, 84.47),
    ("S-BSL7", 1.51633, 64.14), ("S-LAH64", 1.78800, 47.37), ("S-TIH6", 1.80518, 25.42), ("H-K9L", 1.51680, 64.20),
    ("E-BAF11", 1.66672, 48.32), ("fused silica", 1.45846, 67.82), ("CaF2", 1.43385, 94.99),
]


@pytest.mark.parametrize("material, nd, vd", DATASHEET)
def test_index_and_abbe_number_match_the_datasheet(material, nd, vd):
    n_d, n_f, n_c = (n_at(material, w) for w in (D, F, C))
    assert n_d == pytest.approx(nd, abs=2e-5)
    assert (n_d - 1) / (n_f - n_c) == pytest.approx(vd, abs=0.02)


@pytest.mark.parametrize("name", [m for m in materials.known_materials() if materials.record(m)
                                  and materials.record(m).nd is not None])
def test_every_catalogue_glass_gives_its_own_nd_and_vd(name):
    """The catalogue's n_d and V_d, carried next to its coefficients, from the fitted formula."""
    rec = materials.record(name)
    n_d, n_f, n_c = (n_at(name, w) for w in (D, F, C))
    assert n_d == pytest.approx(rec.nd, abs=6e-5)  # some catalogues round n_d to four decimals
    assert (n_d - 1) / (n_f - n_c) == pytest.approx(rec.vd, abs=0.07)


# Infrared materials at a laser line, from vendor datasheets (II-VI ZnSe and Ge at 10.6 um).
@pytest.mark.parametrize("material, wavelength_um, n, tol", [("ZnSe", 10.6, 2.4028, 1e-4), ("Ge", 10.6, 4.0032, 5e-4)])
def test_infrared_index_matches_the_datasheet(material, wavelength_um, n, tol):
    assert n_at(material, wavelength_um) == pytest.approx(n, abs=tol)


def test_the_original_three_glasses_are_unchanged_bit_for_bit():
    """N-BK7, N-SF11 and fused silica as the engine had them before the database: the same Sellmeier sums."""
    w = np.linspace(0.37, 2.5, 997, dtype=np.float64)
    old = {"N-BK7": ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)),
           "N-SF11": ((1.73759695, 0.313747346, 1.89878101), (0.013188707, 0.0623068142, 155.23629)),
           "FUSED_SILICA": ((0.6961663, 0.4079426, 0.8974794), (0.0684043**2, 0.1162414**2, 9.896161**2))}
    for name, (b, c) in old.items():
        l2 = w * w
        n2 = np.ones_like(l2)
        for bi, ci in zip(b, c):
            n2 = n2 + bi * l2 / (l2 - ci)
        assert np.array_equal(refractive_index(name, w), np.sqrt(n2)), name


def test_dispersion_is_normal_inside_every_range():
    for name in materials.known_materials():
        rec = materials.record(name)
        if rec is None:
            continue
        lo, hi = rec.range_um
        n = refractive_index(name, np.linspace(lo, hi, 400, dtype=np.float64))
        assert np.isfinite(n).all() and (n > 1).all(), name
        # Every range lies away from absorption bands, where the index falls with wavelength.
        assert (n[1:] <= n[:-1] + 1e-12).all(), name


@pytest.mark.parametrize("given, name", [("BK7", "N-BK7"), ("n_bk7", "N-BK7"), ("nbk7", "N-BK7"), ("UVFS", "fused silica"),
                                         ("UV Fused Silica", "fused silica"), ("FUSED_SILICA", "fused silica"),
                                         ("caf2", "CaF2"), ("Silicon", "Si"), ("n-sf6ht", "N-SF6HT"), ("K9", "H-K9L"),
                                         ("Sapphire", "sapphire"), ("AIR", "air")])
def test_names_match_without_case_spaces_or_hyphens(given, name):
    assert materials.resolve(given) == name
    assert materials.is_known(given)


def test_a_bool_is_not_a_refractive_index():
    # bool is an int in Python: True must not read as n = 1
    assert not materials.is_known(True) and not materials.is_known(False)
    assert materials.is_known(1.5) and materials.is_known(2)
    for f in (materials.valid_range_um, lambda m: materials.refractive_index(m, np.array([0.5]))):
        with pytest.raises(TypeError, match="not True"):
            f(True)


def lens_scene(material, wavelength_nm=632.8):
    return {"sources": [{"name": "laser", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                         "diameter": 0.02, "wavelength_nm": wavelength_nm, "rays": 1}],
            "elements": [{"name": "W", "type": "lens", "position": [50, 0, 0], "yaw_deg": 30, "r1": math.inf,
                          "r2": math.inf, "thickness": 10, "diameter": 25, "material": material},
                         {"name": "det", "type": "detector", "position": [100, 0, 0], "axis": [1, 0, 0],
                          "diameter": 20}]}


def test_unknown_material_suggests_the_closest_names():
    with pytest.raises(SceneError, match=r"element 'W'.*unknown material 'N-SF6TH'.*Did you mean N-SF6HT"):
        scene_from_dict(lens_scene("N-SF6TH"))


def test_wavelength_outside_the_data_names_element_material_and_range():
    with pytest.raises(SceneError, match=r"element 'W': material 'N-BK7' has dispersion data for 300-2500 nm only, "
                                         r"and source 'laser' is at 10600 nm"):
        scene_from_dict(lens_scene("N-BK7", 10600))
    with pytest.raises(SceneError, match=r"material 'germanium' has dispersion data for 2000-14000 nm"):
        scene_from_dict(lens_scene("germanium", 632.8))
    scene_from_dict(lens_scene(1.5, 10600))  # a constant index holds at any wavelength


@pytest.mark.parametrize("material, wavelength_nm", [("sapphire", 532), ("CaF2", 1064), ("ZnSe", 10600), ("Si", 3000),
                                                     ("N-SF6HT", 780), ("H-K9L", 405), ("K-VC89", 633)])
def test_a_tilted_window_of_any_material_displaces_the_beam_by_snell(material, wavelength_nm):
    """The compiled engine gets its indices from the database: the displacement of a 30 deg window is Snell's."""
    scene = scene_from_dict(lens_scene(material, wavelength_nm))
    n, theta, t = n_at(material, wavelength_nm / 1000), math.radians(30), 10.0
    expected = t * math.sin(theta) * (1 - math.cos(theta) / math.sqrt(n * n - math.sin(theta) ** 2))
    d = summarize(scene, trace(scene))["detectors"]["det"]
    assert abs(d["centroid_mm"][0]) == pytest.approx(expected, abs=1e-6)  # the report rounds to 1e-6 mm


def test_the_scene_guide_lists_every_material():
    from pathlib import Path

    guide = (Path(materials.__file__).parents[1] / "scene" / "SCENE.md").read_text()
    assert "(guide/materials.md)" in guide
    index = (Path(materials.__file__).parents[1] / "scene/guide/materials.md").read_text()
    missing = [m for m in materials.known_materials() if materials.record(m) and f"| `{m}` |" not in index]
    assert not missing, f"The materials index does not name {missing}"
