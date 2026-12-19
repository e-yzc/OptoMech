"""Cemented lenses against the paraxial focus of their faces, achromatism, the cemented face's Fresnel step."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, run

from optomech import SceneError, scene_from_dict
from optomech.parts.materials import refractive_index

# ---- cemented lenses: glasses face to face, written radii / thicknesses / materials

DOUBLET = {"name": "D", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
           "radii": [62.75, -45.71, -128.23], "thicknesses": [4.0, 2.5], "materials": ["N-BK7", "SF5"]}


def _paraxial(radii, thicknesses, indices):
    """Focal length and back focal length (from the last vertex) of faces in air, by ray-transfer matrices."""
    n = [1.0, *indices, 1.0]
    m = np.eye(2)
    for i, r in enumerate(radii):
        power = 0.0 if math.isinf(r) else (n[i + 1] - n[i]) / r
        m = np.array([[1.0, 0.0], [-power / n[i + 1], n[i] / n[i + 1]]]) @ m
        if i < len(thicknesses):
            m = np.array([[1.0, thicknesses[i]], [0.0, 1.0]]) @ m
    return -1 / m[1, 0], -m[0, 0] / m[1, 0]


@pytest.mark.parametrize("wavelength_nm", [486.1, 587.6, 656.3])
def test_cemented_doublet_focuses_where_its_three_faces_put_the_paraxial_focus(wavelength_nm):
    idx = [float(refractive_index(m, wavelength_nm / 1000)) for m in DOUBLET["materials"]]
    f, bfl = _paraxial(DOUBLET["radii"], DOUBLET["thicknesses"], idx)
    source = {**CHIEF_ONLY, "position": [-50, 0, 0], "diameter": 0.2, "rays": 60, "wavelength_nm": wavelength_nm}
    out = run([DOUBLET, det(3.25 + bfl)], source=source)
    d = out["detectors"]["det"]
    # A 0.2 mm beam is paraxial: the rays meet at the paraxial focus to well under a nanometre.
    assert d["rms_radius_mm"] < 1e-7 and abs(d["best_focus_shift_mm"]) < 1e-3
    assert d["divergence_rms_mrad"] == pytest.approx(1000 * 0.1 / f / math.sqrt(2), rel=0.02)


def test_cemented_doublet_is_achromatic_where_a_singlet_is_not():
    def bfl(element, wl):
        mats = element.get("materials") or [element["material"]]
        radii = element.get("radii") or [element["r1"], element["r2"]]
        ts = element.get("thicknesses") or [element["thickness"]]
        return _paraxial(radii, ts, [float(refractive_index(m, wl / 1000)) for m in mats])[1]
    singlet = {"r1": 51.5, "r2": math.inf, "thickness": 3.6, "material": "N-BK7"}
    assert abs(bfl(DOUBLET, 486.1) - bfl(DOUBLET, 656.3)) < 0.15  # blue and red within 0.15 mm of each other
    assert abs(bfl(singlet, 486.1) - bfl(singlet, 656.3)) > 1.4   # the singlet of the same focal length: 1.5 mm
    # That the tracer puts each colour at its own paraxial focus (to 1e-3 mm, so their difference to 2e-3) is
    # test_cemented_doublet_focuses_where_its_three_faces_put_the_paraxial_focus at 486.1 and 656.3 nm.


def test_two_cemented_glasses_of_one_kind_are_the_singlet():
    # A cemented face between the same glass on both sides refracts nothing and reflects nothing.
    single = {"name": "L", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
              "r1": 60.0, "r2": -80.0, "thickness": 6.0, "material": "N-BK7"}
    split = {**{k: v for k, v in single.items() if k not in ("r1", "r2", "thickness", "material")},
             "radii": [60.0, 35.0, -80.0], "thicknesses": [2.5, 3.5], "materials": ["N-BK7", "N-BK7"]}
    source = {**CHIEF_ONLY, "position": [-50, 0, 0], "diameter": 15, "rays": 200}
    a, b = (run([lens, det(80)], source=source)["detectors"]["det"] for lens in (single, split))
    for key in ("power", "rms_radius_mm", "mean_opl_mm", "divergence_rms_mrad"):
        assert a[key] == pytest.approx(b[key], rel=1e-12, abs=1e-12), key


def test_cemented_face_reflects_by_the_fresnel_formula_between_its_two_glasses():
    n1, n2 = (float(refractive_index(m, 0.5876)) for m in DOUBLET["materials"])
    r = lambda a, b: ((a - b) / (a + b)) ** 2  # noqa: E731
    out = run([DOUBLET, det(60)], source={**CHIEF_ONLY, "position": [-50, 0, 0]})
    assert out["detectors"]["det"]["power"] == pytest.approx((1 - r(1, n1)) * (1 - r(n1, n2)) * (1 - r(n2, 1)), rel=1e-6)
    # A coating is on the faces that meet air; the cemented face keeps its (small) Fresnel reflection.
    coated = {**DOUBLET, "ar_reflectance": 0.005}
    out = run([coated, det(60)], source={**CHIEF_ONLY, "position": [-50, 0, 0]})
    assert out["detectors"]["det"]["power"] == pytest.approx(0.995 * (1 - r(n1, n2)) * 0.995, rel=1e-6)


def test_a_flipped_doublet_is_the_doublet_turned_round():
    flipped = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [{**DOUBLET, "flip": True}]}).elements[0]
    assert [s.curvature for s in flipped.surfaces] == pytest.approx([1 / 128.23, 1 / 45.71, -1 / 62.75])
    assert [(s.material_before, s.material_after) for s in flipped.surfaces] == [
        ("air", "SF5"), ("SF5", "N-BK7"), ("N-BK7", "air")]
    assert [s.origin[0] for s in flipped.surfaces] == pytest.approx([-3.25, -0.75, 3.25])
    # Turned round and lit from the other side it is the same lens: the same focus.
    idx = [float(refractive_index(m, 0.5876)) for m in DOUBLET["materials"]]
    bfl = _paraxial(DOUBLET["radii"], DOUBLET["thicknesses"], idx)[1]
    source = {**CHIEF_ONLY, "position": [50, 0, 0], "axis": [-1, 0, 0], "diameter": 0.2, "rays": 60}
    out = run([{**DOUBLET, "flip": True}, det(-3.25 - bfl, axis=(-1, 0, 0))], source=source)
    assert out["detectors"]["det"]["rms_radius_mm"] < 1e-7


@pytest.mark.parametrize("change, words", [
    ({"r1": 50.0}, "both"),
    ({"thicknesses": [4.0]}, "one fewer"),
    ({"materials": ["N-BK7", "unobtainium"]}, "unobtainium"),
    ({"conic1": -1.0}, "one glass"),
    ({"thicknesses": [0.5, 2.5]}, "glass 1"),
    ({"thicknesses": [4.0, -1]}, "positive"),
])
def test_cemented_lens_mistakes_are_refused_with_what_to_change(change, words):
    with pytest.raises(SceneError, match=words):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [{**DOUBLET, **change}]})


def test_a_lens_without_its_prescription_says_both_ways_to_write_one():
    with pytest.raises(SceneError, match="radii"):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [
            {"name": "L", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 25.4, "r1": 50.0}]})
