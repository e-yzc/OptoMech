"""A filter's transmission_profile in the scene: its forms, what is refused and how, and how it is packed."""

import math

import numpy as np
import pytest

from optomech import SceneError, scene_from_dict
from optomech.engine import kernels as K
from optomech.scene import PROFILE_SAMPLES_MAX, TransmissionProfile


def scene(profile, **kw):
    f = {"name": "F", "type": "filter", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
         "transmittance": 0.9, "transmission_profile": profile, **kw}
    src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 4,
           "wavelength_nm": 633, "rays": 10}
    return scene_from_dict({"sources": [src], "elements": [f]})


@pytest.mark.parametrize("profile, words", [
    ({"gauss": {"radius": 1}}, "must be a mapping of one form"),
    ({"gaussian": {"radius": 1}, "table": {"r_mm": [0, 1], "t": [1, 0]}}, "must be a mapping of one form"),
    ({"gaussian": {"radius": -1}}, "'radius' is the profile's 1/e^2 radius in mm"),
    ({"gaussian": {"radius": 1, "order": 4}}, "takes exactly ['radius']"),
    ({"super_gaussian": {"radius": 1, "order": 0}}, "'order' is the power of r / radius"),
    ({"inverse_gaussian": {"radius": 1, "floor": 1.0}}, "'floor' is the transmission on the axis"),
    ({"table": {"r_mm": [0, 2, 1], "t": [1, 0.5, 0]}}, "0 or more and rising"),
    ({"table": {"r_mm": [0, 1], "t": [1, 1.5]}}, "power transmissions from 0 to 1"),
    ({"table": {"r_mm": [0, 1, 2], "t": [1, 0]}}, "one value each per sample"),
    ({"table": {"r_mm": list(range(PROFILE_SAMPLES_MAX + 1)), "t": [0.5] * (PROFILE_SAMPLES_MAX + 1)}},
     f"2 to {PROFILE_SAMPLES_MAX} finite numbers"),
])
def test_profile_mistakes_are_refused_with_what_to_change(profile, words):
    with pytest.raises(SceneError, match="element 'F': 'transmission_profile'") as e:
        scene(profile)
    assert words in str(e.value)


def test_a_reflecting_filter_takes_no_profile():
    with pytest.raises(SceneError, match="drop it or 'reflects: true'"):
        scene({"gaussian": {"radius": 1}}, reflects=True)


def test_other_elements_take_no_profile():
    src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 4,
           "wavelength_nm": 633, "rays": 10}
    m = {"name": "M", "type": "mirror", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
         "transmission_profile": {"gaussian": {"radius": 1}}}
    with pytest.raises(SceneError, match="transmission_profile"):
        scene_from_dict({"sources": [src], "elements": [m]})


def test_forms_are_kept_and_packed_where_the_kernels_read_them():
    sc = scene({"super_gaussian": {"radius": 3, "order": 8}})
    assert sc.surfaces[0].profile == TransmissionProfile("super_gaussian", 3.0, 8.0)
    sf, si, sa, *_ = K.pack_geometry(sc.traced_surfaces, [])
    assert (si[0, K.I_PROF], sf[0, K.PR_W], sf[0, K.PR_B]) == (K.PROFILE["super_gaussian"], 3.0, 8.0)
    sc = scene({"table": {"r_mm": [0, 1, 2.5], "t": [1, 0.4, 0]}})
    sf, si, sa, *_ = K.pack_geometry(sc.traced_surfaces, [])
    assert (si[0, K.I_PROF], si[0, K.I_NPROF]) == (K.PROFILE["table"], 3)
    assert sa[0, :6].tolist() == [0, 1, 2.5, 1, 0.4, 0] and si[0, K.I_NASPH] == si[0, K.I_NPHASE] == 0
    # without a profile nothing is packed: the columns stay zero
    plain = scene(None)
    sf, si, sa, *_ = K.pack_geometry(plain.traced_surfaces, [])
    assert si[0, K.I_PROF] == si[0, K.I_NPROF] == 0 and sf[0, K.PR_W] == sf[0, K.PR_B] == 0 and sa.shape[1] == 1


def test_the_numpy_profile_and_its_scale():
    g = TransmissionProfile("gaussian", 2.0)
    assert g.at([0, 2]) == pytest.approx([1, math.exp(-2)])
    # 1 / max |dT/dr| = w sqrt(e) / 2 for a gaussian (the steepest point is r = w / 2)
    assert g.scale_mm == pytest.approx(2.0 * math.sqrt(math.e) / 2, rel=1e-5)
    inv = TransmissionProfile("inverse_gaussian", 2.0, 0.25)
    r1 = 2.0 * math.sqrt(math.log(4) / 2)  # where it reaches 1
    assert inv.at([0, r1, 2 * r1]) == pytest.approx([0.25, 1, 1])
    t = TransmissionProfile("table", r_mm=(0.0, 1.0, 3.0), t=(1.0, 0.5, 0.0))
    assert t.at(np.array([0.5, 2.0, 9.0])) == pytest.approx([0.75, 0.25, 0.0])
    assert t.scale_mm == pytest.approx(2.0)
