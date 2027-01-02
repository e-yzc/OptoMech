"""Closed forms for coated, plane-parallel plates in air, illuminated from either side.

The coated face crosses x = 50 mm at y = 0. The substrate extends along (1, 1, 0) from it.
The axis points into a filter but out of a splitter, so both fixtures describe the same slab.
"""

import math

import pytest
from physics_bench import CHIEF_ONLY, det, gaussian

from optomech import scene_from_dict, trace
from optomech.parts.materials import refractive_index

THICKNESS = 4.0
FILTER = {"name": "F", "type": "filter", "position": [50, 0, 0], "yaw_deg": 45, "diameter": 25,
          "substrate": 1.5, "thickness": THICKNESS, "transmittance": 0.8}
SPLITTER = {**FILTER, "name": "B", "type": "beamsplitter", "yaw_deg": 225,
            "reflectance": 0.3, "transmittance": 0.6}


def _hits(plate, reverse=False, **source):
    sign = -1 if reverse else 1
    src = {**CHIEF_ONLY, "position": [100 if reverse else 0, 0, 0], "axis": [sign, 0, 0], **source}
    passed = det(0 if reverse else 100, axis=(sign, 0, 0), name="t")
    reflected = det(50, -30 * sign, axis=(0, -sign, 0), name="r")
    scene = scene_from_dict({"sources": [src], "elements": [plate, passed, reflected]})
    return trace(scene).detector_hits


def _plate_effect(n):
    """Lateral translation and OPL excess between two planes normal to the external ray.

    The segment in glass has length t/cos(b), replacing its projection along the incident
    direction in air. At normal incidence the excess reduces to (n - 1)t.
    """
    a = math.pi / 4
    b = math.asin(math.sin(a) / n)
    return THICKNESS * math.sin(a - b) / math.cos(b), THICKNESS * (n * math.cos(b) - math.cos(a))


@pytest.mark.parametrize("reverse", [False, True])
def test_filter_keeps_direction_and_acquires_a_shift_and_optical_delay(reverse):
    hits = _hits(FILTER, reverse)
    shift, delay = _plate_effect(1.5)
    assert "r" not in hits
    t = hits["t"]
    assert t["dir"][0] == pytest.approx([0, 0, 1], abs=1e-12)
    # Reversing the ray also reverses the detector's horizontal basis.
    assert t["x"] == pytest.approx([shift], abs=1e-10)
    assert t["y"] == pytest.approx([0], abs=1e-10)
    assert t["opl"] == pytest.approx([100 + delay], abs=1e-10)
    assert t["power"] == pytest.approx([0.8], abs=1e-12)


def test_named_substrate_disperses_both_shift_and_delay():
    shifts, delays = [], []
    for nm in (486.1, 656.3):
        t = _hits({**FILTER, "substrate": "N-BK7"}, wavelength_nm=nm)["t"]
        shift, delay = _plate_effect(float(refractive_index("N-BK7", nm / 1000)))
        assert t["x"][0] == pytest.approx(shift, abs=1e-10)
        assert t["opl"][0] == pytest.approx(100 + delay, abs=1e-10)
        shifts.append(t["x"][0])
        delays.append(t["opl"][0])
    assert shifts[0] > shifts[1] and delays[0] > delays[1]


@pytest.mark.parametrize("reverse", [False, True])
def test_splitter_reflection_traverses_glass_twice_only_from_the_back(reverse):
    ar = 0.02
    hits = _hits({**SPLITTER, "rear_ar_reflectance": ar}, reverse)
    shift, delay = _plate_effect(1.5)
    t, r = hits["t"], hits["r"]
    assert t["power"] == pytest.approx([0.6 * (1 - ar)], abs=1e-12)
    assert t["x"] == pytest.approx([shift], abs=1e-10)
    assert t["opl"] == pytest.approx([100 + delay], abs=1e-10)
    passes = 2 if reverse else 0
    assert r["dir"][0] == pytest.approx([0, 0, 1], abs=1e-12)
    assert r["power"] == pytest.approx([0.3 * (1 - ar) ** passes], abs=1e-12)
    assert r["x"] == pytest.approx([-passes * shift], abs=1e-10)
    assert r["opl"] == pytest.approx([80 + passes * delay], abs=1e-10)


def test_linear_polarization_survives_both_faces_of_the_splitter():
    hits = _hits(SPLITTER, polarization={"linear_deg": 30})
    for name, power in (("r", 0.3), ("t", 0.6)):
        assert hits[name]["power"] == pytest.approx([power], abs=1e-12)
        p, s = hits[name]["jones"][0]
        assert abs(p) ** 2 == pytest.approx(0.75, abs=1e-12)
        assert abs(s) ** 2 == pytest.approx(0.25, abs=1e-12)
    p, s = hits["t"]["jones"][0]
    assert s / p == pytest.approx(math.tan(math.pi / 6), abs=1e-12)
    assert hits["t"]["x"][0] == pytest.approx(_plate_effect(1.5)[0], abs=1e-10)


def test_splitter_reflection_phase_is_kept_apart_from_glass_delay():
    plate = {**SPLITTER, "phase_deg": 85.0}
    reflected = det(50, -30, axis=(0, -1, 0), name="r")
    rays = 200
    scene = scene_from_dict({"sources": [gaussian(0.5, rays=rays)], "elements": [plate, det(100), reflected]})
    result = trace(scene, wave=True)
    for name, count in (("det", 0), ("r", 1)):
        turns = result.reflections[name]
        # The field already includes i for each splitter reflection. Only the residual is stored.
        assert (turns["splitter_reflections"] == count).all()
        assert turns["splitter_phase"] == pytest.approx([math.radians(-5) * count] * rays, abs=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_sp_coating_uses_the_incidence_basis_on_both_sides(reverse):
    # Here local x is p and local y is s. At 45 degrees they initially carry equal power.
    plate = {**SPLITTER, "reflectance": {"s": 0.8, "p": 0.2}, "transmittance": {"s": 0.2, "p": 0.8}}
    hits = _hits(plate, reverse, polarization={"linear_deg": 45})
    for name, p_fraction in (("t", 0.8), ("r", 0.2)):
        assert hits[name]["power"] == pytest.approx([0.5], abs=1e-12)
        p, s = hits[name]["jones"][0]
        assert abs(p) ** 2 == pytest.approx(p_fraction, abs=1e-12)
        assert abs(s) ** 2 == pytest.approx(1 - p_fraction, abs=1e-12)
    p, s = hits["t"]["jones"][0]
    assert s / p == pytest.approx(0.5, abs=1e-12)
    assert hits["t"]["x"][0] == pytest.approx(_plate_effect(1.5)[0], abs=1e-10)
