"""Snell, Fresnel and Gaussian overlap checks for an exposed fibre facet."""

import math

import numpy as np
import pytest

from optomech import scene_from_dict, summarize, trace, wave
from optomech.parts.fiber import fiber_end, mode


def test_pc_normal_incidence_fresnel_and_guided_mode():
    end = fiber_end("780HP", 850, [5, 0, 0], polish="PC", fiber_index=1.5)
    assert end.normal == end.launch_axis == end.axis == (1, 0, 0)
    assert end.acceptance_axis == (-1, 0, 0)
    assert end.deflection_deg == 0
    assert end.transmission == pytest.approx(1 - ((1.5 - 1) / (1.5 + 1))**2)
    assert end.waist_diameter_mm == end.tangential_diameter_mm == mode("780HP").mfd_mm(850)
    assert end.gaussian_source("s", [0, 0, 0], guided_power=2)["power"] == pytest.approx(1.92)


@pytest.mark.parametrize("clock", [0, 90, 180, -23, 450])
def test_apc_clock_snell_fresnel_and_projected_mode(clock):
    n, angle = 1.45, math.radians(8)
    end = fiber_end("780HP", 850, [1, 0, 0], polish="APC", fiber_index=n, angle_deg=8, clock_deg=clock)
    beta = math.asin(n * math.sin(angle))
    delta, phi = beta - angle, math.radians(clock)
    for vector, theta in ((end.normal, angle), (end.launch_axis, -delta)):
        assert vector == pytest.approx((math.cos(theta), math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi)))
    assert end.deflection_deg == pytest.approx(math.degrees(delta))
    assert end.tangential_diameter_mm == pytest.approx(.005 * math.cos(beta) / math.cos(angle))
    assert end.waist_diameter_mm**2 == pytest.approx(end.tangential_diameter_mm * end.mfd_mm)
    # Compare to the angular forms of the two Fresnel reflection coefficients.
    rs = (math.sin(angle - beta) / math.sin(angle + beta))**2
    rp = (math.tan(angle - beta) / math.tan(angle + beta))**2
    assert end.transmission == pytest.approx(1 - (rs + rp) / 2)


@pytest.mark.parametrize("axis", [(2, 1, 3), (0, 0, -1)])
@pytest.mark.parametrize("outside", [1., 1.33, 1.5, 1.6])
def test_reciprocity_and_tangential_wave_vector(axis, outside):
    end = fiber_end("780HP", 850, axis, polish="APC", fiber_index=1.5, external_index=outside,
                    angle_deg=8, clock_deg=47)
    normal = np.array(end.normal)
    incident = np.array(end.acceptance_axis)
    assert np.linalg.norm(incident) == pytest.approx(1)
    assert np.dot(incident, normal) < 0
    # Incoming transverse wave vector is conserved, the longitudinal component points into the fibre.
    t = outside * (incident - normal * np.dot(incident, normal)) / end.fiber_index
    refracted = t - normal * math.sqrt(1 - np.dot(t, t))
    assert -refracted == pytest.approx(end.axis)
    if outside == end.fiber_index:
        assert end.transmission == pytest.approx(1)
        assert end.launch_axis == pytest.approx(end.axis)
    if outside != 1:
        with pytest.raises(ValueError, match="air"):
            end.gaussian_source("s", [0, 0, 0])
        with pytest.raises(ValueError, match="air"):
            end.detector("d", [0, 0, 0])


@pytest.mark.parametrize("polish,angle", [("PC", 0), ("APC", 8)])
@pytest.mark.parametrize("rays", [500, 1000])
def test_reciprocal_waists_across_air_gap(polish, angle, rays):
    options = dict(polish=polish, angle_deg=angle, fiber_index=1.45)
    left = fiber_end("780HP", 850, [1, 0, 0], **options)
    right = fiber_end("780HP", 850, [-1, 0, 0], **options)
    gap = .01
    source = left.gaussian_source("s", [0, 0, 0], rays, guided_power=1.8)
    receiver = right.detector("d", [x * gap for x in left.launch_axis])
    assert source["axis"] == pytest.approx(receiver["axis"])
    scene = scene_from_dict(dict(sources=[source], elements=[receiver]))
    result = trace(scene)
    # Coupling for two aligned, equal Gaussian waists separated by a longitudinal gap.
    zr = math.pi * (left.waist_diameter_mm / 2)**2 / (850e-6)
    expected = 1 / (1 + (gap / (2 * zr))**2)
    assert wave.total_coupling(result.detector_hits["d"])[0] == pytest.approx(expected, abs=1e-4)
    measured = summarize(scene, result)["detectors"]["d"]["wave"]["coupled_power"] * right.transmission
    assert measured == pytest.approx(1.8 * expected * left.transmission * right.transmission, abs=2e-4)


@pytest.mark.parametrize("overrides,reason", [
    ({"polish": "PC"}, "PC requires"),
    ({"angle_deg": 0}, "APC requires"),
    ({"angle_deg": -8}, "APC requires"),
    ({"angle_deg": 50}, "critical angle"),
    ({"angle_deg": 90}, "APC requires"),
    ({"clock_deg": math.nan}, "clock_deg"),
    ({"fiber_index": True}, "fiber_index"),
    ({"fiber_index": .9}, "fiber_index"),
    ({"external_index": 0}, "external_index"),
    ({"axis": [0, 0, 0]}, "zero vector"),
    ({"wavelength_nm": 1550}, "single-mode"),
])
def test_fiber_end_rejects_invalid_input(overrides, reason):
    options = dict(part_number="780HP", wavelength_nm=850, axis=[1, 0, 0], polish="APC", angle_deg=8, fiber_index=1.45)
    with pytest.raises(ValueError, match=reason):
        fiber_end(**(options | overrides))
