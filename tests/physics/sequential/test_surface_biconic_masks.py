"""Independent local-coordinate checks for Optiland 0.7.1 profiles and masks."""

import math
from dataclasses import replace

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System, from_optiland, system_from_dict, to_optiland
from optomech.sequential.exchange.vendor import write_vendor


def _system(*surfaces, aiming="paraxial"):
    return System("Profile", 10, [550], [Face(thickness=math.inf), *surfaces, Face()], aiming=aiming)


@pytest.mark.parametrize("mask,expected", [
    ({"type": "RadialAperture", "r_max": 5.0, "r_min": 2.0}, 8401),
    ({"type": "SpiderAperture", "width": 0.5, "num_arms": 4, "offset_x": 0, "offset_y": 0}, 8759),
])
def test_imported_mask_per_ray(mask, expected):
    system = _system(Face(stop=True, semi_diameter=5, thickness=1), Face(thickness=10))
    reference = PreparedPrescription(system, rays=10001).trace(detailed=True)["by_source"]["source_1"]
    x, y = reference["rays"][:, :2].T
    # Uniform in r², with the inner boundary itself transmitted.
    clear = np.arange(10001) >= 1600 if "r_min" in mask else np.minimum(abs(x), abs(y)) > 0.25
    data = to_optiland(system)
    data["surface_group"]["surfaces"][2]["aperture"] = mask
    imported = from_optiland(data)
    assert to_optiland(imported)["surface_group"]["surfaces"][2]["aperture"] == mask
    assert system_from_dict(imported.data()) == imported
    prepared = PreparedPrescription(imported, rays=10001)
    row = prepared.trace(detailed=True)["by_source"]["source_1"]
    assert row["hits"] == expected and row["clipped"] == 10001 - expected
    assert row["power"] == pytest.approx(expected / 10001)
    np.testing.assert_array_equal(row["rays"][:, 8], ~clear)
    np.testing.assert_array_equal(row["rays"][~clear, 7], 1)
    assert prepared.trace(batch_size=7, geometry_only=True)["by_source"]["source_1"]["hits"] == expected


def test_spider_half_lines_local_coordinates_and_boundaries():
    system = _system(Face(stop=True, semi_diameter=5, thickness=2),
                     Face(spider_vanes=1, spider_width=1, spider_offset_mm=[1, 0],
                          tilt_deg=[0, 0, 90], thickness=10))
    # +x in the spider frame points along world +y. Only the positive half is opaque.
    trace = PreparedPrescription(from_optiland(to_optiland(system))).surface_trace
    points = np.array([[0, 0], [0, 2], [.5, 2], [.51, 2], [0, -2]]) / 5
    np.testing.assert_array_equal(trace.sample(0, [0, 0], points)[:, 8], [0, 1, 1, 0, 0])


def test_stop_mask_does_not_change_aiming_or_hide_losses():
    trace = PreparedPrescription(_system(
        Face(stop=True, semi_diameter=5, inner_radius=2, thickness=10), aiming="iterative"
    )).surface_trace
    points = [[0, 0], [.4, 0], [.6, 0]]
    assert trace.aim(0, [0, 0], points)["converged"].all()
    np.testing.assert_array_equal(trace.sample(0, [0, 0], points)[:, 8], [1, 0, 0])


def test_biconic_principal_focal_lengths_and_roundtrip():
    system = _system(Face(stop=True, semi_diameter=5, thickness=3, material=1.5), Face(thickness=20))
    data = to_optiland(system)
    row = data["surface_group"]["surfaces"][1]
    row["geometry"] = dict(type="BiconicGeometry", cs=row["geometry"]["cs"],
                           radius_x=40, radius_y=80, conic_x=-.8, conic_y=.3)
    spec = from_optiland(data)
    assert to_optiland(spec)["surface_group"]["surfaces"][1]["geometry"] == row["geometry"]
    assert system_from_dict(spec.data()) == spec
    # Parallel axial input through a plano-convex lens gives EFL = R / (n-1).
    trace = PreparedPrescription(spec).surface_trace
    h = 1e-4
    rays = trace.sample(0, [0, 0], np.eye(2) * h / 5)
    np.testing.assert_allclose(-h * rays[:, 4] / np.diag(rays[:, 2:4]), [80, 160], rtol=1e-10)
    with pytest.raises(SceneError, match="biconics"):
        write_vendor(spec, True)
    with pytest.raises(SceneError, match="biconics"):
        spec.native()
    with pytest.raises(SceneError, match="biconics"):
        replace(spec, optimize={})
    with pytest.raises(SceneError, match="biconics"):
        PreparedPrescription(spec).exit_pupil(550)


def test_biconic_off_axis_reflection_and_sag():
    # Select a hit, construct its launch on the incoming plane, and compare
    # the reflected direction and path to the two exact meridional derivatives.
    r = np.array([-16., 9.])
    k = np.array([-.5, .4])
    p = np.array([1.2, -1.5])
    root = np.sqrt(1 - (1 + k) * (p / r)**2)
    z = np.sum(p**2 / r / (1 + root))
    field = [8, -4]
    slope = np.tan(np.radians(field))
    direction = np.r_[slope, 1.]
    direction /= np.linalg.norm(direction)
    normal = np.r_[p / r / root, -1.]
    reflected = direction - 2 * (normal @ direction) / (normal @ normal) * normal
    mirror = Face(radius=r[0], radius_y=r[1], conic=k[0], conic_y=k[1], stop=True,
                  semi_diameter=5, mirror=True, thickness=-20)
    trace = PreparedPrescription(_system(mirror)).surface_trace
    ray = trace.sample(0, field, [(p - z * slope) / 5])[0]
    assert ray[8] == 0
    np.testing.assert_allclose(ray[2:5], reflected, atol=2e-13, rtol=0)
    np.testing.assert_allclose(ray[:2], p + (-20-z) * reflected[:2] / reflected[2], atol=2e-12, rtol=0)


def test_distinct_paraxial_pupils_before_stop():
    lens = Face(radius=40, radius_y=80, material=1.5, thickness=10)
    spec = _system(lens, Face(stop=True, semi_diameter=5, thickness=20))
    report = PreparedPrescription(spec, rays=1).trace()["by_source"]["source_1"]
    np.testing.assert_allclose(report["entrance_pupil_z_xy_mm"], 1 / (.15 - .5 / np.array([40., 80.])))
    aimed = PreparedPrescription(replace(spec, aiming="iterative", aiming_reference="marginal")).surface_trace
    assert aimed.aim(0, [1, 1], [[0, 0], [0, 1]])["converged"].all()


@pytest.mark.parametrize("bad", [
    Face(radius_y=0), Face(conic_y=1), Face(radius_y=40, asphere=[.1]),
    Face(inner_radius=1), Face(inner_radius=2, semi_diameter=2),
    Face(spider_vanes=-2, spider_width=1), Face(spider_width=1), Face(spider_vanes=3),
])
def test_reject_invalid_surface_data(bad):
    with pytest.raises(SceneError):
        _system(Face(stop=True), bad)
