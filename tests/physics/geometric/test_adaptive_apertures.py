"""Clear disk footprints and moving surfaces in ordered optimization."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System
from optomech.sequential.surface_apertures import fit_apertures
from optomech.sequential.surface_pupil import independent_pupil_batches, pupil_samples


def test_independent_pupil_batches_preserve_native_verification_points():
    batches = list(independent_pupil_batches(137, batch_size=32))
    np.testing.assert_array_equal(np.vstack(batches), pupil_samples({}, 137, verify=True))


def slab():
    return System("Slab", 4, [500, 650], [
        Face(thickness=math.inf),
        Face(stop=True, material=1.5, semi_diameter=1, thickness=5),
        Face(semi_diameter=1, thickness=10),
        Face(),
    ], fields_deg=[[0, 0], [3, 5]], field_weights=[1, 0], wavelength_weights=[1, 0])


def test_oblique_slab_rim_and_zero_weight_fields():
    spec = slab()
    fit_apertures(spec, dict(surfaces=[1, 2], margin_mm=.05), 31)
    slope = math.hypot(math.tan(math.radians(3)), math.tan(math.radians(5)))
    angle = math.asin(math.sin(math.atan(slope)) / 1.5)
    assert spec.surfaces[1].semi_diameter == pytest.approx(2.05)
    assert spec.surfaces[2].semi_diameter == pytest.approx(2.05 + 5 * math.tan(angle))
    spec.surfaces[1].semi_diameter = 1
    with pytest.raises(SceneError, match="Fixed S1"):
        fit_apertures(spec, dict(surfaces=[2]), 31)


def test_linked_cemented_group_and_air_spaced_lens():
    spec = slab()
    spec.surfaces[2:2] = [Face(material=1.6, semi_diameter=1, thickness=3)]
    spec.surfaces[-1:-1] = [Face(material=1.5, semi_diameter=1, thickness=2),
                            Face(semi_diameter=1, thickness=5)]
    plan = dict(surfaces=[1, 2, 3, 4, 5], link_groups=True, margin_mm=.05)
    radii = fit_apertures(spec, plan, 31)
    sizes = [s.semi_diameter for s in spec.surfaces[1:-1]]
    assert sizes == pytest.approx([radii[3] + .05] * 3 + [radii[5] + .05] * 2)
    assert sizes[3] > sizes[2]
    with pytest.raises(SceneError, match="linked group"):
        fit_apertures(spec, dict(surfaces=[2, 3], link_groups=True), 31)


@pytest.mark.parametrize("seed", [4, 62])
def test_negative_front_launch_independent_of_seed(seed):
    spec = System("Diverging", 60, [587.6], [
        Face(thickness=math.inf),
        Face(stop=True, radius=-40, material="N-BK7", semi_diameter=seed/2, thickness=3),
        Face(semi_diameter=seed/2, thickness=95),
        Face(),
    ], fields_deg=[[0, 0]])
    fit_apertures(spec, dict(surfaces=[1, 2], margin_mm=.05, link_groups=True), 200)
    # On-axis rim ray at height 30 refracts away from the axis at S1.
    normal = math.asin(30 / 40)
    angle = normal - math.asin(math.sin(normal) / spec.surfaces[1].index(587.6))
    expected = 30 + (3 + 40 * (1 - math.cos(normal))) * math.tan(angle) + .05
    assert [s.semi_diameter for s in spec.surfaces[1:-1]] == pytest.approx([expected] * 2)
    report = PreparedPrescription(spec, rays=200).trace()
    assert report["by_source"]["source_1"]["hits"] == 200


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("strategy", ["active-set", "projected"])
def test_adaptive_trial_and_frozen_verification(strategy, linked):
    spec = slab()
    spec.field_weights = [1, 1]
    spec.optimize = dict(adaptive_apertures=dict(surfaces=[1, 2], margin_mm=.01, link_groups=linked),
                         variables=[dict(surface=1, vary="thickness", bounds=[1, 8])],
                         objectives=[dict(measure="centroid_x_mm", target=0, field_index=1)],
                         verification_rays=513)
    solved, result = PreparedPrescription(spec, rays=127).optimize(strategy=strategy)
    assert solved.surfaces[1].thickness == pytest.approx(1)
    assert spec.surfaces[2].semi_diameter == 1
    assert 2.06 < solved.surfaces[2].semi_diameter < 2.09
    expected = solved.surfaces[2].semi_diameter if linked else 2.01
    assert solved.surfaces[1].semi_diameter == pytest.approx(expected)
    assert all(row["hits"] == 513 for row in result["verification"]["throughput"])


@pytest.mark.parametrize("a2,a4", [(-.01, 0), (0, -.001), (-.01, -.001)])
@pytest.mark.parametrize("seed", [.1, 12])
def test_polynomial_aperture_from_rim_refraction(seed, a2, a4):
    spec = slab()
    spec.fields_deg = [[0, 0]]
    spec.field_weights = [1]
    first, second = spec.surfaces[1:3]
    first.a2 = a2
    first.asphere = [a4] if a4 else []
    second.asphere = [1e-6]  # The second polynomial must grow beyond the launch disk.
    first.semi_diameter = second.semi_diameter = seed
    radii = fit_apertures(spec, dict(surfaces=[1, 2], margin_mm=.05, link_groups=True), 31)
    normal = math.atan(-(4 * a2 + 32 * a4))
    angle = normal - math.asin(math.sin(normal) / 1.5)
    y = radii[2]
    assert y > 2
    assert y == pytest.approx(2 + (5 + 1e-6*y**4 - 4*a2 - 16*a4) * math.tan(angle), abs=1e-10)
    assert first.semi_diameter == second.semi_diameter == pytest.approx(y + .05)


def test_aspheric_fixed_stop_still_clips():
    spec = slab()
    spec.surfaces[1].asphere = [-.001]
    with pytest.raises(SceneError, match="Fixed S1 clips"):
        fit_apertures(spec, dict(surfaces=[2]), 17)
