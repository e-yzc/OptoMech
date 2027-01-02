"""Pupil sampling can change tolerances, aperture survival and stationarity independently."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System
from optomech.sequential.surface_pupil import pupil_samples
from optomech.sequential.surfaces import SurfaceTrace


def doublet():
    return load_prescription("examples/sequential/optimize_doublet.yaml")


@pytest.mark.parametrize("distance", [5000., 10000.])
def test_iterative_aim_retains_long_conjugate_rim_rays(distance):
    # Even a flat first stop needs the aimed-path rim allowance. Cancellation
    # over the long object distance can put a valid hit just outside the edge.
    spec = doublet()
    spec.surfaces[0].thickness = distance
    theta = np.deg2rad(np.arange(360))
    rim = np.column_stack((np.cos(theta), np.sin(theta)))
    rays = SurfaceTrace(spec, len(rim)).sample(0, [1, -2], rim)
    assert np.all(rays[:, 8] == 0)


def test_rotated_grid_alone_misses_clipped_ray():
    spec = doublet()
    spec.surfaces[2].semi_diameter = 2.15
    solved, result = PreparedPrescription(spec, rays=512).optimize()
    assert result["converged"]
    dense = SurfaceTrace(solved, 32768)
    rotated = pupil_samples(solved.optimize, 32768, verify=True)
    for i in range(3):
        assert dense.run(i, [1, -2], 65536, samples=rotated)[1] == 0
        assert dense.run(i, [1, -2], 65536)[1] == 1
    spec.optimize["verification_rays"] = 32768
    with pytest.raises(SceneError, match="requested pupil verification failed.*unvignetted"):
        PreparedPrescription(spec, rays=512).optimize()


@pytest.mark.parametrize("inner", [0., .5, .9])
def test_coarse_alignment_misses_one_micron_target(inner):
    # A parallel beam reflected through twice the mirror tilt lands at -L tan(2 theta).
    target = -10 * math.tan(math.radians(6))
    spec = System("tilt", 12., [550.], [
        Face(thickness=math.inf), Face(stop=True, thickness=5), Face(mirror=True, thickness=-10), Face()
    ], optimize=dict(
        variables=[dict(surface=2, vary="tilt_y_deg", bounds=[-5, 5])],
        objectives=[dict(measure="centroid_x_mm", target=target, tolerance_mm=.001)],
        pupil=dict(obscuration_ratio=inner), verification_rays=32768))
    solved, result = PreparedPrescription(spec, rays=512).optimize()
    angle = math.radians(solved.surfaces[2].tilt_deg[1])
    assert abs(-10 * math.tan(2 * angle) - target) > .001
    assert abs(result["objectives"][0]["value"] - target) <= .001
    assert result["stop"] == "verification_missed_target"
    assert not result["target_met"]
    assert not result["verification"]["requested"]["target_met"]
    assert result["verification"]["boundary_rays_per_channel"] == (64 if inner else 32)


def test_separate_rim_probes_detect_edge_without_biasing_allowed_vignetting():
    # Footprint extends to 2 + 10 tan(theta) = 2.524 mm. Both area samples
    # miss the 4 micron overlap with this aperture.
    spec = System("rim", 4., [550.], [
        Face(thickness=math.inf), Face(stop=True, semi_diameter=2., thickness=10),
        Face(semi_diameter=2.52, thickness=5), Face()
    ], fields_deg=[[math.degrees(math.atan(.0524)), 0]], optimize=dict(
        variables=[dict(surface=2, vary="thickness", bounds=[4, 6])],
        objectives=[dict(measure="rms_radius_mm", tolerance_mm=2.)], verification_rays=2048))
    with pytest.raises(SceneError, match="pupil boundary verification failed"):
        PreparedPrescription(spec, rays=512).optimize()
    spec.optimize["verification_rays"] = 1000
    with pytest.raises(SceneError, match="independent pupil verification failed"):
        PreparedPrescription(spec, rays=512).optimize()
    spec.optimize.update(verification_rays=2048, min_ray_fraction=.9, min_power_fraction=.8)
    solved, report = PreparedPrescription(spec, rays=512).optimize()
    requested = report["verification"]["requested"]
    assert requested["throughput"][0]["hits"] == 2048
    assert report["target_met"]
    trace = PreparedPrescription(solved, rays=2048).trace()["by_source"]["source_1"]
    assert requested["rms_mm"] == pytest.approx(trace["rms_radius_mm"])


def test_close_merit_is_not_dense_stationarity():
    spec = doublet()
    spec.optimize["verification_rays"] = 4096
    solved, result = PreparedPrescription(spec, rays=512).optimize()
    requested = result["verification"]["requested"]
    assert requested["projected_gradient_norm"] > requested["stationarity_threshold"]
    assert not requested["stationary"] and not result["converged"]
    assert result["stop"] == "verification_not_stationary"
    assert result["valid"] and result["feasible"]
    trace = PreparedPrescription(solved, rays=4096).trace(detailed=True)
    for field, objective in zip(trace["fields"], requested["objectives"], strict=True):
        rows = np.concatenate([v["rays"] for v in field["by_source"].values()])
        xy, power = rows[:, :2], rows[:, 5]
        centered = xy - np.average(xy, axis=0, weights=power)
        assert objective["value"] == pytest.approx(np.sqrt(np.average((centered**2).sum(axis=1), weights=power)))


def test_verified_stationary_solution_retains_convergence():
    # A paraboloid images an axial plane wave at half its radius for any pupil.
    spec = System("parabola", 12., [550.], [
        Face(thickness=math.inf), Face(stop=True, semi_diameter=6., mirror=True, conic=-1., radius=-40.,
                                       thickness=-20.), Face()
    ], optimize=dict(variables=[dict(surface=1, vary="thickness", bounds=[-25, -15])],
                     verification_rays=513))
    prepared = PreparedPrescription(spec, rays=41)

    def observe(event):
        if event["event"] == "initial":
            prepared.spec.optimize["verification_rays"] = 2

    _, result = prepared.optimize(callback=observe)
    assert result["verification"]["requested"]["rays"] == 513
    assert result["converged"] and result["verification"]["requested"]["stationary"]
    assert result["verification"]["requested"]["rms_mm"] < 1e-12
