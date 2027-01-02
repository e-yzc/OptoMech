"""Surface solver checks against closed forms and independently recomputed merit."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System

EXAMPLE = Path(__file__).parents[3] / "examples/sequential/doublet.yaml"


def var(surface, vary, lo, hi):
    return {"surface": surface, "vary": vary, "bounds": [lo, hi]}


@pytest.mark.parametrize("strategy", ["active-set", "trust-region", "projected"])
@pytest.mark.parametrize("measure", ["polychromatic_rms_mm", "opd_rms_mm"])
def test_recover_paraboloid(strategy, measure):
    # A paraboloid of radius -40 has conic -1 and focuses at signed gap -20.
    faces = [
        Face(thickness=math.inf),
        Face(stop=True, semi_diameter=6.0, radius=-40.0, thickness=-24.0, mirror=True),
        Face(),
    ]
    plan = dict(variables=[var(1, "conic", -2, 1), var(1, "thickness", -30, -15)], objectives=[dict(measure=measure)])
    spec = System("parabola", 12.0, [550.0], faces, optimize=plan)
    solved, report = PreparedPrescription(spec, rays=89).optimize(strategy=strategy)
    assert solved.surfaces[1].conic == pytest.approx(-1.0, abs=2e-5)
    assert solved.surfaces[1].thickness == pytest.approx(-20.0, abs=1e-6)
    assert report["merit"] < 1e-16
    assert report["converged"] and report["feasible"]
    assert spec.surfaces[1].thickness == -24
    assert solved.optimize == spec.optimize
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("measure", ["effective_focal_length_mm", "focal_position_mm"])
def test_dependent_radius_of_thick_lens(measure):
    # For a plano-convex lens, f = R/(n-1) and BFL = f - t/n.
    n, t = 1.5, 6.0
    faces = [
        Face(thickness=math.inf),
        Face(stop=True, semi_diameter=3.0, radius=35.0, thickness=t, material=n),
        Face(thickness=43.0),
        Face(),
    ]
    constraint = dict(**var(1, "radius", 20.0, 40.0), measure=measure, target=50.0, wavelength_nm=550.0)
    plan = dict(variables=[var(2, "thickness", 30.0, 60.0)], focal_constraint=constraint)
    system = System("plano", 4.0, [550.0], faces, optimize=plan)
    solved, report = PreparedPrescription(system, rays=59).optimize()
    expected = (n - 1) * (50.0 + (t / n if measure == "focal_position_mm" else 0))
    assert solved.surfaces[1].radius == pytest.approx(expected, abs=1e-12)
    assert abs(report["focal_constraint"]["error_mm"]) < 1e-12
    assert report["merit"] < report["initial_merit"]
    constraint["bounds"] = [10, 15]
    with pytest.raises(SceneError, match="infeasible focal_constraint"):
        PreparedPrescription(system).optimize()


def test_weighted_doublet_merit_uses_every_field_and_colour():
    plan = dict(variables=[var(2, "radius", 40, 70), var(4, "thickness", 10, 200)])
    spec = replace(load_prescription(EXAMPLE), optimize=plan, aiming="iterative")
    solved, report = PreparedPrescription(spec, rays=43).optimize(batch_size=17)
    assert report["rms_mm"] < 0.01
    assert report["merit"] < 1e-4 * report["initial_merit"]
    assert solved.surfaces[2].radius != spec.surfaces[2].radius
    assert solved.surfaces[4].thickness != spec.surfaces[4].thickness
    fields = PreparedPrescription(solved, rays=43).trace(detailed=True)["fields"]
    variances = []
    for field in fields:
        rows = np.concatenate([source["rays"] for source in field["by_source"].values()])
        assert (rows[:, 8] == 0).all()
        centroid = np.average(rows[:, :2], weights=rows[:, 5], axis=0)
        variances.append(np.average(np.sum((rows[:, :2] - centroid) ** 2, axis=1), weights=rows[:, 5]))
    assert report["merit"] == pytest.approx(np.average(variances, weights=spec.field_weights), abs=1e-13)
    assert all(v["bounds"][0] <= v["value"] <= v["bounds"][1] for v in report["variables"])


def test_no_loss_or_invalid_radius():
    plan = dict(variables=[var(4, "thickness", 10, 200)], min_power_fraction=0.95)
    original = replace(load_prescription(EXAMPLE), optimize=plan)
    with pytest.raises(SceneError, match="min_power_fraction"):
        PreparedPrescription(original).optimize()
    plan.pop("min_power_fraction")
    small = original.configured({5: dict(semi_diameter=0.5)})
    with pytest.raises(SceneError, match="unvignetted"):
        PreparedPrescription(small).optimize()
    plan["variables"] = [var(2, "radius", -100, 100)]
    with pytest.raises(SceneError, match="exclude zero"):
        replace(original)


def test_alignment_and_tolerance():
    # A plane mirror rotated about y sends its chief ray to x = -L tan(2 theta).
    target = -10 * math.tan(math.radians(6))
    plan = dict(
        variables=[var(2, "tilt_y_deg", -5, 5)],
        objectives=[dict(measure="centroid_x_mm", target=target, tolerance_mm=1e-8)],
    )
    spec = System(
        "tilt",
        2.0,
        [550.0],
        [Face(thickness=math.inf), Face(stop=True, thickness=5), Face(mirror=True, thickness=-10), Face()],
        optimize=plan,
    )
    # The finite pupil sample's x offset projects onto the plane with magnification sec(2 theta).
    prepared = PreparedPrescription(spec, rays=101)
    plan["objectives"][0]["target"] += prepared.trace()["by_source"]["source_1"]["centroid_mm"][0] / math.cos(
        math.radians(6)
    )
    solved, report = PreparedPrescription(spec, rays=101).optimize()
    assert solved.surfaces[2].tilt_deg[1] == pytest.approx(3.0, abs=1e-7)
    assert report["target_met"]
    assert PreparedPrescription(solved, rays=101).optimize()[1]["iterations"] == 0


def test_polynomial_and_model_glass_controls():
    plan = dict(
        variables=[
            var(2, "a4", -1e-4, 1e-4),
            var(2, "material", 1.4, 1.7),
            var(2, "abbe", 30, 75),
            var(3, "curvature", -0.04, 0.04),
        ],
        max_iterations=5,
    )
    spec = System(
        "model",
        4.0,
        [486.0, 656.0],
        [
            Face(thickness=math.inf),
            Face(stop=True, thickness=5),
            Face(material=1.5, abbe=50.0, thickness=4.0, radius=40.0, semi_diameter=5.0),
            Face(thickness=60),
            Face(),
        ],
        optimize=plan,
    )
    solved, report = PreparedPrescription(spec, rays=31).optimize()
    assert solved.surfaces[2].asphere
    assert solved.surfaces[3].radius != math.inf
    assert report["merit"] < report["initial_merit"]


def test_reject_glass_edge_crossing_outside_ray_bundle():
    # The central millimetre is clear, but the sag at r=6 exceeds the thickness.
    faces = [
        Face(thickness=math.inf),
        Face(stop=True, semi_diameter=6.0, radius=20.0, thickness=0.5, material=1.5),
        Face(semi_diameter=6.0, thickness=40.0),
        Face(),
    ]
    plan = dict(variables=[var(2, "thickness", 30.0, 60.0)])
    prepared = PreparedPrescription(System("crossing", 2.0, [550.0], faces, optimize=plan), rays=31)
    assert prepared.trace()["by_source"]["source_1"]["hits"] == 31
    with pytest.raises(SceneError, match="intersect"):
        prepared.optimize()


@pytest.mark.parametrize("strategy", ["v", "classic"])
def test_gap_bound_is_active(strategy):
    plan = dict(variables=[var(4, "thickness", 10, 90)])
    spec = replace(load_prescription(EXAMPLE), optimize=plan)
    solved, report = PreparedPrescription(spec, rays=31).optimize(strategy=strategy)
    assert report["converged"]
    assert solved.surfaces[4].thickness == 90


@pytest.mark.parametrize("order", [24, 26])
def test_weak_high_order_asphere_columns_remain_observable(order):
    # Each coefficient can change the sag at the 5 mm rim by 0.1 mm.
    # The illuminated patch is much smaller. Unscaled normal equations
    # lose the highest powers and stall or hit the iteration cap.
    spec = load_prescription(EXAMPLE.with_name("optimize_doublet.yaml"))
    variables = spec.optimize["variables"]
    variables.append(var(4, "conic", -1, 1))
    for power in range(4, order + 1, 2):
        limit = 0.1 / 5**power
        variables.append(var(4, f"a{power}", -limit, limit))

    solved, report = PreparedPrescription(spec, rays=128).optimize(history=True)
    models = [e for e in report["history"] if e["event"] == "linearization"]
    norms = models[0]["column_norms"]
    assert len(norms) == len(variables)
    assert max(norms) > 1e8 * min(norms) > 0
    assert report["stop"] == "stationary" and report["converged"]
    assert models[-1]["projected_gradient_norm"] <= models[-1]["stationarity_threshold"]
    assert report["merit"] < 5.249601e-6
    assert solved.surfaces[4].asphere[-1] == variables[-1]["bounds"][1]
    assert len(variables) - 1 in report["history"][-1]["active_bounds"]
    json.dumps(report, allow_nan=False)
