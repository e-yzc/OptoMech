"""Mixed-wavelength constraints must account for every requested source."""

import pytest

from optomech import RayBundle, optimize_design, prepare_scene, score_design


@pytest.mark.parametrize(("sources", "coverage", "limiting"), [
    (["s@2"], 0.0, "s@2"),
    (["s@2", "b"], 0.0, "s@2"),
    (["s", "b"], 0.5, "s"),
    (["b"], 1.0, "b"),
])
def test_partition_coverage(sources, coverage, limiting):
    # Only the 650 nm ray at x = 20 mm misses the 10 mm wide camera, for every z.
    bundle = RayBundle([[0, 0, 0], [20, 0, 0]], [[0, 0, 1]] * 2, [530, 650])
    control = RayBundle([[0, 0, 0]], [[0, 0, 1]], 530)
    design = prepare_scene(dict(
        sources=[dict(name="s", bundle=bundle), dict(name="b", bundle=control)],
        elements=[dict(name="camera", type="detector", position=[0, 0, 10], axis=[0, 0, 1], size=[10, 10])],
    ))
    objective = dict(at="camera", measure="rms_radius_mm", source="b")
    rules = [dict(at="camera", measure="coverage", min=1, sources=sources)]
    score = score_design(design.evaluate(), objective, rules)
    fit = optimize_design(design, {"camera.z": (8, 12)}, objective, constraints=rules, max_iterations=1)
    for result in (score, fit):
        bound = result["constraints"][0]
        assert bound["value"] == coverage
        assert bound["limiting_field"]["source"] == limiting
        assert bound["met"] == result["feasible"] == (coverage == 1)
