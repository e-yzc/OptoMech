from pathlib import Path

import pytest

from optomech.view.bench.bench_tolerance import bench_study

TEXT = Path("examples/thermal/housing.yaml").read_text()
QUICK = dict(mode="detector", method="sensitivity", target="camera", axis="x", halfWidth=.1,
             limit=.2, support="aluminum_6061_t6", length=100, cold=-40, reference=20, hot=25)


def test_bench_study():
    result = bench_study(TEXT, dict(mode="saved", method="monte_carlo", samples=6, seed=3))
    assert result["samples"] == 6
    assert result["passed"] <= min(row["passed"] for row in result["cases"])
    assert result["reference"] == 293.15
    assert result["requirements"][1]["case"] == "nitrogen"
    assert result["errors"][0]["name"] == "fold.tilt_y_deg"
    with pytest.raises(ValueError, match="No saved"):
        bench_study(TEXT.split("tolerancing:")[0], dict(mode="saved", method="sensitivity"))
    with pytest.raises(ValueError, match="already defines"):
        bench_study(TEXT, QUICK)
    result = bench_study(TEXT.split("tolerancing:")[0], QUICK)
    assert result["samples"] == 2
    assert [row["temperature_k"] for row in result["cases"]] == pytest.approx([233.15, 293.15, 298.15])
