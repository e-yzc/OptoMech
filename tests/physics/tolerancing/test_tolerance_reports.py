"""Native HTML and CSV reports preserve study results."""

import csv
import io
import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.tolerancing import tolerance_report

EXAMPLES = Path("examples/tolerancing")


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_sensitivity_csv_matches_mirror_displacement():
    result = prepare_tolerance(EXAMPLES / "fold.yaml").sensitivity()
    samples = [r for r in rows(tolerance_report(result, "csv")) if r["section"].startswith("Sensitivity")]
    assert len(samples) == 2
    for r in samples:
        assert float(r["value"]) == pytest.approx(100*math.tan(math.radians(.1)))
        assert r["status"] == "fail"
    html = tolerance_report(result)
    assert "fold.tilt_y_deg" in html and "<em style=" in html


def test_replay_and_adjusted_yield():
    model = prepare_tolerance(EXAMPLES / "recovery.yaml")
    result = model.monte_carlo(256, seed=21, compensate=True)
    table = {r["label"]: r["value"] for r in rows(tolerance_report(result, "csv"))}
    assert float(table["After adjustment"]) == result["aligned"]["yield"]
    trial = model.monte_carlo(1, seed=21, first=19, compensate=True, details=True)
    html = tolerance_report(trial)
    assert "Trial 19" in html and "command" in html


@pytest.mark.parametrize("method, name, marker", [
    ("worst_case", "fold", "Worst assembly"),
    ("robust_design", "robust", "Selected yield"),
    ("allocate", "cost", "Cost and yield"),
])
def test_search_exports_match_native_study(method, name, marker):
    result = getattr(prepare_tolerance(EXAMPLES / f"{name}.yaml"), method)(seed=73)
    html = tolerance_report(result)
    table = tolerance_report(result, "csv")
    assert marker in html and marker in table
    assert "no global guarantee" in html
    if method != "worst_case":
        selected = next(r for r in rows(table) if r["label"] == "Selected yield")
        assert float(selected["value"]) == result["selected"]["validation"]["yield"]


def test_prescription_channels_and_invalid_format():
    result = prepare_tolerance(EXAMPLES / "prescription.yaml").sensitivity(compensate=True)
    html = tolerance_report(result)
    assert "486.1 nm" in html and "656.3 nm" in html and "adjust_gap_mm" in html
    with pytest.raises(ValueError, match="html"):
        tolerance_report(result, "pdf")


def test_labels_are_text_and_csv_round_trips():
    data = yaml.safe_load((EXAMPLES / "fold.yaml").read_text())
    label = '=SUM(1,2)<script>"&'
    data["tolerancing"]["errors"][0]["name"] = label
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    html = tolerance_report(result)
    assert "<script>" not in html and "&lt;script&gt;" in html
    table = rows(tolerance_report(result, "csv"))
    assert any(row["label"] == "'" + label for row in table)


def test_frontier_plot_maps_price_and_yield_without_interpolation():
    import xml.etree.ElementTree as etree  # noqa: N817

    result = prepare_tolerance(EXAMPLES / "cost.yaml").allocate(seed=73)
    text = tolerance_report(result)
    svg = etree.fromstring(text[text.index("<svg"):text.index("</svg>")+6])
    points = result["training_frontier"]
    circles = svg.findall("circle")
    assert len(circles) == len(points)
    assert len(svg.findall("path")[-1].get("d").split("H")) == len(points)
    for circle, point in zip(circles, points, strict=True):
        assert float(circle.attrib["cx"]) == pytest.approx(58+500*(point["cost"]-39)/29, abs=.001)
        assert float(circle.attrib["cy"]) == pytest.approx(190-170*point["yield"], abs=.001)
        assert (circle.attrib["r"] == "6") == (point["cost"] == result["selected"]["training"]["cost"])
