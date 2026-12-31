"""Public surface tracing, configuration and image interfaces."""

import json
from pathlib import Path

import pytest

from optomech import cli
from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription, trace_configurations

EXAMPLE = Path(__file__).parents[2] / "examples/sequential/doublet.yaml"


def test_configuration_cases_are_independent(tmp_path, capsys):
    cases = tmp_path / "cases.yaml"
    cases.write_text("other: {4: {thickness: 75}}\nbase: {}\n")
    assert cli.main(["sequential", str(EXAMPLE), "--configurations", str(cases), "--trace-field-deg", "2", "0"]) == 0
    configs = json.loads(capsys.readouterr().out)["configurations"]
    assert configs["other"]["image_gap_mm"] == 75
    assert configs["base"]["image_gap_mm"] == 40
    assert configs["base"]["fields"][0]["field_deg"] == [2, 0]
    with pytest.raises(SceneError, match="configuration 'bad'"):
        trace_configurations(load_prescription(EXAMPLE), {"bad": {"999": {"thickness": 5}}})


def test_focus_roundtrip(tmp_path, capsys):
    solved = tmp_path / "solved.yaml"
    assert cli.main(["sequential", str(EXAMPLE), "--optimize", str(solved), "--focus-gap-mm", "10", "200"]) == 0
    report = json.loads(capsys.readouterr().out)
    optimum = report["optimization"]
    assert 130 < optimum["gap_mm"] < 131
    assert optimum["rms_mm"] < 0.01
    assert PreparedPrescription(load_prescription(solved)).trace()["fields"] == report["fields"]


@pytest.mark.parametrize("source", [None, "source_2"])
def test_weighted_image(source):
    prepared = PreparedPrescription(load_prescription(EXAMPLE), rays=53)
    fields = prepared.trace()["fields"]
    expected = (
        sum(
            f["field_weight"] * sum(s["power"] for k, s in f["by_source"].items() if source is None or k == source)
            for f in fields
        )
        / 1.5
    )
    image = prepared.irradiance(size_mm=[20, 20], bins=[40, 40], source=source, batch_size=7)
    assert image["binned_power"] == pytest.approx(expected)
    assert image["excluded_power"] == 0
    with pytest.raises(SceneError, match="size_mm"):
        prepared.irradiance()
