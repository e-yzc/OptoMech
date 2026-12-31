"""Study drafts and exports must describe the displayed placement."""

import csv
import io
import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.tolerancing import tolerance_report
from optomech.view.documents import StaleVersion, _SceneDoc

EXAMPLES = Path("examples/tolerancing")


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def document(tmp_path, name="fold"):
    path = tmp_path / "bench.yaml"
    path.write_text((EXAMPLES / f"{name}.yaml").read_text())
    doc = _SceneDoc(path, 17, "cpu")
    return doc, doc.current()


def test_sensitivity_csv_uses_draft_optical_distance(tmp_path):
    doc, data = document(tmp_path)
    original = doc.path.read_bytes()
    request = dict(entries=[dict(group="elements", name="camera", changes=dict(position=[50, 80, 0]))])
    response = doc.tolerance(request, data["version"])
    samples = [r for r in rows(response["csv"]) if r["section"].startswith("Sensitivity")]
    assert len(samples) == 2
    for r in samples:
        assert float(r["value"]) == pytest.approx(80*math.tan(math.radians(.1)))
        assert r["status"] == "fail"
    assert "fold.tilt_y_deg" in response["html"] and "<em style=" in response["html"]
    assert doc.path.read_bytes() == original and not doc.undo


def test_trial_replay_adjustment_and_stale_version(tmp_path):
    doc, data = document(tmp_path, "recovery")
    version = data["version"]
    model = prepare_tolerance(doc.path)
    response = doc.tolerance(dict(method="monte_carlo", samples=256, seed=21, compensate=True), version)
    assert response["result"] == model.monte_carlo(256, seed=21, compensate=True)
    table = {r["label"]: r["value"] for r in rows(response["csv"])}
    assert float(table["After adjustment"]) == response["result"]["aligned"]["yield"]
    trial = doc.tolerance(dict(method="replay", seed=21, index=19, compensate=True), version)
    assert trial["result"]["trials"] == [model.replay(19, seed=21, compensate=True)]
    assert "Trial 19" in trial["html"] and "command" in trial["html"]
    doc.path.write_text(doc.original + "\n")
    with pytest.raises(StaleVersion):
        doc.tolerance({}, version)


def test_specification_preview_save_validation_and_undo(tmp_path):
    doc, data = document(tmp_path)
    original = doc.path.read_bytes()
    version = data["version"]
    spec = data["tolerancing"].replace("0.05", "0.01")
    assert doc.tolerance(dict(spec=spec), version)["result"]["passed"] == 2
    assert doc.path.read_bytes() == original
    with pytest.raises(ValueError):
        doc.edit(dict(op="tolerancing", spec=spec.replace("tilt_y_deg", "missing")), version)
    assert doc.path.read_bytes() == original
    updated = doc.edit(dict(op="tolerancing", spec=spec), version)
    assert yaml.safe_load(doc.current()["tolerancing"]) == yaml.safe_load(spec)
    assert prepare_tolerance(doc.path).sensitivity()["passed"] == 2
    doc.edit(dict(op="undo"), updated)
    assert doc.path.read_bytes() == original


@pytest.mark.parametrize("method, name, marker", [
    ("worst_case", "fold", "Worst assembly"),
    ("robust_design", "robust", "Selected yield"),
    ("allocate", "cost", "Cost and yield"),
])
def test_search_exports_match_native_study(tmp_path, method, name, marker):
    doc, data = document(tmp_path, name)
    response = doc.tolerance(dict(method=method, seed=73), data["version"])
    assert response["result"] == getattr(prepare_tolerance(doc.path), method)(seed=73)
    assert marker in response["html"] and marker in response["csv"]
    assert "no global guarantee" in response["html"]
    if method != "worst_case":
        selected = next(r for r in rows(response["csv"]) if r["label"] == "Selected yield")
        assert float(selected["value"]) == response["result"]["selected"]["validation"]["yield"]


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


def test_changed_during_trace_does_not_publish(tmp_path, monkeypatch):
    doc, data = document(tmp_path)
    original = ToleranceStudy.sensitivity

    def changed(self, **options):
        doc.path.write_text(doc.original + "# edited elsewhere\n")
        return original(self, **options)

    monkeypatch.setattr(ToleranceStudy, "sensitivity", changed)
    with pytest.raises(StaleVersion):
        doc.tolerance({}, data["version"])
    assert not doc.solving.locked()


def test_panel_discards_outdated_requests_and_results():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node.js needed for viewer controls")
    source = Path("optomech/view/static/tolerance.js").read_text() + """
import assert from 'node:assert/strict';
const fields = {}, $ = key => fields[key] ||= {value:'', style:{},removeAttribute() {}};
let resolve, sent, entries=[];
const load=tolerancePanel({$, ready:()=>true, draftEntries:()=>entries,
  getJSON(url,req) { sent=JSON.parse(req.body); return new Promise(r=>resolve=r); }});
$('tolMethod').value='monte_carlo';
$('tolSamples').value='25';
$('tolSeed').value='12';
load({editor:{},version:'a',tolerancing:'errors: []'});
const submit=()=>$('tolForm').onsubmit({preventDefault(){}});
const pending=submit();
assert.equal(sent.samples,25);
assert.equal(sent.seed,12);
entries=[{name:'fold'}];
load.draftChanged();
resolve({html:'stale'});
await pending;
assert.ok($('tolFrame').hidden && $('tolExports').hidden);
$('tolSpec').value='draft';
$('tolForm').oninput();
const next=submit();
assert.deepEqual(sent.entries,entries);
assert.equal(sent.spec,'draft');
resolve({html:'fresh'});
await next;
assert.equal($('tolFrame').srcdoc,'fresh');
assert.ok(!$('tolExports').hidden);
load({editor:{},version:'b',tolerancing:'errors: []'});
assert.equal($('tolSpec').value,'draft');
assert.ok($('tolFrame').hidden && $('tolExports').hidden);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=source, text=True, check=True)
