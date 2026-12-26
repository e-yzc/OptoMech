"""The optimizer must measure the exact placement and sampling shown after Apply."""

from pathlib import Path

import pytest

from optomech.view import documents

EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.mark.parametrize("min_coverage", [None, 0.2, 0.45])
def test_verify_resolved_mount_and_viewer_budget(tmp_path, monkeypatch, min_coverage):
    path = tmp_path / "bench.yaml"
    mount = "    mount: {optic_mount: LMR1/M}"
    text = (EXAMPLES / "clipped_beam.yaml").read_text().replace(mount, "")
    if min_coverage is not None:
        text += f"""
optimize:
  variables: [{{of: L1, vary: x, range: 10}}]
  objective:
    at: screen
    measure: rms_radius_mm
    min_coverage: {min_coverage}
"""
    path.write_text(text)
    doc = documents._SceneDoc(path, 37, "cpu")
    previous = doc.current()
    request = dict(move="L1", detector="screen", vary="x", range=10, iterations=3)
    baseline = doc.optimize(request, previous["version"])

    # Force a hardware change that clips the incoming beam at the final placement.
    def install_ring(candidate, moved):
        assert moved == {"L1"}
        return candidate.replace("  - name: L1", "  - name: L1\n" + mount), None

    monkeypatch.setattr(documents, "_resolve_auto_mounts", install_ring)
    result = doc.optimize(request, previous["version"])
    assert result["remounted"] and path.read_text() == text
    if min_coverage == 0.45:
        # 17/37 rays arrived without the ring, 16/37 with it.
        assert baseline["valid"] and not result["valid"]
        assert result["status"] == "verification_failed" and "token" not in result
        return
    doc.edit({"op": "optimize", "token": result["token"]}, previous["version"])
    saved = doc.current()
    assert mount in path.read_text() and "rays: 600" in path.read_text()
    assert saved["sources"][0]["rays"] == 37
    objective = min_coverage is not None
    start = result["initial_objective"] if objective else result["targets"][0]["start"]
    end = result["objective"] if objective else result["targets"][0]["value"]
    old = baseline["objective"] if objective else baseline["targets"][0]["value"]
    assert start == pytest.approx(previous["report"]["detectors"]["screen"]["rms_radius_mm"], abs=1e-6)
    assert end == pytest.approx(saved["report"]["detectors"]["screen"]["rms_radius_mm"], abs=1e-6)
    assert abs(old - end) > 0.1


def test_explicit_launch_counts_unchanged(tmp_path):
    path = tmp_path / "fields.yaml"
    path.write_text((EXAMPLES / "worst_field.yaml").read_text())
    doc = documents._SceneDoc(path, 37, "cpu")
    result = doc.optimize({"iterations": 3}, doc.current()["version"])
    assert result["rays_traced"] == 6 * result["evaluations"]
