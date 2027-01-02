"""Validate the native YAML-to-report path against ordinary scene construction and trace."""

import json
from pathlib import Path

import numpy as np
import pytest

from optomech import geometric_trace, load_scene, trace, wave

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_thermal_bench_traces_only_reference_geometry(tmp_path):
    from optomech import trace_report
    from optomech._native import native
    from optomech.geometric import _material, _part

    path = EXAMPLES / "thermal/housing.yaml"
    text = path.read_text()
    fixed = tmp_path / "fixed.yaml"
    fixed.write_text(text.split("\nthermal:")[0])
    reference = trace_report(load_scene(fixed), collisions="skipped")
    report = trace_report(load_scene(path), collisions="skipped")
    assert report["detectors"] == reference["detectors"]
    assert report["diagnostics"] == [
        "Traced reference geometry only. Run optomech thermal to evaluate the temperature cases."
    ]
    assert not reference["diagnostics"]
    assert json.loads(native.inline_report(text, _part, _material, 1, False)) == report
    compact = geometric_trace(path)
    assert compact["diagnostics"] == report["diagnostics"]
    assert compact["detectors"] == geometric_trace(fixed)["detectors"]

    fixed.write_text(fixed.read_text() + "\nthermal: []\n")
    for read in (load_scene, geometric_trace):
        with pytest.raises(ValueError, match="expected thermal mapping"):
            read(fixed)


def test_indexed_scene_preserves_clips_and_blockers(tmp_path):
    path = tmp_path / "apertures.yaml"
    scene = {
        "sources": [dict(name="beam", type="collimated", position=[0, 0, 0], yaw_deg=0,
                         diameter=10, wavelength_nm=550, rays=513)],
        "elements": [
            dict(name="sample", type="monitor", position=[10, 0, 0], yaw_deg=0, diameter=7),
            dict(name="sensor", type="detector", position=[40, 0, 0], yaw_deg=0, size=[6, 6]),
        ],
        "obstacles": [dict(name="bar", center=[25, 0, 0], size=[1, 2, 8], yaw_deg=21)],
    }
    path.write_text(json.dumps(scene))
    reference = geometric_trace(path, hits=True)
    assert reference["rays_blocked"] and reference["hits"]
    assert sum(s["clipped"] for s in reference["surfaces"]) > 0

    # Force a tree walk with the active objects spread across several leaves.
    scene["elements"].extend(
        dict(name=f"side{i}", type="mirror", position=[2 * i, 30 * (-1)**i, 0],
             yaw_deg=0, diameter=9, reflectance=1)
        for i in range(24)
    )
    path.write_text(json.dumps(scene))
    indexed = geometric_trace(path, hits=True)
    assert indexed["surfaces"][:2] == reference["surfaces"]
    for key in ("blocked", "hits", "detectors", "rays_escaped", "rays_blocked"):
        assert indexed[key] == reference[key]


def test_bench_report_tracks_obstructions_and_separate_return_wavefronts(tmp_path):
    from optomech._native import native
    from optomech.analysis.report import summarize
    from optomech.geometric import _material, _part

    text = """
sources:
  - {name: laser, type: collimated, position: [0, 0, 0], yaw_deg: 0, diameter: 6, wavelength_nm: 633, rays: 51}
elements:
  - {name: plane, type: monitor, position: [10, 0, 0], yaw_deg: 0, diameter: 40}
  - {name: split, type: beamsplitter, position: [40, 0, 0], yaw_deg: 0, diameter: 22}
  - {name: sensor, part: CS235MU, position: [150, 0, 0], yaw_deg: 0}
obstacles:
  - {name: stop, center: [57, 0, 0], size: [1, 2, 6], yaw_deg: 21}
"""
    path = tmp_path / "bench.yaml"
    path.write_text(text, encoding="utf-8")
    scene = load_scene(path)
    report = json.loads(native.inline_report(text, _part, _material, 2, False))
    assert report["blocked"][0]["chief_ray_of"] == ["laser"]
    assert len(report["detectors"]["plane"]["wavefront_by_path"]) == 2
    assert report == summarize(scene, trace(scene, record_segments="report"), collisions="skipped")


@pytest.mark.parametrize("name", [
    "worst_field", "beam_expander", "clipped_beam", "achromat", "shaped_apertures",
    "plates/wedge", "prism_pair", "templates/fourier_4f_edu_fop2", "aom_double_pass",
    "cage_stack", "tilted_mount", "showcase/confocal_spectrometer",
])
def test_geometric_report(name):
    path = EXAMPLES / f"{name}.yaml"
    result = trace(load_scene(path))
    report = geometric_trace(path, hits=True)
    assert report["rays_launched"] == result.rays_launched
    assert report["rays_escaped"] == result.escaped
    assert report["rays_blocked"] == sum(b["rays"] for b in result.blockers)
    assert [s["hits"] for s in report["surfaces"]] == result.surface_hits
    assert report["collisions"] is None
    assert set(report["detectors"]) == set(result.detector_hits)
    for detector, ref in result.detector_hits.items():
        hits = [h for h in report["hits"] if h["detector"] == detector]
        np.testing.assert_array_equal([h["ray"] for h in hits], ref["ray"])
        for field in ("x", "y", "dir", "power", "opl", "wavelength_nm"):
            np.testing.assert_allclose([h[field] for h in hits], ref[field], atol=1e-11, rtol=1e-12)
        spot = report["detectors"][detector]
        assert spot["power"] == pytest.approx(ref["power"].sum(), rel=1e-12)
        if name == "worst_field":
            assert spot["by_source"]["near"]["best_focus_shift_mm"] == pytest.approx(-2)
            assert spot["by_source"]["far"]["best_focus_shift_mm"] == pytest.approx(2)
    if name == "beam_expander":
        assert report["mechanics"]["assemblies"]["L1"]["bolt_hole_mm"] == [50, -25]


def test_geometric_never_downgrades_unsupported_physics(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("coupling: {model: paraxial}\n" + (EXAMPLES / "fiber_to_fiber.yaml").read_text(encoding="utf-8"),
                      encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported coupling model"):
        geometric_trace(custom)
    path = tmp_path / "duplicate.yaml"
    path.write_text("elements: []\nelements: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        geometric_trace(path)


def test_native_ghost_paths_are_separate():
    path = EXAMPLES / "achromat.yaml"
    report = geometric_trace(path, ghosts=2, hits=True)
    assert report["hits"] == geometric_trace(path, hits=True)["hits"]
    ref = trace(load_scene(path), ghost_order=2, record_paths=True).ghost_hits["focus"]
    for field in ("order", "via", "ray", "power", "opl"):
        np.testing.assert_allclose([h[field] for h in report["ghost_hits"]], ref[field], atol=1e-14, rtol=1e-12)
    assert report["detectors"]["focus"]["ghosts"]["power"] == pytest.approx(ref["power"].sum(), rel=1e-12)


def test_native_polarization_and_incoherent_copies():
    for name in ("polarization", "michelson", "jones_confocal", "jones_circular"):
        path = EXAMPLES / f"{name}.yaml"
        report = geometric_trace(path, hits=True)
        reference = trace(load_scene(path), wave=False, record_paths=True)
        for detector, ref in reference.detector_hits.items():
            rows = [h for h in report["hits"] if h["detector"] == detector]
            np.testing.assert_array_equal([h["pol_copy"] for h in rows], ref["pol_copy"])
            j = np.array([h["jones"] for h in rows])
            np.testing.assert_allclose(j[:, :, 0] + 1j * j[:, :, 1], ref["jones"], atol=1e-13)
            np.testing.assert_allclose([h["power"] for h in rows], ref["power"], atol=1e-14, rtol=1e-12)


def test_native_interference_and_no_field(tmp_path):
    import yaml

    path = EXAMPLES / "michelson.yaml"
    bright = geometric_trace(path)["detectors"]["cam"]
    assert bright["wave"]["port_power"] == pytest.approx(2 * bright["power"], rel=1e-12)
    scene = yaml.safe_load(path.read_text(encoding="utf-8"))
    mirror = next(el for el in scene["elements"] if el["name"] == "M1")
    mirror["position"][0] += scene["sources"][0]["wavelength_nm"] * 1e-6 / 4
    dark = tmp_path / "dark.yaml"
    dark.write_text(yaml.safe_dump(scene), encoding="utf-8")
    assert geometric_trace(dark)["detectors"]["cam"]["wave"]["port_power"] < 1e-10
    clipped = EXAMPLES / "michelson_fringes.yaml"
    result = geometric_trace(clipped)["detectors"]["cam"]["wave"]
    hits = trace(load_scene(clipped)).detector_hits["cam"]
    assert result["port_power"] == pytest.approx(wave.port_power(hits)[0], abs=1e-11)
    assert result["visibility"] == pytest.approx(wave.visibility(hits)[0], abs=1e-11)
    assert geometric_trace(clipped, no_field=True)["field_calculated"] is False


def test_native_asphere_fiber_overlap(tmp_path):
    path = EXAMPLES / "fiber_to_fiber.yaml"
    scene = tmp_path / "field.yaml"
    scene.write_text(path.read_text(encoding="utf-8") + "\ncoupling: {model: field}\n", encoding="utf-8")
    field = geometric_trace(scene)["detectors"]["fiber_out"]["wave"]
    hits = trace(load_scene(scene)).detector_hits["fiber_out"]
    assert field["coupling"] == pytest.approx(wave.total_coupling(hits)[0], abs=1e-10)


def test_native_monitor_with_incoherent_background():
    path = EXAMPLES / "example_confocal.yaml"
    plane = geometric_trace(path)["detectors"]["sample_plane"]
    hits = trace(load_scene(path)).detector_hits["sample_plane"]
    assert plane["wave"]["port_power"] == pytest.approx(wave.port_power(hits)[0], abs=1e-11)
    assert plane["rays"] == len(hits["ray"])
