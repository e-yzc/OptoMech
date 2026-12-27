"""Exercise both backend selections through the same designs the viewer ships."""

from pathlib import Path

import numpy as np
import pytest

from optomech import load_scene, trace, wave
from optomech.engine.trace import ghost_orders
from optomech.wave.field import field

native = pytest.importorskip("_optomech_native")
ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "optomech/view/static/examples"
# The gallery's confocal grating traces a single order. Exercise additional orders,
# explicit polarization and monitor crossings on three more shipped designs.
EXTRA = [ROOT / f"examples/{name}.yaml" for name in ("spectrometer", "polarization", "shaped_apertures")]


def _run(path):
    scene = load_scene(path)
    result = trace(scene, device="cpu", ghost_order=ghost_orders(scene))
    fields = {}
    for detector, hits in result.detector_hits.items():
        for i, beam in enumerate(wave.groups(hits)):
            # Sample the centre and actual ray intercepts so probes follow each spot's own scale.
            pts = np.vstack((beam.q.mean(axis=0), beam.q[::max(1, len(beam.q) // 8)]))
            fields[detector, i] = (field(beam, pts, grad=True), wave.field_power(beam))
    return result, fields


def _compare(actual, reference, path):
    if isinstance(reference, dict):
        assert actual.keys() == reference.keys(), path
        for key, value in reference.items():
            _compare(actual[key], value, f"{path}.{key}")
    elif isinstance(reference, (tuple, list)):
        assert len(actual) == len(reference), path
        for i, value in enumerate(reference):
            _compare(actual[i], value, f"{path}[{i}]")
    elif isinstance(reference, np.ndarray) and reference.dtype.kind in "fc":
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-10, strict=True, err_msg=path)
    elif isinstance(reference, float):
        assert actual == pytest.approx(reference, rel=1e-10, abs=1e-10), path
    else:
        np.testing.assert_array_equal(actual, reference, err_msg=path)


@pytest.mark.parametrize("path", sorted(GALLERY.glob("*.yaml")) + EXTRA, ids=lambda path: path.stem)
def test_native_gallery(monkeypatch, path):
    calls = set()

    def track(name):
        kernel = getattr(native, name)

        def record(*args, **kwargs):
            calls.add(name)
            return kernel(*args, **kwargs)

        monkeypatch.setattr(native, name, record)

    for name in ("nearest", "interact", "interact_pol", "orders", "tally", "segments", "offspring", "regroup",
                 "turn", "carry", "field_sum", "clip_reduce", "pair_kernel", "focus_neighbours",
                 "count_foci", "flood_signs"):
        track(name)

    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    reference, fields = _run(path)
    assert not calls

    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual, native_fields = _run(path)
    assert {"nearest", "clip_reduce", "tally", "offspring", "regroup"} <= calls
    if path.stem != "polarization":
        # A dense ray bundle that hits a surface on every bounce needs no segment packing.
        assert {"interact", "segments"} <= calls
    if path.stem in ("polarization", "michelson"):
        assert "interact_pol" in calls
    if path.stem == "spectrometer":
        assert "orders" in calls
    if fields:
        assert {"turn", "field_sum", "pair_kernel", "focus_neighbours", "count_foci", "flood_signs"} <= calls
    if path.stem == "michelson":
        # Split wave rays exercise the child-ray transport kernel too.
        assert "carry" in calls
    if path.stem == "fiber_to_fiber":
        assert len(reference.ghost_hits["fiber_out"]["ray"]) > 0

    _compare(vars(actual), vars(reference), "trace")
    _compare(native_fields, fields, "field_and_gradient")


@pytest.mark.slow
@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.yaml")), ids=lambda path: path.stem)
def test_native_example(monkeypatch, path):
    """Compare unmodified examples including large confocal and fibre designs."""
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    reference, fields = _run(path)
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual, native_fields = _run(path)
    _compare(vars(actual), vars(reference), "trace")
    _compare(native_fields, fields, "field_and_gradient")


@pytest.mark.parametrize("radius", [51.5, [51.5, 82.0]])
def test_aspheric_intersections_and_refraction(monkeypatch, radius):
    """The two Newton solvers and their normals must agree through both faces."""
    from optomech import scene_from_dict

    scene = scene_from_dict({
        "sources": [{"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "diameter": 20., "wavelength_nm": 587.6, "rays": 2049}],
        "elements": [
            {"name": "L", "type": "lens", "axis": [1, 0, 0], "position": [50, 0, 0],
             "diameter": 25.4, "thickness": 6., "material": "N-BK7",
             "r1": radius, "r2": -80., "asphere1": [2e-6, -1e-8], "asphere2": [1e-6]},
            {"name": "det", "type": "detector", "position": [90, 0, 0], "axis": [1, 0, 0], "size": [60, 60]},
        ],
    })
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    reference = trace(scene, device="cpu")
    assert len(reference.detector_hits["det"]["ray"]) > 1000
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    _compare(vars(trace(scene, device="cpu")), vars(reference), "trace")
