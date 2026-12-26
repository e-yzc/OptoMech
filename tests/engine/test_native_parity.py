"""Exercise both backend selections through the same designs the viewer ships."""

from pathlib import Path

import numpy as np
import pytest

from optomech import load_scene, trace, wave
from optomech.engine.trace import ghost_orders
from optomech.wave.field import field

native = pytest.importorskip("_optomech_native")
GALLERY = Path(__file__).resolve().parents[2] / "optomech/view/static/examples"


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


@pytest.mark.parametrize("path", sorted(GALLERY.glob("*.yaml")), ids=lambda path: path.stem)
def test_native_gallery(monkeypatch, path):
    calls = set()

    def track(name):
        kernel = getattr(native, name)

        def record(*args, **kwargs):
            calls.add(name)
            return kernel(*args, **kwargs)

        monkeypatch.setattr(native, name, record)

    for name in ("turn", "carry", "field_sum", "clip_reduce", "pair_kernel", "focus_neighbours",
                 "count_foci", "flood_signs"):
        track(name)

    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    reference, fields = _run(path)
    assert not calls

    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    actual, native_fields = _run(path)
    assert "clip_reduce" in calls
    if fields:
        assert {"turn", "field_sum", "pair_kernel", "focus_neighbours", "count_foci", "flood_signs"} <= calls
    if path.stem == "michelson":
        # Split wave rays exercise the child-ray transport kernel too.
        assert "carry" in calls
    if path.stem == "fiber_to_fiber":
        assert len(reference.ghost_hits["fiber_out"]["ray"]) > 0

    _compare(vars(actual), vars(reference), "trace")
    _compare(native_fields, fields, "field_and_gradient")
