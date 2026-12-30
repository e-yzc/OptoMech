"""What bounds a trace's memory: the clipping matrix reduced a piece at a time (none of its rays x surfaces held), the
segments a report reads (record_segments="report"), and the estimate check_rays refuses a scene at."""

from __future__ import annotations

import importlib
import json
import math
import tracemalloc

import numpy as np
import pytest

from optomech import trace_batches
from optomech.analysis.report import summarize
from optomech.engine.trace import trace
from optomech.scene import SceneError, build, check_rays, scene_from_dict

trace_mod = importlib.import_module("optomech.engine.trace")  # the module (the package exports the function by its name)


def _windows(n, rays=200, diameter=8.0, blocker=False):
    """A 10 mm beam through n flat N-BK7 windows of `diameter` in a row (each clips the beam's rim), a detector, and
    with `blocker` a box across part of the beam."""
    els = [{"name": f"W{i}", "type": "lens", "position": [20 + 6 * i, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
            "r2": math.inf, "thickness": 2, "diameter": diameter, "material": "N-BK7"} for i in range(n)]
    els.append({"name": "det", "type": "detector", "position": [40 + 6 * n, 0, 0], "axis": [1, 0, 0], "diameter": 30})
    src = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 10,
           "wavelength_nm": 587.6, "rays": rays}
    data = {"sources": [src], "elements": els}
    if blocker:
        data["obstacles"] = [{"name": "box", "center": [12, 4, 0], "size": [2, 4, 4]}]
    return scene_from_dict(data)


def test_streamed_launch_preserves_ids_and_whole_scene_limits():
    scene = _windows(1, rays=11, diameter=12)
    whole = trace(scene, ghost_order=2)
    batches = list(trace_batches(scene, batch_size=5, ghost_order=2, record_segments=True))
    assert [(b.first, b.stop) for b in batches] == [(0, 5), (5, 10), (10, 11)]
    for batch in batches:
        result = batch.result
        assert result.rays_launched == batch.stop - batch.first
        for group in ("detector_hits", "ghost_hits"):
            hits = getattr(whole, group)["det"]
            mask = (hits["ray"] >= batch.first) & (hits["ray"] < batch.stop)
            for key in ("ray", "power", "path", "opl"):
                np.testing.assert_array_equal(getattr(result, group)["det"][key], hits[key][mask])
        assert set(result.seg_ray) == set(range(batch.first, batch.stop))
    # Every batch fits separately. Only the cumulative first split crosses the ceiling.
    with pytest.raises(SceneError, match="max_rays"):
        list(trace_batches(scene, batch_size=5, ghost_order=1, max_rays=21))
    with pytest.raises(SceneError, match="ghost_budget"):
        list(trace_batches(scene, batch_size=1, ghost_order=1, ghost_budget=10))


def test_clipping_in_chunks_is_bit_for_bit(monkeypatch):
    """Rays taken through the clipping matrix a few at a time (CLIP_CHUNK_BYTES) give the same counts, powers and
    segments, bit for bit, as all at once."""
    scene = _windows(3)
    whole = trace(scene, ghost_order=2)
    monkeypatch.setattr(trace_mod, "CLIP_CHUNK_BYTES", 40)  # a few rays per kernel call
    parts = trace(scene, ghost_order=2)
    assert sum(whole.surface_clipped) > 0
    assert whole.surface_clipped == parts.surface_clipped
    assert np.array(whole.clipped_power).tobytes() == np.array(parts.clipped_power).tobytes()
    for f in ("seg_clipped", "seg_end", "seg_power"):
        assert getattr(whole, f).tobytes() == getattr(parts, f).tobytes(), f


def test_rays_passing_just_outside_many_apertures_hold_no_memory_for_it(monkeypatch):
    """4 000 rays each pass just outside all 400 apertures of a row of monitors (1.6 million clipping events, 26 MB
    held as events): the trace's peak memory is that of the same rays passing far from them."""

    def row(y):
        els = [{"name": f"m{i}", "type": "monitor", "position": [10 + 0.05 * i, 0, 0], "axis": [1, 0, 0],
                "diameter": 1.2} for i in range(400)]
        src = {"name": "s", "type": "collimated", "position": [0, y, 0], "axis": [1, 0, 0], "diameter": 0.5,
               "wavelength_nm": 633, "rays": 4000}
        return scene_from_dict({"sources": [src], "elements": els})

    def peak(scene):
        tracemalloc.start()
        try:
            res = trace(scene, record_segments=False)
            return tracemalloc.get_traced_memory()[1], res
        finally:
            tracemalloc.stop()

    near, far = row(0.9), row(5.0)  # the beam 0.65 to 1.15 mm off the monitors' axis (radius 0.6), or 5 mm
    monkeypatch.setattr(trace_mod, "CLIP_CHUNK_BYTES", 1 << 16)
    trace(near, record_segments=False)  # the kernels compiled or loaded before anything is measured
    (p_near, r_near), (p_far, r_far) = peak(near), peak(far)
    assert r_near.surface_clipped == [4000] * 400 and sum(r_far.surface_clipped) == 0
    # Measured: 3.27 and 3.25 MB (66 MB near while the events were kept).
    assert p_near < p_far + 1e6


def test_report_segments_give_the_same_report():
    """record_segments="report" keeps far fewer segments, and the report (chief rays, where a body stops rays) is the
    same as with every segment."""
    scene = _windows(2, blocker=True)
    full, few = trace(scene, ghost_order=2), trace(scene, ghost_order=2, record_segments="report")
    assert 0 < few.seg_ray.size < full.seg_ray.size
    a = summarize(scene, full, collisions="primitives")
    b = summarize(scene, few, collisions="primitives")
    assert a["blocked"] and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_check_rays_counts_the_surfaces():
    """The same rays pass in a scene of one window and are refused in one of 64, the estimate grown with its
    surfaces."""
    rays = int(0.75 * build.TRACE_BYTES_MAX / build.RAY_BYTES)
    check_rays(_windows(1, rays=rays))
    with pytest.raises(SceneError, match="optical surfaces.*--allow-large"):
        check_rays(_windows(64, rays=rays))
    check_rays(_windows(64, rays=rays), allow_large=True)
