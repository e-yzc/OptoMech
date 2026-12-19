"""The compiled CPU path (kernels.py), the reference: its bounding-sphere culling against a plain search, a batch
against each scene traced alone, the segment modes, and where a trace runs when the engine of the device asked for
cannot (the GPU engines are frozen: optomech/engine/frozen)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from optomech.engine.trace import trace
from optomech.scene import SceneError, load_scene

trace_module = sys.modules["optomech.engine.trace"]  # the package exports the function under the module's name

# Every example, the polarized ones (examples/polarization.yaml, examples/isolator.yaml) included.
EXAMPLES = sorted(Path(__file__).parents[2].joinpath("examples").glob("*.yaml"))
PARAMS = EXAMPLES
COUNTS = ("surface_hits", "surface_clipped", "surface_wrong_medium", "surface_stopped", "surface_from_behind",
          "surface_through", "escaped", "total_internal_reflections", "stopped_at_bounce_limit")
POWERS = ("clipped_power", "stopped_power", "hit_power", "from_behind_power", "through_power")
# Detector fields compared to rounding. beam_Q and beam_c are left out: they are finite differences of neighbouring
# rays 1e-6 mm apart, so they carry rounding magnified about 1e6 in either engine; the report built from them is
# compared instead (test_reports_agree).
FIELDS = ("x", "y", "dir", "opl", "power", "wavelength_nm")


def assert_same(a, b, tol=1e-9):
    for f in COUNTS:
        assert getattr(a, f) == getattr(b, f), f
    for f in POWERS:
        np.testing.assert_allclose(getattr(a, f), getattr(b, f), rtol=1e-12, atol=1e-15, err_msg=f)
    assert [(x["rays"], x["chief_ray_of"]) for x in a.blockers] == [(x["rays"], x["chief_ray_of"]) for x in b.blockers]
    np.testing.assert_allclose([x["power"] for x in a.blockers], [x["power"] for x in b.blockers], rtol=1e-12)
    for f in ("seg_ray", "seg_surface", "seg_bounce", "seg_blocker"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    for f in ("seg_start", "seg_end"):
        assert np.allclose(getattr(a, f), getattr(b, f), rtol=0, atol=tol), f
    assert set(a.detector_hits) == set(b.detector_hits)
    for name, ha in a.detector_hits.items():
        hb = b.detector_hits[name]
        assert np.array_equal(ha["ray"], hb["ray"]) and np.array_equal(ha["path"], hb["path"]), name
        for f in FIELDS:
            assert np.allclose(ha[f], hb[f], rtol=tol, atol=tol), f"{name}.{f}"
    assert a.reflections.keys() == b.reflections.keys()
    for name, block in a.reflections.items():
        assert block.keys() == b.reflections[name].keys(), f"reflections.{name}"
        for f, x in block.items():
            assert np.array_equal(x, b.reflections[name][f]), f"reflections.{name}.{f}"
    assert a.ghost_order == b.ghost_order and set(a.ghost_hits) == set(b.ghost_hits)
    for name, ha in a.ghost_hits.items():
        hb = b.ghost_hits[name]
        for f in ("ray", "path", "order", "via"):
            assert np.array_equal(ha[f], hb[f]), f"ghost {name}.{f}"
        for f in FIELDS:
            assert np.allclose(ha[f], hb[f], rtol=tol, atol=tol), f"ghost {name}.{f}"
    assert a.ghost_segments.keys() == b.ghost_segments.keys()
    for f, x in a.ghost_segments.items():
        y = b.ghost_segments[f]
        assert np.array_equal(x, y) if f not in ("start", "end") else np.allclose(x, y, rtol=0, atol=tol), f"ghost {f}"


@pytest.mark.parametrize("path", PARAMS, ids=lambda p: p.stem)
def test_culling_changes_nothing(path, monkeypatch):
    scene = load_scene(path)
    culled = trace(scene)
    monkeypatch.setattr(trace_module, "CULL", False)
    assert_same(culled, trace(scene), tol=0)


def _crowd(n_lenses: int, seed: int):
    """A point source lighting a crowd of tilted lenses and mirrors in every direction ahead of it (many objects,
    rays that turn back, ghosts): what the spatial index must search as the plain loop does."""
    from optomech import scene_from_dict

    rng = np.random.default_rng(seed)
    elements = []
    for i in range(n_lenses):
        pos = [float(20 + 12 * i), *map(float, rng.uniform(-12, 12, 2))]
        axis = [1.0, *map(float, rng.uniform(-0.6, 0.6, 2))]
        if i % 3 == 2:
            elements.append({"name": f"M{i}", "type": "mirror", "position": pos, "axis": axis, "diameter": 25.4})
        else:
            elements.append({"name": f"L{i}", "type": "lens", "position": pos, "axis": axis, "r1": 40.0, "r2": -60.0,
                             "thickness": 4.0, "diameter": 25.4, "material": "N-BK7"})
    elements.append({"name": "screen", "type": "detector", "position": [float(30 + 12 * n_lenses), 0.0, 0.0],
                     "axis": [1.0, 0.0, 0.0], "diameter": 200.0})
    return scene_from_dict({"sources": [{"name": "p", "type": "point", "position": [0.0, 0.0, 0.0],
                                         "axis": [1.0, 0.0, 0.0], "half_angle_deg": 40, "wavelength_nm": 587.6,
                                         "rays": 3000}], "elements": elements})


def test_the_spatial_index_finds_what_the_plain_search_finds(monkeypatch):
    """The indexed search (_nearest_indexed) against every object tested in turn: the same hits, segments, ghosts and
    clipping, bit for bit, on a scene of many objects alone and in a batch with scenes too small to get an index."""
    from optomech.engine import kernels as K
    from optomech.engine.trace import trace_many

    crowd, small = _crowd(14, 0), _crowd(2, 1)
    nodes = [len(K.pack_index(p[0], p[4])[0]) for p in (K.pack_geometry(sc.traced_surfaces, []) for sc in (crowd, small))]
    assert nodes[0] > 1 and nodes[1] == 0
    indexed = trace(crowd, ghost_order=2)
    batch = trace_many([small, crowd, small], ghost_order=2)
    monkeypatch.setattr(trace_module, "INDEX", False)
    plain = trace(crowd, ghost_order=2)
    assert sum(plain.surface_hits) > 3000 and sum(plain.surface_clipped) > 0
    assert_same(indexed, plain, tol=0)
    assert_same(batch[1], plain, tol=0)
    for got in (batch[0], batch[2]):
        assert_same(got, trace(small, ghost_order=2), tol=0)


def test_a_ghost_budget_is_each_scenes_own_in_a_batch():
    """A scene whose ghosts pass the budget, in a batch with scenes whose ghosts do not: each as traced alone."""
    from optomech.engine.trace import trace_many

    crowd, small = _crowd(14, 0), _crowd(2, 1)
    budget = trace(crowd, ghost_order=2).ghost_segments["ray"].size // 2
    assert trace(small, ghost_order=2).ghost_segments["ray"].size < budget
    batch = trace_many([small, crowd, small], ghost_order=2, ghost_budget=budget)
    alone = trace(crowd, ghost_order=2, ghost_budget=budget)
    assert any("ghost rays stopped" in n for n in alone.notes) and batch[1].notes == alone.notes
    assert_same(batch[1], alone, tol=0)
    for got in (batch[0], batch[2]):
        assert not got.notes
        assert_same(got, trace(small, ghost_order=2, ghost_budget=budget), tol=0)


def _same_as_reference(res, ref, note):
    """A fallback trace: the float64 CPU trace, with one note first that names the device and what to pass."""
    assert (res.device, res.dtype) == ("cpu", "float64")
    assert res.notes[0].startswith(note) and "traced on the CPU in float64 instead" in res.notes[0]
    assert res.notes[1:] == ref.notes
    assert_same(res, ref, tol=0)


def test_float32_on_the_cpu_runs_the_kernels_in_float64():
    """There is no float32 engine on the CPU: the trace is the float64 one, and its notes say so."""
    from optomech.analysis.report import summarize

    scene = load_scene(EXAMPLES[0])
    ref = trace(scene)
    _same_as_reference(trace(scene, dtype="float32"), ref, "device 'auto' in float32 was asked for, but the CPU engine")
    report = summarize(scene, trace(scene, device="cpu", dtype="float32"), use_vendor=False)
    assert (report["device"], report["dtype"]) == ("cpu", "float64")
    assert any("device 'cpu' in float32" in d and "leave dtype at its default" in d for d in report["diagnostics"])


def test_a_gpu_device_traces_on_the_cpu_and_says_so():
    """The GPU engines are frozen: any other device traces on the CPU in float64, and the first note names the device
    and why. An engine by name is an error."""
    from optomech.engine.trace import trace_many

    scene = load_scene(EXAMPLES[0])
    ref = trace(scene)
    for device in ("mps", "cuda", "gpu", "meta"):
        _same_as_reference(trace(scene, device=device), ref,
                           f"device {device!r} in float32 was asked for, but the GPU engines (Metal, CUDA) are frozen")
    _same_as_reference(trace_many([scene], device="mps")[0], ref, "device 'mps' in float32 was asked for")
    _same_as_reference(trace(scene, device="cuda", dtype="float64"), ref, "device 'cuda' in float64 was asked for")
    for engine in ("metal", "cuda", "torch"):
        with pytest.raises(SceneError, match=f"engine '{engine}' is not available.*frozen"):
            trace(scene, device="cpu", engine=engine)


@pytest.mark.parametrize("block", [True, False])
def test_a_batch_traces_each_scene_as_if_alone(block):
    """trace_many puts every scene, and the neighbour traces of its wave sources, through the kernels together.
    Different scenes, padded to the largest, must not see each other: each result equals that scene's own trace."""
    from optomech.engine.trace import trace_many

    scenes = [load_scene(p) for p in EXAMPLES]
    batch = trace_many(scenes, block=block)
    assert len(batch) == len(scenes)
    for scene, got in zip(scenes, batch):
        alone = trace(scene, block=block)
        assert_same(got, alone, tol=0)
        for name, h in alone.detector_hits.items():
            for key in ("beam_c", "beam_Q"):
                if key in h:
                    assert np.array_equal(got.detector_hits[name][key], h[key]), f"{name}.{key}"


def _identical(a, b, where="result"):
    """Every field of two trace results the same, bit for bit: arrays by dtype, shape and bytes, floats by sign too."""
    import dataclasses

    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and (a.dtype, a.shape) == (b.dtype, b.shape), where
        assert a.tobytes() == b.tobytes(), where
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            _identical(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
    elif isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            _identical(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _identical(x, y, f"{where}[{i}]")
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes(), where
    else:
        assert a == b, where


# Scenes that take every branch of a bounce's bookkeeping: ghosts and their orders, max_rays, splits, diffraction
# orders, polarizers and fields, a traced field's neighbour traces (with children agreed across them), clipping,
# bodies that stop chief rays, the unpolarized retrace of an interferometer.
BOOKKEEPING = [("beam_expander", 2, True), ("spectrometer", 1, True), ("slm_steering", 0, "chief"),
               ("isolator", 2, True), ("michelson", 1, True), ("fiber_to_fiber", 1, "chief"),
               ("clipped_beam", 0, "chief"), ("dichroic_confocal", 2, False)]


@pytest.mark.parametrize("name, ghost_order, segments", BOOKKEEPING, ids=[c[0] for c in BOOKKEEPING])
def test_the_compiled_bookkeeping_is_the_numpy_loop(name, ghost_order, segments, monkeypatch):
    """A bounce's counts, segments, children and next rays in compiled passes (kernels.tally, segments, offspring,
    regroup) against the NumPy they replace (COMPILED_BOOKKEEPING False): every field of the result bit for bit, alone,
    with max_rays cutting a trace short, and in a batch with children kept above a share of their parent's power."""
    from optomech.engine.trace import trace_many

    scene = load_scene(Path(__file__).parents[2] / "examples" / f"{name}.yaml")
    other = load_scene(EXAMPLES[0])
    cut = 2 * sum(s.rays for s in scene.sources)

    def run():
        return (trace(scene, ghost_order=ghost_order, record_segments=segments),
                trace(scene, ghost_order=ghost_order, record_segments=segments, max_rays=cut),
                trace_many([scene, other, scene], ghost_order=ghost_order, record_segments=segments,
                           min_child_power=0.01))

    compiled = run()
    monkeypatch.setattr(trace_module, "COMPILED_BOOKKEEPING", False)
    _identical(compiled, run())


def test_an_empty_batch_is_empty():
    from optomech.engine.trace import trace_many

    assert trace_many([]) == []


@pytest.mark.parametrize("path", PARAMS, ids=lambda p: p.stem)
def test_without_segments_everything_else_is_the_same(path):
    """record_segments=False skips the bookkeeping of ray segments; hits, counts, powers and blockers are unchanged."""
    scene = load_scene(path)
    full = trace(scene)
    fast = trace(scene, record_segments=False)
    for f in COUNTS:
        assert getattr(fast, f) == getattr(full, f), f
    for f in POWERS:
        assert getattr(fast, f) == getattr(full, f), f
    assert fast.blockers == full.blockers and fast.notes == full.notes
    assert set(fast.detector_hits) == set(full.detector_hits)
    for name, h in full.detector_hits.items():
        for key, v in h.items():
            assert np.array_equal(fast.detector_hits[name][key], v), f"{name}.{key}"
    for f in SEGS:
        assert getattr(fast, f).shape[0] == 0, f


SEGS = ("seg_start", "seg_end", "seg_ray", "seg_surface", "seg_wavelength_nm", "seg_bounce", "seg_blocker")


@pytest.mark.parametrize("path", PARAMS, ids=lambda p: p.stem)
def test_chief_segments_are_the_chief_rays_of_the_full_record(path):
    """record_segments="chief" keeps exactly the segments of the chief rays (and light split from them), in the
    same order, and nothing else of the result changes; the report built on it is the same."""
    from optomech.analysis.report import summarize

    scene = load_scene(path)
    # Only ray zero of each source is a chief. Keep neighbours and split paths, but avoid
    # integrating thousands of beamlets twice to check which segments the report reads.
    # Graded filters need the specified sampling for their beamlet resolution diagnostic.
    if not any(s.profile is not None for s in scene.surfaces):
        for source in scene.sources:
            if source.wave:
                source.rays = min(source.rays, 128)
    full = trace(scene)
    chief = trace(scene, record_segments="chief")
    m = np.isin(full.seg_ray, list(full.chief_ray_ids.values()))
    for f in SEGS:
        assert np.array_equal(getattr(full, f)[m], getattr(chief, f)), f
    for f in COUNTS + POWERS:
        assert getattr(full, f) == getattr(chief, f), f
    # collisions do not read segments: the primitive check keeps the solid CAD check out of this comparison
    plain = {"use_vendor": False, "collisions": "primitives"}
    assert summarize(scene, full, **plain) == summarize(scene, chief, **plain)


def test_record_segments_takes_true_false_or_chief():
    with pytest.raises(ValueError, match="chief"):
        trace(load_scene(EXAMPLES[0]), record_segments="some")


def test_a_traced_field_needs_neither_torch_nor_scipy():
    """The package's dependencies are numpy and numba: a fibre coupling (the field, its pair sum, the neighbour
    search) and an optimize come out in a fresh process where torch, scipy and the CAD kernel cannot be imported."""
    import subprocess

    code = ("import sys\n"
            "for name in ('torch', 'scipy', 'build123d', 'OCP'):\n"
            "    sys.modules[name] = None\n"
            "from optomech.scene import load_scene\n"
            "from optomech.engine.trace import trace\n"
            "from optomech.analysis.report import summarize\n"
            "from optomech.optimize.solver import optimize\n"
            f"scene = load_scene({str(Path(__file__).parents[2] / 'examples' / 'fiber_to_fiber.yaml')!r})\n"
            "report = summarize(scene, trace(scene), collisions='primitives')\n"
            "assert 0.3 < report['detectors']['fiber_out']['wave']['coupling'] < 0.5\n"
            f"text = open({str(Path(__file__).parents[2] / 'examples' / 'fiber_confocal_draft.yaml')!r}).read()\n"
            "assert optimize(text, use_vendor=False, max_iterations=2)[0]['traces'] > 0\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_threads_tracing_at_once_get_the_result_of_one():
    """Parallel kernels are entered by one thread at a time (kernels.PARALLEL): Numba's workqueue layer ends the
    process otherwise. A fibre coupling runs the ray kernels, the field sum and the pair sum."""
    import json
    import threading

    from physics_bench import fibre_pair, gaussian, run

    def report():
        return json.dumps(run(fibre_pair(dx=0.002), source=gaussian(0.025, wavelength_nm=780, rays=200)),
                          sort_keys=True, default=str)

    want, got = report(), []
    threads = [threading.Thread(target=lambda: got.extend(report() for _ in range(3))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [want] * 12


@pytest.mark.parametrize("n", [1, 2, 7, 300])  # the grid has no size threshold: 300 points already search rings
def test_nearest_neighbours_are_those_of_a_plain_search(n):
    from optomech import wave
    from optomech.engine import spatial

    rng = np.random.default_rng(n)
    for pts in (rng.normal(size=(n, 2)), wave.sunflower(n), np.stack([np.linspace(0, 1, n), np.zeros(n)], 1),
                np.zeros((n, 2))):
        d = ((pts[:, None] - pts[None]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        want = np.argsort(d, 1, kind="stable")[:, :min(wave.NEIGHBOURS, n - 1)]  # nearest first, then by index
        assert np.array_equal(spatial.nearest(pts, wave.NEIGHBOURS), want)


@pytest.mark.parametrize("dim, scale", [(4, 2.0), (4, 0.2), (2, 5.0), (1, 3.0)])
def test_close_pairs_are_those_of_a_plain_search(dim, scale):
    from optomech.engine import spatial

    pts = np.random.default_rng(dim).normal(size=(400, dim)) * scale
    pts[:, 0] *= 0.01  # the widest axis is not the first
    want = {(i, int(j)) for i in range(len(pts))
            for j in np.nonzero(np.abs(pts[i] - pts[i + 1:]).max(1) <= 1)[0] + i + 1}
    got = spatial.close_pairs(pts)
    assert len(got) == len(want) and {tuple(x) for x in got.tolist()} == want
    assert spatial.close_pairs(pts[:1]).shape == (0, 2)
