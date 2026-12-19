"""The CUDA engine (cuda.py: Numba's CUDA target, one GPU thread per ray, compiled from the physics of kernels.py)
against the compiled CPU engine (kernels.py, float64, the reference), ray by ray and report by report: within float32
limits (engine.engines_agree, as for Metal) in float32, and to rounding in float64.

On a machine with an NVIDIA GPU, numba-cuda and a CUDA torch, these run on the GPU. Elsewhere they run in Numba's CUDA
simulator (pure Python, one thread per ray), which this module switches on for the process when nothing has imported
numba.cuda yet: so the scenes are traced with fewer rays (RAYS per source). The simulator checks the kernel logic and
the host side, not float32 rounding (it computes partly in float64), speed, atomics under contention, or that the
kernel compiles for a GPU: test_cuda_kernels_lower_for_the_gpu checks the last as far as it can without one.
Skipped where Numba has no CUDA target at all."""

import os
import subprocess
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pytest
import torch

ROOT = Path(__file__).parent.parent


def _cuda_target() -> bool:
    """Numba's CUDA target, on the GPU if there is one, else its simulator (switched on here, before the first import
    of numba.cuda; NUMBA_ENABLE_CUDASIM is put back afterwards, so nothing else inherits it)."""
    if not torch.cuda.is_available() and "numba.cuda" not in sys.modules:
        old = os.environ.get("NUMBA_ENABLE_CUDASIM")
        os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
        try:
            from numba.core import config

            config.reload_config()
            import numba.cuda  # noqa: F401
        except ImportError:
            return False
        finally:
            if old is None:
                os.environ.pop("NUMBA_ENABLE_CUDASIM", None)
            else:
                os.environ["NUMBA_ENABLE_CUDASIM"] = old
    from optomech import cuda

    return cuda.available()


HAVE_CUDA = _cuda_target()

from optomech import cuda, scene_from_dict  # noqa: E402
from optomech.engine import kernels as K  # noqa: E402
from optomech.analysis.report import summarize  # noqa: E402
from optomech.scene import load_scene  # noqa: E402
from optomech.engine.trace import _batch_engine, trace, trace_many  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "verification"))
import engine as E  # noqa: E402
from test_compiled import assert_same  # noqa: E402
from test_metal import EXAMPLES, SYSTEMS, WAVE, _close  # noqa: E402

needs_cuda = pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA target: needs numba-cuda and an NVIDIA GPU, or "
                                                      "Numba's CUDA simulator")
SIM = HAVE_CUDA and cuda.simulated()
# Rays per source: all of them on a GPU. In the simulator WAVE_RAYS for a wave source (its field needs some 200 at a
# detector), and SIM_TOTAL shared by the others, at least MIN_RAYS each.
WAVE_RAYS, SIM_TOTAL, MIN_RAYS = 300, 240, 12


def _small(scene):
    if SIM:
        plain = [s for s in scene.sources if not s.wave]
        for s in scene.sources:
            s.rays = min(s.rays, WAVE_RAYS if s.wave else max(MIN_RAYS, SIM_TOTAL // len(plain)))
    return scene


def _example(path):
    return _small(load_scene(path))


def _system(name):
    sources, elements = SYSTEMS[name]
    return _small(scene_from_dict({"sources": sources, "elements": elements}))


# ------------------------------------------------------------------------------- shared physics (no GPU needed)


def test_float32_physics_stays_in_float32():
    """The physics of kernels.py rebound to float32 (as cuda.py compiles it for the GPU) does all its arithmetic in
    float32: no value and no operation is widened to float64, except the float64 literals of the F(...) constants,
    which are converted once. Compiled on the CPU with Numba's typing, which the CUDA target shares."""
    from numba.core import types

    from optomech import mechanics

    F = np.float32
    ns = cuda.physics(F, nb.njit)
    scene = load_scene(ROOT / "examples" / "fiber_confocal.yaml")  # aspheres, mounts, a detector
    surfaces, bodies = scene.traced_surfaces, mechanics.blockers(scene)
    sf, si, sa, sp, bf = K.pack_geometry(surfaces, bodies)
    sf, sa, sp, bf = (a.astype(F) for a in (sf, sa, sp, bf))
    ntab = K.index_table(surfaces, np.array([633.0])).astype(F)
    clip = np.empty(sf.shape[0], F)
    f = F
    bt, bk = ns["_nearest_ray"](f(0), f(0), f(0), f(1), f(0), f(0), len(surfaces), len(bodies), f(1e-3), True,
                                sf, si, sa, sp, bf, clip)
    assert str(ns["_nearest_ray"].nopython_signatures[0].return_type) == "Tuple(float32, int64)"
    ns["_interact_ray"](0, f(1), f(0), f(0), f(0), f(1), f(0), f(0), f(1), f(1), f(0), 0, 0, True, 7, 1000003,
                        sf, si, sa, ntab)

    def wide(t):
        return isinstance(t, types.Float) and t.bitwidth == 64

    bad = []
    for name in K.PHYSICS:
        assert ns[name].overloads, f"{name} was not compiled"
        for cres in ns[name].overloads.values():
            ann = cres.type_annotation
            for var, t in ann.typemap.items():
                if not var.startswith("$const") and (wide(t) or (isinstance(t, types.BaseTuple)
                                                                 and any(wide(x) for x in t))):
                    bad.append(f"{name}: {var} is {t}")
            for inst, sig in ann.calltypes.items():
                if sig is not None and any(wide(a) for a in sig.args) and sig.return_type != types.float32:
                    bad.append(f"{name}: {inst} takes {sig}")
    assert not bad, "\n".join(bad)


_LOWER = r"""
import sys, types as pytypes
import numpy as np, numba
from numba.core import types
import numba.cuda
if getattr(numba.cuda, "implementation", "") != "Built-in":
    sys.exit(77)  # numba-cuda's target: its internals differ (and on a GPU the kernel is compiled for real)
try:
    import numba.cuda.dispatcher as D
    from numba.cuda.cudadrv import nvvm
    from numba.cuda.compiler import compile_cuda
    nvvm._datalayout_i128
except (ImportError, AttributeError):
    sys.exit(77)  # not Numba's built-in CUDA target: nothing to check this way
# No GPU and no libNVVM here: a device of compute capability 7.5, and NVVM's data layout and IR version.
D.get_current_device = lambda: pytypes.SimpleNamespace(compute_capability=(7, 5))
class NVVM:
    data_layout = nvvm._datalayout_i128
    def get_ir_version(self):
        return (2, 0, 3, 1)
nvvm.NVVM = NVVM
from optomech import cuda as C
for F in (np.float32, np.float64):
    A = lambda dt, nd: types.Array(numba.from_dtype(np.dtype(dt)), nd, "C")
    f, i4, i8 = numba.from_dtype(np.dtype(F)), np.int32, np.int64
    sig = (A(F, 2), A(i4, 2), A(i8, 1), A(F, 3), A(i4, 3), A(F, 3), A(F, 4), A(F, 3), A(F, 4), A(i4, 1), A(i4, 1),
           A(i4, 1), A(i4, 2), A(F, 2), A(i8, 1), A(i8, 1), A(np.float64, 1), A(F, 2), A(i4, 2), A(i8, 2), A(F, 2),
           A(i4, 2), A(i8, 2), A(i4, 2), A(i8, 2)) + (types.int64,) * 6 + (types.boolean, f, f)
    ir = compile_cuda(C.kernel(F, 16).py_func, types.void, sig, cc=(7, 5)).library.get_llvm_str()
    assert "nvptx64" in ir and "atomicrmw" in ir, np.dtype(F).name
print("ok")
"""


@pytest.mark.skipif(torch.cuda.is_available(), reason="on a GPU the other tests compile the kernel for real")
def test_cuda_kernels_lower_for_the_gpu():
    """Without a GPU, the bounce kernel and the shared physics still go through the CUDA target's typing and lowering
    to NVPTX LLVM IR, in float32 and float64 (Numba's built-in CUDA target, with a stand-in device and NVVM: only
    the last step, NVVM to PTX, is not run). This is what catches code the CUDA target does not support, which the
    simulator (pure Python) would run. Skipped where Numba's CUDA target is not the built-in one."""
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_ENABLE_CUDASIM"}
    r = subprocess.run([sys.executable, "-c", _LOWER], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    if r.returncode == 77:
        pytest.skip("Numba's CUDA target is not the built-in one")
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


# ----------------------------------------------------------------------------- the engine against the reference


@needs_cuda
@pytest.mark.parametrize("block", [True, False])
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_cuda_matches_compiled_on_the_examples(path, block):
    scene = _example(path)
    got = trace(scene, device="cuda", block=block)
    assert (got.device, got.dtype) == ("cuda", "float32")
    E.engines_agree(scene, trace(scene, block=block), got)


@needs_cuda
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_cuda_float64_matches_compiled_to_rounding(path):
    """In float64 the CUDA kernels are the CPU kernels' own source: the same rays, counts and hits, to rounding (the
    order of the power sums, and the last bits of powers and square roots on another target)."""
    scene = _example(path)
    got = trace(scene, device="cuda", dtype="float64")
    assert (got.device, got.dtype) == ("cuda", "float64")
    assert_same(trace(scene), got, tol=1e-9)


@needs_cuda
@pytest.mark.parametrize("name", SYSTEMS)
def test_cuda_matches_compiled_on_the_verification_systems(name):
    scene = _system(name)
    ref = trace(scene, block=False)
    assert sum(h["ray"].numel() for h in ref.detector_hits.values()) > 0
    E.engines_agree(scene, ref, trace(scene, device="cuda", block=False))
    assert_same(ref, trace(scene, device="cuda", dtype="float64", block=False), tol=1e-9)


@needs_cuda
@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.stem in ("beam_expander", "fiber_to_fiber")],
                         ids=lambda p: p.stem)
def test_cuda_ghosts_match_compiled(path):
    """Ghost rays (two Fresnel reflections deep): within float32 limits in float32, to rounding in float64."""
    scene = _example(path)
    ref = trace(scene, ghost_order=2)
    assert ref.ghost_hits
    E.engines_agree(scene, ref, trace(scene, device="cuda", ghost_order=2))
    assert_same(ref, trace(scene, device="cuda", dtype="float64", ghost_order=2), tol=1e-9)


def _same_report(a, b, path=""):
    """Reports equal but for the last printed digit of a float (float64 engines: the same rays to rounding)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            if k not in ("device", "dtype"):
                _same_report(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same_report(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and not isinstance(b, bool):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-6, nan_ok=True), path
    else:
        assert a == b, path


def _sim_close(ref, got):
    """_close for the simulator's few rays: the float32 field and the beam's tilt (a mean of 300 directions, to about
    1e-3 mrad) move from float64 beyond the full-beam tolerances, by the same amount on Metal (test_cuda_report_equals_
    metal); the field is left to test_cuda_coupling_agrees, the tilt compared to 5e-3 mrad."""
    for name, d in ref["detectors"].items():
        g = got["detectors"][name]
        d.pop("wave", None), g.pop("wave", None)
        if "tilt_mrad" in d:
            np.testing.assert_allclose(g.pop("tilt_mrad"), d.pop("tilt_mrad"), atol=5e-3, err_msg=name)
    _close(ref, got)


@needs_cuda
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_cuda_reports_agree(path, monkeypatch):
    """The reports, the traced field included: the CPU reference takes float32's neighbour offsets here, as in
    test_metal_reports_agree (in the simulator, _sim_close). The float64 report must be the CPU's."""
    import optomech.wave as wavemod

    scene = _example(path)
    got = summarize(scene, trace(scene, device="cuda"), use_vendor=False)
    got64 = summarize(scene, trace(scene, device="cuda", dtype="float64"), use_vendor=False)
    ref64 = summarize(scene, trace(scene), use_vendor=False)
    monkeypatch.setitem(wavemod.DIFFERENTIAL, torch.float64, wavemod.DIFFERENTIAL[torch.float32])
    ref = summarize(scene, trace(scene), use_vendor=False)
    (_sim_close if SIM else _close)(ref, got)
    _same_report(ref64, got64)


@needs_cuda
@pytest.mark.skipif("not __import__('optomech.metal').metal.available()", reason="no Metal to compare with")
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_cuda_report_equals_metal(path):
    """Where both run (the simulator on a Mac), the CUDA engine's float32 report is the Metal engine's (both float32,
    with float32's neighbour offsets for the field), and its field (coupling, waist, Rayleigh range, M^2 at every
    detector) to float32 rounding."""
    scene = _example(path)
    got = summarize(scene, trace(scene, device="cuda"), use_vendor=False)
    metal = summarize(scene, trace(scene, device="mps"), use_vendor=False)
    for name, d in metal["detectors"].items():
        for key in ("coupling", "waist_shift_mm", "rayleigh_range_mm", "m2"):
            if key in d.get("wave", {}):
                np.testing.assert_allclose(got["detectors"][name]["wave"][key], d["wave"][key], rtol=1e-4, atol=1e-6,
                                           err_msg=f"{name}.{key}")
    _close(metal, got)


@needs_cuda
@pytest.mark.parametrize("path", WAVE, ids=lambda p: p.stem)
def test_cuda_coupling_agrees(path, monkeypatch):
    """Fibre coupling of the traced field: to float32 phase against the CPU with float32's neighbour offsets, and to
    float64 rounding in float64 (the same offsets as the CPU's own)."""
    import optomech.wave as wavemod

    scene = _example(path)

    def waves(res):
        rep = summarize(scene, res, use_vendor=False)["detectors"]
        return {name: d["wave"] for name, d in rep.items() if "wave" in d}

    got64, plain = waves(trace(scene, device="cuda", dtype="float64")), waves(trace(scene))
    got = waves(trace(scene, device="cuda"))
    monkeypatch.setitem(wavemod.DIFFERENTIAL, torch.float64, wavemod.DIFFERENTIAL[torch.float32])
    same = waves(trace(scene))
    assert got.keys() == same.keys() == got64.keys() and got
    for name, w in got.items():
        if "coupling" in w:  # 300 rays in the simulator: a few 1e-3 in float32, as on Metal (see above)
            assert w["coupling"] == pytest.approx(same[name]["coupling"], abs=5e-3 if SIM else 2e-3), name
            assert got64[name]["coupling"] == pytest.approx(plain[name]["coupling"], abs=1e-9), name


@needs_cuda
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_batch_traces_each_scene_as_if_alone(dtype):
    """trace_many on the GPU puts every scene and its wave neighbour traces through one launch per bounce. Each result
    equals that scene's own CUDA trace ray for ray (power sums only to rounding: atomics add in any order) and agrees
    with the CPU batch."""
    if SIM:  # a few scenes of each kind: a split, a wave source, mounts, shaped apertures, a fold
        scenes = [_example(EXAMPLES[0]), _example(ROOT / "examples" / "fiber_to_fiber.yaml"),
                  _example(ROOT / "examples" / "clipped_beam.yaml"), _system("shaped apertures"),
                  _system("fold and split"), _system("asphere AL1225-B")]
    else:
        scenes = [_example(p) for p in EXAMPLES] + [_system(n) for n in SYSTEMS]
    batch = trace_many(scenes, device="cuda", dtype=dtype)
    cpu = trace_many(scenes)
    for scene, got, ref in zip(scenes, batch, cpu):
        alone = trace(scene, device="cuda", dtype=dtype)
        for f in E._COUNTS:
            assert getattr(got, f) == getattr(alone, f), f
        for f in E._POWERS:
            np.testing.assert_allclose(getattr(got, f), getattr(alone, f), rtol=1e-5, atol=1e-9, err_msg=f)
        assert [(x["rays"], x["chief_ray_of"]) for x in got.blockers] == [(x["rays"], x["chief_ray_of"])
                                                                          for x in alone.blockers]
        for f in ("seg_start", "seg_end", "seg_ray", "seg_surface", "seg_bounce", "seg_blocker"):
            assert torch.equal(getattr(got, f), getattr(alone, f)), f
        assert set(got.detector_hits) == set(alone.detector_hits)
        for name, h in alone.detector_hits.items():
            for key, v in h.items():
                assert torch.equal(got.detector_hits[name][key], v), f"{name}.{key}"
        if dtype == "float32":
            E.engines_agree(scene, ref, got)
        else:
            assert_same(ref, got, tol=1e-9)


@needs_cuda
@pytest.mark.parametrize("path", [EXAMPLES[0], ROOT / "examples" / "fiber_confocal.yaml"], ids=lambda p: p.stem)
def test_cuda_segment_modes(path):
    """record_segments=False and "chief" change nothing but the segments kept, as on the CPU."""
    scene = _example(path)
    full = trace(scene, device="cuda")
    chief = trace(scene, device="cuda", record_segments="chief")
    none = trace(scene, device="cuda", record_segments=False)
    m = torch.isin(full.seg_ray, torch.tensor(list(full.chief_ray_ids.values())))
    for f in ("seg_start", "seg_end", "seg_ray", "seg_surface", "seg_wavelength_nm", "seg_bounce", "seg_blocker"):
        assert torch.equal(getattr(full, f)[m], getattr(chief, f)), f
        assert getattr(none, f).shape[0] == 0, f
    for res in (chief, none):
        for f in E._COUNTS:
            assert getattr(res, f) == getattr(full, f), f
        for name, h in full.detector_hits.items():
            for key in ("x", "y", "dir", "opl", "ray", "path"):
                assert torch.equal(res.detector_hits[name][key], h[key]), f"{name}.{key}"


@needs_cuda
def test_cuda_stops_at_the_ray_and_bounce_limits():
    scene = _example(EXAMPLES[0])  # beam_expander: a cube splits the beam
    for kw in ({"max_rays": scene.sources[0].rays + 20}, {"max_bounces": 3}):
        E.engines_agree(scene, trace(scene, **kw), trace(scene, device="cuda", **kw))
    assert trace(scene, device="cuda", max_rays=scene.sources[0].rays + 20).notes


@needs_cuda
def test_cuda_device_runs_the_cuda_kernels(monkeypatch):
    calls = []
    real = cuda.bounces
    monkeypatch.setattr(cuda, "bounces", lambda *a, **k: calls.append(k.get("dtype")) or real(*a, **k))
    scene = _example(EXAMPLES[1])
    trace(scene, device="cuda")
    trace(scene, device="cuda", dtype="float64", engine="cuda")
    trace_many([scene, scene], device="cuda")
    assert calls == ["float32", "float64", "float32"]


def test_engine_choice_without_cuda(monkeypatch):
    """Without the CUDA kernels a CUDA device falls back to the compiled CPU engine in float64, with a note that names
    the device and what is missing; engine="cuda" says what is missing; engine="torch" is gone."""
    from optomech.scene import SceneError

    monkeypatch.setattr(cuda, "available", lambda: False)
    engine, dtype, note = _batch_engine("cuda", None, "auto")
    assert (engine, dtype) == ("cpu", "float64")
    assert note.startswith("device 'cuda' in float32 was asked for, but the CUDA engine needs numba-cuda")
    assert _batch_engine("cuda", "float64", "auto")[:2] == ("cpu", "float64")
    with pytest.raises(RuntimeError, match="numba-cuda"):
        _batch_engine("cuda", "float32", "cuda")
    monkeypatch.setattr(cuda, "available", lambda: True)
    assert _batch_engine("cuda", "float64", "auto") == ("cuda", "float64", None)
    assert _batch_engine("cuda", None, "auto") == ("cuda", "float32", None)
    with pytest.raises(RuntimeError, match="CUDA engine"):
        _batch_engine("cpu", "float64", "cuda")
    assert _batch_engine("cpu", None, "auto") == ("cpu", "float64", None)
    with pytest.raises(SceneError, match="engine 'torch' was removed"):
        _batch_engine("cuda", "float32", "torch")
    with pytest.raises(ValueError, match="engine"):
        _batch_engine("cuda", "float32", "opencl")


def test_largest_scene_sets_the_kernel_size():
    assert [cuda.size_class(n) for n in (0, 1, 16, 17, 40)] == [16, 16, 16, 32, 48]
