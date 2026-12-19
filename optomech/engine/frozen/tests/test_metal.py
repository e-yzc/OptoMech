"""The Metal engine (metal.py: float32, one GPU thread per ray) against the compiled CPU engine (kernels.py, float64,
the reference), ray by ray and report by report, within float32 limits (engine.engines_agree in tests/verification,
which the verification suite also applies to every scene it traces). Skipped where there is no Metal: no MPS device,
or a torch without torch.mps.compile_shader."""

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from optomech import metal, scene_from_dict
from optomech.analysis.report import summarize
from optomech.scene import load_scene
from optomech.engine.trace import trace, trace_many

sys.path.insert(0, str(Path(__file__).parent / "verification"))
import engine as E  # noqa: E402

pytestmark = pytest.mark.skipif(not metal.available(), reason="no Metal: needs an MPS device and torch.mps.compile_shader")

EXAMPLES = sorted(Path(__file__).parent.parent.joinpath("examples").glob("*.yaml"))
WAVE = [p for p in EXAMPLES if any(s.wave for s in load_scene(p).sources)]

AL1225 = dict(r1=12.780, r2=math.inf, thickness=4.0, material="N-BK7", conic1=-0.6,
              asphere1=[1.842989761529e-6, -3.817225154451e-9, -2.434545726277e-11, 3.173049559587e-14,
                        -3.700237030871e-15, 6.510782069663e-17, -4.960414659811e-19])
# The verification systems (tests/verification), as scenes of their own: lenses
# (sphere, asphere, cemented pair), a mirror fold, a beamsplitter, total internal reflection, an ideal lens, shaped
# apertures, a holed mirror, a monitor and a lens rim.
SYSTEMS = {
    "singlet": ([E.beam(15.2, 20000)], [E.lens("L", 20, 50, -50, 5), E.detector(70)]),
    "asphere AL1225-B": ([E.beam(8.55, 20000)], [E.lens("L", 20, **AL1225, diameter=12.5), E.detector(50)]),
    "doublet": ([E.beam(15.2, 20000)], [E.lens("L1", 20, 60, -45, 6, "N-BK7"), E.lens("L2", 27, -44, -200, 2.5, "N-SF11"),
                                       E.detector(110)]),
    "tilted asphere": ([E.beam(8, 5000, axis=(1, 0.08, 0.03))], [E.lens("L", 20, **AL1225, diameter=12.5),
                                                                  E.detector(50, 60)]),
    "fold and split": ([E.beam(6, 5000)], [
        {"name": "M", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4},
        {"name": "BS", "type": "beamsplitter", "position": [50, 60, 0], "yaw_deg": 45, "diameter": 25.4,
         "reflectance": 0.3, "transmittance": 0.6},
        E.detector(0, 60, name="T", position=(50, 120, 0), axis=(0, 1, 0)),
        E.detector(0, 60, name="R", position=(-10, 60, 0), axis=(-1, 0, 0))]),
    "total internal reflection": ([E.beam(18, 4000)], [E.lens("L", 20, math.inf, -10, 8, 1.5, diameter=19),
                                                       E.detector(60, 400)]),
    "ideal lens": ([E.beam(10, 4000)], [{"name": "obj", "type": "ideal_lens", "position": [20, 0, 0], "axis": [1, 0, 0],
                                         "focal_length": 40, "diameter": 20}, E.detector(60)]),
    "shaped apertures": ([E.beam(20, 20000)], [
        {"name": "b1", "type": "block", "position": [10, 0, 0], "axis": [1, 0, 0], "aperture": {"ellipse": [2, 1]}},
        {"name": "b2", "type": "block", "position": [15, 0, 0], "axis": [1, 0, 0],
         "aperture": {"polygon": [[2, 2], [-3, 1.5], [-1, -3], [3, -1]]}},
        {"name": "m", "type": "monitor", "position": [20, 0, 0], "axis": [1, 0, 0], "aperture": {"rectangle": [16, 12]}},
        {"name": "ring", "type": "detector", "position": [40, 0, 0], "axis": [1, 0, 0],
         "aperture": {"annulus": [3, 9]}}]),
    "lens rim": ([E.beam(1e-6, 1, position=(0, 11.5, 0), axis=(1, 0.2, 0))], [
        E.lens("L", 20, 30, -30, 8, diameter=25.4), E.detector(80, 200)]),
}


def _scene(name):
    sources, elements = SYSTEMS[name]
    return scene_from_dict({"sources": sources, "elements": elements})


@pytest.mark.parametrize("block", [True, False])
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_metal_matches_compiled_on_the_examples(path, block):
    scene = load_scene(path)
    got = trace(scene, device="mps", block=block)
    assert (got.device, got.dtype) == ("mps", "float32")
    E.engines_agree(scene, trace(scene, block=block), got)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_metal_ghosts_match_compiled(path):
    """Ghost rays (two Fresnel reflections deep) ray by ray: the same rays reach each detector along the same paths,
    reflected at the same surfaces, and the light itself is untouched by them."""
    scene = load_scene(path)
    E.engines_agree(scene, trace(scene, ghost_order=2), trace(scene, device="mps", ghost_order=2))


@pytest.mark.parametrize("name", SYSTEMS)
def test_metal_matches_compiled_on_the_verification_systems(name):
    scene = _scene(name)
    ref = trace(scene, block=False)
    assert sum(h["ray"].numel() for h in ref.detector_hits.values()) > 0
    E.engines_agree(scene, ref, trace(scene, device="mps", block=False))


def _close(a, b, path=""):
    """Reports agree within float32 limits: counts to a few rays, lengths to 1e-3 mm (and 1e-3 relative), wavefronts to
    0.05 waves (float32 optical paths over some 300 mm), couplings to 2e-3 (fiber_confocal_widefield: 1.6e-3, 1.3e-3
    before power without a beamlet counted), and the field's other measures (waist, Rayleigh range, M^2: moments of a
    float32 phase) to 2e-2 relative or 2e-3 mm."""
    if isinstance(a, dict):
        # The power of rays without a beamlet is reported only where there is some: float32's neighbour offsets
        # (wave.DIFFERENTIAL) lose a few at the edge of a clipped beam.
        ka, kb = set(a) - {"power_without_beamlet"}, set(b) - {"power_without_beamlet"}
        assert ka == kb, path
        assert b.get("power_without_beamlet", 0.0) <= 0.02, path
        for k in ka:
            if k == "waist_shift_mm" and "rayleigh_range_mm" in a:  # where the waist is, to a tenth of its depth
                zr = np.asarray(a["rayleigh_range_mm"])
                assert (np.abs(np.asarray(a[k]) - np.asarray(b[k])) <= 0.1 * zr + 2e-3).all(), f"{path}.{k}"
                continue
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, str) and path.startswith(".diagnostics"):  # the same advice, its numbers to float32
        assert re.sub(r"[\d.]+", "#", a) == re.sub(r"[\d.]+", "#", b), path
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        if path not in (".device", ".dtype"):
            assert a == b, path
    elif isinstance(a, int):  # rays; beamlets lost with them at the edge of a clipped beam (see above)
        assert abs(a - b) <= (max(E.F32_RAYS, 0.05 * a) if path.endswith(".beamlets") else E.F32_RAYS), path
    else:
        rel, tol = 1e-3, 0.05 if "wavefront" in path else 2e-3 if "coupl" in path else 1e-3
        if ".wave." in path and "coupl" not in path:  # moments of the field, as on the torch GPU path
            rel, tol = 2e-2, 2e-3
        if path.endswith("_px"):  # 1e-3 mm in pixels of a few micrometres
            tol = 0.5
        assert a == pytest.approx(b, rel=rel, abs=tol, nan_ok=True), path


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_metal_reports_agree(path, monkeypatch):
    """The reports, the traced field included: the CPU reference takes float32's neighbour offsets here, so the
    fields differ only by float32 rounding (test_metal_coupling_agrees compares with float64's own offsets)."""
    import optomech.wave as wavemod

    scene = load_scene(path)
    got = summarize(scene, trace(scene, device="mps"), use_vendor=False)
    monkeypatch.setitem(wavemod.DIFFERENTIAL, torch.float64, wavemod.DIFFERENTIAL[torch.float32])
    _close(summarize(scene, trace(scene), use_vendor=False), got)


@pytest.mark.parametrize("path", WAVE, ids=lambda p: p.stem)
def test_metal_coupling_agrees(path, monkeypatch):
    """The traced field: fibre coupling and beam size. Against the CPU with the same neighbour offsets as float32
    uses (wave.DIFFERENTIAL), the field agrees to float32 phase (about 1e-3 in coupling). With float64's own, much
    smaller offsets the CPU keeps the beamlets of rays at the edge of a clipped beam, which float32 loses: their
    power counts as not coupled (power_without_beamlet), so the coupling may be lower by that much more."""
    import optomech.wave as wavemod

    scene = load_scene(path)

    def waves(res):
        rep = summarize(scene, res, use_vendor=False)["detectors"]
        return {name: d["wave"] for name, d in rep.items() if "wave" in d}

    got = waves(trace(scene, device="mps"))
    plain = waves(trace(scene))
    monkeypatch.setitem(wavemod.DIFFERENTIAL, torch.float64, wavemod.DIFFERENTIAL[torch.float32])
    same = waves(trace(scene))
    assert got.keys() == same.keys() and got
    for name, w in got.items():
        if "coupling" in w:
            assert w["coupling"] == pytest.approx(same[name]["coupling"], abs=2e-3), name
            lost = w.get("power_without_beamlet", 0.0) - plain[name].get("power_without_beamlet", 0.0)
            assert w["coupling"] == pytest.approx(plain[name]["coupling"], abs=1e-2 + lost), name


@pytest.mark.parametrize("block", [True, False])
def test_metal_batch_traces_each_scene_as_if_alone(block):
    """trace_many on the GPU puts every scene and its wave neighbour traces through one launch per bounce. Each result
    equals that scene's own Metal trace ray for ray (power sums only to float32 rounding: atomics add in any order)
    and agrees with the CPU batch."""
    scenes = [load_scene(p) for p in EXAMPLES] + [_scene(n) for n in SYSTEMS]
    batch = trace_many(scenes, device="mps", block=block)
    cpu = trace_many(scenes, block=block)
    for scene, got, ref in zip(scenes, batch, cpu):
        alone = trace(scene, device="mps", block=block)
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
        E.engines_agree(scene, ref, got)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_metal_segment_modes(path):
    """record_segments=False and "chief" change nothing but the segments kept, as on the CPU."""
    scene = load_scene(path)
    full = trace(scene, device="mps")
    chief = trace(scene, device="mps", record_segments="chief")
    none = trace(scene, device="mps", record_segments=False)
    m = torch.isin(full.seg_ray, torch.tensor(list(full.chief_ray_ids.values())))
    for f in ("seg_start", "seg_end", "seg_ray", "seg_surface", "seg_wavelength_nm", "seg_bounce", "seg_blocker"):
        assert torch.equal(getattr(full, f)[m], getattr(chief, f)), f
        assert getattr(none, f).shape[0] == 0, f
    for res in (chief, none):
        for f in E._COUNTS:
            assert getattr(res, f) == getattr(full, f), f
        assert set(res.detector_hits) == set(full.detector_hits)
        for name, h in full.detector_hits.items():
            for key in ("x", "y", "dir", "opl", "ray", "path"):
                assert torch.equal(res.detector_hits[name][key], h[key]), f"{name}.{key}"


def test_metal_stops_at_the_ray_and_bounce_limits():
    scene = load_scene(EXAMPLES[0])  # beam_expander: a cube splits the beam
    for kw in ({"max_rays": 400}, {"max_bounces": 3}):
        E.engines_agree(scene, trace(scene, **kw), trace(scene, device="mps", **kw))
    assert trace(scene, device="mps", max_rays=400).notes


def test_mps_runs_the_metal_kernels(monkeypatch):
    calls = []
    real = metal.bounces
    monkeypatch.setattr(metal, "bounces", lambda *a, **k: calls.append(1) or real(*a, **k))
    scene = load_scene(EXAMPLES[0])
    trace(scene, device="mps")
    trace(scene, device="gpu")
    trace(scene, device="mps", engine="metal")
    assert len(calls) == 3
    with pytest.raises(RuntimeError, match="Metal"):
        trace(scene, device="cpu", engine="metal")
    with pytest.raises(RuntimeError, match="no float64"):
        trace(scene, device="mps", dtype="float64")
