"""What tests/verification held the GPU engines to, as it stood when they were frozen:
float32_devices and engines_agree from tests/verification/engine.py, and the two autouse fixtures of its conftest.py
that traced every scene of the suite on Metal and on CUDA as well. Kept as written then (torch tensors): not collected,
not maintained."""

def float32_devices() -> list[str]:
    """The float32 GPU engines that run here: Metal on an Apple GPU, CUDA on an NVIDIA GPU with numba-cuda (not
    Numba's simulator). The CPU engine is float64 only."""
    import torch

    from optomech import metal

    devices = ["mps"] if metal.available() else []
    if torch.cuda.is_available():
        from optomech import cuda

        devices += ["cuda"] if cuda.available() and not cuda.simulated() else []
    return devices


# ------------------------------------------------------------------------- the GPU engine against the reference

# float32 limits of the Metal engine (metal.py) against the float64 CPU engine, ray by ray. A ray that grazes an edge
# may fall either side of it in float32, so counts may differ by a few rays (F32_RAYS, plus 1e-4 of the rays
# launched); positions and optical paths agree to about 1e-7 of the path length (lengths in mm).
F32_RAYS = 3
F32_LENGTH = 1e-3
F32_SEGMENT = 5e-3  # segment ends: an escaping ray is drawn 100 mm on along its direction
F32_DIRECTION = 5e-5
F32_POWER = 1e-5  # relative
# Ghost rays reflected twice inside a strong asphere (AL1225-B) leave it with their float32 rounding amplified:
# fiber_confocal_widefield 2.1e-3 rad at the fibre, the same on the CUDA engine in float32 as on Metal.
F32_GHOST_DIRECTION = 3e-3

_COUNTS = ("surface_hits", "surface_clipped", "surface_wrong_medium", "surface_stopped", "surface_from_behind",
           "escaped", "total_internal_reflections", "stopped_at_bounce_limit")
_POWERS = ("clipped_power", "stopped_power", "hit_power", "from_behind_power")


def engines_agree(scene, ref, got) -> dict:
    """Assert that `got` (a float32 GPU trace) agrees with `ref` (the float64 CPU trace of the same scene) within
    float32 limits, ray by ray; return the largest disagreements found."""
    import torch

    from optomech.wave import PATH_MODULUS

    slack = F32_RAYS + 1e-4 * ref.rays_launched
    # The power one ray can carry: a Gaussian source weights its rays up to about 15 times their mean.
    p_ray = max([15 * s.power / s.rays for s in scene.sources] + [0.0])
    worst = {"rays": 0.0, "power": 0.0, "length": 0.0, "opl": 0.0, "direction": 0.0, "segment": 0.0}

    def note(key, value):
        worst[key] = max(worst[key], float(value))

    for f in _COUNTS:
        a, b = np.atleast_1d(getattr(ref, f)), np.atleast_1d(getattr(got, f))
        assert a.shape == b.shape, f
        d = np.abs(a - b).max(initial=0)
        note("rays", d)
        assert d <= slack, f"{f}: {a.tolist()} vs {b.tolist()}"
    for f in _POWERS:
        a, b = np.asarray(getattr(ref, f)), np.asarray(getattr(got, f))
        d = np.abs(a - b)
        note("power", d.max(initial=0))
        assert (d <= slack * p_ray + F32_POWER * np.abs(a)).all(), f"{f}: {a.tolist()} vs {b.tolist()}"
    assert len(ref.blockers) == len(got.blockers)
    for x, y in zip(ref.blockers, got.blockers):
        assert abs(x["rays"] - y["rays"]) <= slack, (x, y)
        assert abs(x["power"] - y["power"]) <= slack * p_ray + F32_POWER * abs(x["power"]), (x, y)
        assert x["chief_ray_of"] == y["chief_ray_of"], (x, y)
    assert ref.notes == got.notes

    # Detector hits, matched by ray and path key; ghost rays' hits the same way, with their order and reflections.
    assert set(ref.detector_hits) == set(got.detector_hits)
    assert ref.ghost_order == got.ghost_order and set(ref.ghost_hits) == set(got.ghost_hits)
    for name, ha, hb in [*((n, h, got.detector_hits[n]) for n, h in ref.detector_hits.items()),
                         *((n, h, got.ghost_hits[n]) for n, h in ref.ghost_hits.items())]:
        ka = (ha["ray"] * PATH_MODULUS + ha["path"])
        kb = (hb["ray"] * PATH_MODULUS + hb["path"])
        common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
        missing = ka.size + kb.size - 2 * common.size
        note("rays", missing)
        assert missing <= slack, f"{name}: {missing} rays reach it in one engine only"
        # A ghost ray's position carries its float32 direction error over its whole path, which turns back at
        # curved faces (fiber_confocal_draft: 9e-3 mm at a monitor some 200 mm back from the lens that reflected it),
        # and reflections inside a strong asphere amplify that error (F32_GHOST_DIRECTION).
        ghostly = "order" in ha
        for f, tol, key in (("x", F32_LENGTH, "length"), ("y", F32_LENGTH, "length"), ("opl", F32_LENGTH, "opl"),
                            ("dir", F32_DIRECTION, "direction")):
            d = (ha[f][ia] - hb[f][ib]).abs()
            if ghostly:
                tol = F32_GHOST_DIRECTION if f == "dir" else tol + F32_DIRECTION * ha["opl"][ia].abs()
            else:
                note(key, d.max() if d.size else 0)
            if f == "dir":
                d = d.max(-1).values if d.ndim > 1 else d
            assert bool((d <= tol).all()), f"{name}.{f}: {float((d - tol).max()):.3g} over its tolerance"
        # Relative to what the ray launched with as well as to what it keeps: near the critical angle a surface
        # passes T ~ cos(refraction angle), which float32 rounding of the incidence angle moves by about eps / cos^2
        # (the TIR system: a ray keeping 5% of its power agrees to 2.6e-4 of that, 4e-9 absolute).
        d = (ha["power"][ia] - hb["power"][ib]).abs()
        assert bool((d <= F32_POWER * (ha["power"][ia].abs() + p_ray) + 1e-12).all()), f"{name}.power"
        assert np.array_equal(ha["wavelength_nm"][ia], hb["wavelength_nm"][ib])
        if "order" in ha:
            assert np.array_equal(ha["order"][ia], hb["order"][ib]) and np.array_equal(ha["via"][ia], hb["via"][ib]), name

    # The chief rays take the same path, segment by segment.
    for rid in ref.chief_ray_ids.values():
        ma, mb = ref.seg_ray == rid, got.seg_ray == rid
        if not bool(ma.any()):
            continue
        for f in ("seg_surface", "seg_bounce", "seg_blocker"):
            assert np.array_equal(getattr(ref, f)[ma], getattr(got, f)[mb]), f"chief ray {rid}: {f}"
        d = (ref.seg_end[ma] - got.seg_end[mb]).abs().max()
        note("segment", d)
        assert float(d) <= F32_SEGMENT, f"chief ray {rid}: segment ends {float(d):.3g} apart"
    assert abs(ref.seg_ray.size - got.seg_ray.size) <= 4 * slack
    return worst


# ---- from tests/verification/conftest.py

@pytest.fixture(autouse=True)
def metal_alongside(monkeypatch):
    """Where the Metal engine runs (an Apple GPU), every scene the suite traces through engine.run is also traced on
    it, and must agree with the float64 trace ray by ray within float32 limits (engine.engines_agree). The test
    itself checks the float64 trace, as always."""
    from optomech import metal

    if not metal.available():
        yield
        return
    import engine as E

    from optomech import trace

    real = E.run

    def run(sources, elements, block: bool = False, report: bool = True):
        scene, res, rep = real(sources, elements, block=block, report=report)
        E.engines_agree(scene, res, trace(scene, device="mps", block=block))
        return scene, res, rep

    monkeypatch.setattr(E, "run", run)
    yield


@pytest.fixture(autouse=True)
def cuda_alongside(monkeypatch):
    """Where the CUDA engine runs on an NVIDIA GPU (numba-cuda and a CUDA torch; not Numba's simulator, which is too
    slow for these ray counts), every scene the suite traces through engine.run is also traced on it, in float32
    within float32 limits (engine.engines_agree) and in float64 to rounding. The test itself checks the float64 trace,
    as always."""
    import torch

    if not torch.cuda.is_available():
        yield
        return
    from optomech import cuda

    if not cuda.available() or cuda.simulated():
        yield
        return
    import engine as E
    import numpy as np

    from optomech import trace

    real = E.run

    def run(sources, elements, block: bool = False, report: bool = True):
        scene, res, rep = real(sources, elements, block=block, report=report)
        E.engines_agree(scene, res, trace(scene, device="cuda", block=block))
        got = trace(scene, device="cuda", dtype="float64", block=block)
        for f in E._COUNTS:
            assert getattr(got, f) == getattr(res, f), f
        for name, h in res.detector_hits.items():
            for key in ("x", "y", "opl"):
                np.testing.assert_allclose(got.detector_hits[name][key], h[key], rtol=1e-9, atol=1e-9)
        return scene, res, rep

    monkeypatch.setattr(E, "run", run)
    yield


def _flat(v) -> list[float]:
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [x for item in v for x in _flat(item)]
    return [float(v)]


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("OPTOMECH_VERIFY_REPORT")
    if path and _ROWS:
        Path(path).write_text(json.dumps(_ROWS, indent=1))


# ---- from tests/verification/test_raytrace_vs_optiland.py

@pytest.mark.parametrize("device", E.float32_devices() or [pytest.param(None, marks=pytest.mark.skip(
    reason="no float32 GPU engine here (Metal or CUDA)"))])
@pytest.mark.parametrize("system", ["biconvex", "AL1225-B", "air_spaced_doublet"])
def test_float32_rays_agree_with_optiland_within_float32_limits(system, device, record):
    lenses, image_x, h = SYSTEMS[system]
    start = launch("field", h)
    rays = [E.ray(f"r{i}", p, d) for i, (p, d) in enumerate(start)]
    scene, _, _ = E.run(rays, [*lenses, E.detector(image_x)], report=False)
    eng = E.rays_at(scene, E.trace(scene, device=device, block=False), "det")
    want = ref.trace(ref.coaxial(lenses, image_x, 587.6), [p for p, _ in start], [d for _, d in start], 587.6)
    got = np.stack([eng[f"r{i}"]["pos"] for i in range(len(rays))])
    record(f"{system} float32 ({device}): landing point (mm)", got, want["pos"], 2e-4, "optiland (float64)")



