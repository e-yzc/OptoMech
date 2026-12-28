"""Golden traces: the engine's current results, held to a tolerance by default and bit for bit on request.

Each case traces a scene (most from `examples/`, with few rays) and keeps every array of the result: segments (start,
end, ray, surface, bounce, blocker), detector hits (local x, y, direction, optical path, power, ray id, wavelength,
path key, and the beamlets of a wave source), the counts and powers per surface, the blockers' rays and power, the
ghost hits and segments, and for a gaussian source the field numbers computed from the hits (coupling, ISO 11146
beam, field power, expansion error). The result order is deterministic (rays in launch order, then the light split
from them, by surface), the same at any thread count.

Two files, written together:
- `tests/data/golden/traces.npz` holds the arrays themselves. The default test compares against it: shapes, integer and
  boolean arrays exactly, floats value by value within `tolerance(key)` times max(1, the array's largest
  magnitude): 1e-10 for rays and powers, 1e-4 for each ray's beamlet matrices (`beam_Q`, `beam_J`, ...: finite
  differences), 1e-6 for the field numbers (coupling, beam, field power), and the beamlet-width search's own numbers
  (`beam_spread`, `beam_rays_per_radian`, `expansion_error`) by the sum of their magnitudes within 1e-2: they moved
  3e-3 between the Windows machine and the Mac. Calibrated by moving every refractive index and the launch pattern
  by one last bit: rays move up to 3e-14 (8.7e-13 of a value), beamlet matrices 7e-6, field numbers 3.5e-6 (a waist
  shift), one ray's spread 45%. This is the portable check, for CI and any machine.
- `tests/data/golden/traces.json` holds per array the SHA-256 of its raw bytes (dtype, shape, C-ordered data), its shape
  and the sum of absolute values. `--bit-exact` (or OPTOMECH_GOLDEN_BIT_EXACT=1) checks these too: the local guard for
  a change meant to leave existing scenes bit-identical (a new surface kind, a new column in the packed geometry).

A change meant to move results regenerates both on purpose, and says why in the commit:

    uv run python tests/engine/test_golden.py --write      (or OPTOMECH_GOLDEN_WRITE=1 uv run pytest -q tests/engine/test_golden.py)

`uv run python tests/engine/test_golden.py` compares without pytest and prints every array that changed
(`--bit-exact` there as well).

Portability: the hashes are of the writing machine's arithmetic. The compiled kernels use only +, -, *, /, math.sqrt
(correctly rounded everywhere) and math.hypot (libm, not required to be correctly rounded), but what feeds them is
not: element frames take math.sin/math.cos of their angles (scene.py), the sources' launch pattern np.sin/np.cos
(numpy's own SIMD code, chosen by the CPU's features), the refractive indices `**` (pow, materials.py), and the
field numbers np.exp (wave.py). These differ in the last bit between operating systems, CPUs, or NumPy and compiler
versions (the file written on Windows failed on the Mac in 8 of 9 cases), so `--bit-exact` holds on the machine that
wrote the file only. To use it on another: check out the commit before the change, regenerate (--write), return to
the change and run with --bit-exact. The tolerances above are what a platform moves; a regression usually moves an
array much further or changes a shape.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from optomech import wave
from optomech.engine.trace import TraceResult, trace, trace_many
from optomech.scene import load_scene, set_rays

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden" / "traces.json"
VALUES = GOLDEN.with_suffix(".npz")
WRITE = os.environ.get("OPTOMECH_GOLDEN_WRITE") == "1"
HOW = ("If this change is meant to move results, regenerate on purpose: uv run python tests/engine/test_golden.py --write. "
       "Under --bit-exact, sums that differ only in the last digits may be the platform (see this file's "
       "docstring): regenerate on the commit before the change on this machine, then run again.")
# Tolerances of the portable check, by key; the first match wins. A float array passes where every value is within
# the tolerance times max(1, the array's largest magnitude): relative for numbers above 1 (mm, rad), absolute below
# (a focus 20 um wide moves 3e-14 mm with a last-bit index, 1e-9 of its own size).
LOOSE = ("beam_spread", "beam_rays_per_radian", "expansion_error")  # the beamlet-width search's own numbers
BEAMLETS = (".beam_",)  # each ray's beamlet matrices, from finite differences of its neighbours
FIELD = ("wave.", ".wave.")  # coupling, ISO 11146 beam, field power


def tolerance(key: str) -> float:
    """LOOSE keys are compared by the sum of their magnitudes (one ray's spread moves 45% with a last-bit index,
    the sum 3e-3 between the Windows machine and the Mac); the others value by value."""
    if key.endswith(LOOSE):
        return 1e-2
    if any(f in key for f in BEAMLETS):
        return 1e-4
    if any(key.startswith(f) or f in key for f in FIELD):
        return 1e-6
    return 1e-10


def _scene(name: str, rays: int | None = None):
    sc = load_scene(EXAMPLES / f"{name}.yaml")
    if rays is not None:
        set_rays(sc, rays)
    return sc


def _hits(prefix: str, hits: dict[str, dict[str, np.ndarray]], out: dict[str, np.ndarray]) -> None:
    for det in sorted(hits):
        for key in sorted(hits[det]):
            out[f"{prefix}.{det}.{key}"] = np.asarray(hits[det][key])


def _wave(prefix: str, hits: dict[str, dict[str, np.ndarray]], out: dict[str, np.ndarray]) -> None:
    """The field numbers at each detector a wave source reaches: coupling into its fibre mode (where it has one),
    and per beamlet group the ISO 11146 beam, the exact field power and the expansion error."""
    for det in sorted(hits):
        h = hits[det]
        if "beam_source" not in h:
            continue
        if "mode_radius_mm" in h:
            out[f"{prefix}.{det}.coupling"] = wave.total_coupling(h)
        for g, b in enumerate(wave.groups(h)):
            beam = wave.beam(b)
            for key in sorted(beam):
                out[f"{prefix}.{det}.group{g}.beam.{key}"] = np.asarray(beam[key], dtype=np.float64)
            out[f"{prefix}.{det}.group{g}.field_power"] = np.asarray(wave.field_power(b))
            out[f"{prefix}.{det}.group{g}.expansion_error"] = np.asarray([wave.expansion_error(b)])


def arrays(res: TraceResult, prefix: str = "") -> dict[str, np.ndarray]:
    """Every number of a trace result, as named arrays."""
    p = f"{prefix}." if prefix else ""
    out: dict[str, np.ndarray] = {}
    for name in ("seg_start", "seg_end", "seg_ray", "seg_surface", "seg_wavelength_nm", "seg_bounce", "seg_blocker"):
        out[p + name] = getattr(res, name)
    for name in ("surface_hits", "surface_clipped", "surface_wrong_medium", "surface_stopped", "surface_from_behind"):
        out[p + name] = np.asarray(getattr(res, name), dtype=np.int64)
    for name in ("clipped_power", "stopped_power", "hit_power", "from_behind_power"):
        out[p + name] = np.asarray(getattr(res, name), dtype=np.float64)
    out[p + "counts"] = np.asarray([res.rays_launched, res.escaped, res.total_internal_reflections,
                                    res.stopped_at_bounce_limit, res.ghost_order], dtype=np.int64)
    out[p + "chief_ray_ids"] = np.asarray([res.chief_ray_ids[k] for k in sorted(res.chief_ray_ids)], dtype=np.int64)
    out[p + "blockers.rays"] = np.asarray([b["rays"] for b in res.blockers], dtype=np.int64)
    out[p + "blockers.power"] = np.asarray([b["power"] for b in res.blockers], dtype=np.float64)
    _hits(p + "hits", res.detector_hits, out)
    _hits(p + "ghost_hits", res.ghost_hits, out)
    for key in sorted(res.ghost_segments):
        out[f"{p}ghost_segments.{key}"] = np.asarray(res.ghost_segments[key])
    _wave(p + "wave", res.detector_hits, out)
    return out


def _single(name: str, rays: int | None = None, ghost_order: int = 0):
    return lambda: arrays(trace(_scene(name, rays), ghost_order=ghost_order))


def _batch() -> dict[str, np.ndarray]:
    names = ("clipped_beam", "achromat", "fiber_to_fiber")
    results = trace_many([_scene(n) for n in names])
    out: dict[str, np.ndarray] = {}
    for n, r in zip(names, results):
        out.update(arrays(r, n))
    return out


CASES = {
    "beam_expander_ghosts2": _single("beam_expander", ghost_order=2),
    "fiber_to_fiber": _single("fiber_to_fiber"),
    "fiber_confocal": _single("fiber_confocal", rays=1000),
    "achromat": _single("achromat"),
    "clipped_beam": _single("clipped_beam"),
    "tilted_mount": _single("tilted_mount"),
    "shaped_apertures": _single("shaped_apertures", rays=1500),
    "trace_many_batch": _batch,
}


def fingerprint(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    if a.dtype.kind not in "fiubc":
        raise TypeError(f"cannot fingerprint an array of {a.dtype}")
    total = float(np.nansum(np.abs(a.astype(np.complex128 if a.dtype.kind == "c" else np.float64))))
    return {"sha256": h.hexdigest(), "shape": list(a.shape), "abs_sum": repr(total)}


def compute(case: str) -> dict[str, dict]:
    return {k: fingerprint(v) for k, v in sorted(CASES[case]().items())}


def _load() -> dict:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


def _load_values(case: str) -> dict[str, np.ndarray] | None:
    if not VALUES.exists():
        return None
    with np.load(VALUES) as z:
        keys = [k for k in z.files if k.split("/", 1)[0] == case]
        return {k.split("/", 1)[1]: z[k] for k in keys} or None


def _store(results: dict[str, dict[str, np.ndarray]]) -> None:
    """Write the given cases into both files, keeping the other cases as they are."""
    data = _load()
    values: dict[str, np.ndarray] = {}
    if VALUES.exists():
        with np.load(VALUES) as z:
            values = {k: z[k] for k in z.files if k.split("/", 1)[0] not in results}
    for case, arrs in results.items():
        data[case] = {k: fingerprint(v) for k, v in sorted(arrs.items())}
        values.update({f"{case}/{k}": np.array(v, order="C") for k, v in arrs.items()})
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    np.savez_compressed(VALUES, **dict(sorted(values.items())))


def write() -> None:
    _store({case: CASES[case]() for case in CASES})


def deviations(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> list[str]:
    """Arrays that differ beyond the portable tolerance: a shape, an integer, or a float past `tolerance(key)`."""
    lines = []
    for key in sorted(set(got) | set(want)):
        if key not in got:
            lines.append(f"  {key}: in the golden values, no longer in the result")
            continue
        if key not in want:
            lines.append(f"  {key}: new in the result, not in the golden values")
            continue
        g, w = np.asarray(got[key]), np.asarray(want[key])
        if g.shape != w.shape:
            lines.append(f"  {key}: shape {list(w.shape)} -> {list(g.shape)}")
        elif w.dtype.kind in "fc" or g.dtype.kind in "fc":
            if w.size == 0:
                continue
            scale = float(np.nanmax(np.abs(w))) if np.isfinite(np.abs(w)).any() else 0.0
            if not np.array_equal(np.isnan(g), np.isnan(w)):
                lines.append(f"  {key}: NaN where the golden values have none, or the other way")
                continue
            if key.endswith(LOOSE):
                gs, ws = float(np.nansum(np.abs(g))), float(np.nansum(np.abs(w)))
                worst = abs(gs - ws) / max(abs(ws), 1.0)
                what = f"sum of |values| {ws:.6g} -> {gs:.6g}"
            else:
                worst = float(np.abs(np.nan_to_num(g - w, nan=0.0)).max()) / max(scale, 1.0)
                what = f"largest change {worst * max(scale, 1.0):.1e}, values up to {scale:.3g}"
            if worst > tolerance(key):
                lines.append(f"  {key}: {what}: {worst:.1e} against the tolerance {tolerance(key):.0e}")
        elif not np.array_equal(g, w):
            n = int(np.count_nonzero(g != w))
            lines.append(f"  {key}: {n} of {w.size} integer values differ")
    return lines


def differences(case: str, got: dict[str, dict], want: dict[str, dict]) -> list[str]:
    lines = []
    for key in sorted(set(got) | set(want)):
        g, w = got.get(key), want.get(key)
        if g is None:
            lines.append(f"  {key}: in the golden file, no longer in the result")
        elif w is None:
            lines.append(f"  {key}: new in the result, not in the golden file")
        elif g["sha256"] != w["sha256"]:
            if g["shape"] != w["shape"]:
                lines.append(f"  {key}: shape {w['shape']} -> {g['shape']}")
            else:
                gs, ws = float(g["abs_sum"]), float(w["abs_sum"])
                rel = abs(gs - ws) / max(abs(ws), 1e-300)
                lines.append(f"  {key}: same shape {g['shape']}, sum of |values| {w['abs_sum']} -> {g['abs_sum']} "
                             f"(relative {rel:.1e})")
    return lines


def check(case: str, bit_exact: bool) -> list[str]:
    """What changed in one case: beyond the portable tolerance, and with `bit_exact` any changed bit as well."""
    arrs = CASES[case]()
    want = _load_values(case)
    if want is None:
        return [f"  no golden values for case {case!r} in {VALUES}"]
    lines = deviations(arrs, want)
    if bit_exact:
        hashes = _load().get(case)
        if hashes is None:
            return lines + [f"  no golden hashes for case {case!r} in {GOLDEN}"]
        lines += [ln + " [bit-exact]" for ln in differences(case, {k: fingerprint(v) for k, v in arrs.items()}, hashes)]
    return lines


def _bit_exact(config=None) -> bool:
    return os.environ.get("OPTOMECH_GOLDEN_BIT_EXACT") == "1" or bool(config and config.getoption("--bit-exact"))


@pytest.mark.parametrize("case", list(CASES))
def test_golden(case, request):
    if WRITE:
        _store({case: CASES[case]()})
        return
    lines = check(case, _bit_exact(request.config))
    assert not lines, f"golden trace {case!r} changed in {len(lines)} array(s):\n" + "\n".join(lines) + "\n" + HOW


def test_golden_files_have_every_case():
    if WRITE:
        return
    assert sorted(_load()) == sorted(CASES), f"{GOLDEN} holds {sorted(_load())}, the cases are {sorted(CASES)}; {HOW}"
    with np.load(VALUES) as z:
        cases = sorted({k.split("/", 1)[0] for k in z.files})
    assert cases == sorted(CASES), f"{VALUES} holds {cases}, the cases are {sorted(CASES)}; {HOW}"


def test_the_tolerances_tell_a_platform_from_a_regression():
    """A last-bit change passes the portable check; a change of 1e-9 in a ray position or an integer does not.
    One ray's beamlet spread may move by far more, as long as the sum holds."""
    want = {"seg_start": np.array([[1.0, 2.0, 3.0]]), "seg_ray": np.array([0, 1]),
            "wave.det.coupling": np.array(0.5), "hits.det.beam_spread": np.array([2.0, 1.0])}
    same = {"seg_start": np.nextafter(want["seg_start"], 9), "seg_ray": want["seg_ray"].copy(),
            "wave.det.coupling": np.array(0.5 + 1e-9), "hits.det.beam_spread": np.array([1.5, 1.505])}
    assert deviations(same, want) == []
    moved = dict(same, seg_start=want["seg_start"] + 1e-9, seg_ray=np.array([0, 2]))
    assert [ln.split(":")[0].strip() for ln in deviations(moved, want)] == ["seg_ray", "seg_start"]


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
        print(f"wrote {GOLDEN} and {VALUES}")
    else:
        bad = 0
        for case in CASES:
            lines = check(case, "--bit-exact" in sys.argv[1:] or _bit_exact())
            bad += bool(lines)
            print(case, "ok" if not lines else "CHANGED\n" + "\n".join(lines))
        sys.exit(1 if bad else 0)
