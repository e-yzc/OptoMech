"""Warm float64 trace benchmarks. Run from repo root with uv run python benchmarks/large_traces.py."""

import argparse
import cProfile
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np

from optomech import load_scene, scene_from_dict, summarize, trace
from optomech._native import workers
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

CONFOCAL = ("confocal_spectrometer", "confocal_geometric")
CASES = ("summary", "detailed", "hits", "history", "split", "long-detailed", "long-hits", "mirrors")


def prepare(case, n):
    if case in CONFOCAL:
        if n < 17:
            raise ValueError("need at least 17 launches to preserve the six-source mix")
        scene = load_scene("examples/showcase/confocal_spectrometer.yaml")
        # The original 5,100 launches split 12:1:1:1:1:1. Give rounding
        # residuals to the laser, preserving the requested total exactly.
        per_line = round(n / 17)
        for src in scene.sources:
            src.rays = n - 5 * per_line if src.name == "laser" else per_line
        wave = False if case == "confocal_geometric" else None
        return lambda: trace(scene, record_segments=False, wave=wave), scene, None
    if case == "mirrors":
        # Four pairs of parallel flats turn +x to +y and back. All nine
        # legs have 30 mm axial separation along the central ray.
        elements = []
        for i in range(8):
            side = 1 if i % 2 else -1
            elements.append(
                dict(
                    name=f"M{i + 1}",
                    type="mirror",
                    diameter=20,
                    reflectance=0.98,
                    position=[30 * (1 + i // 2), 30 * ((i + 1) // 2), 0],
                    axis=[side, -side, 0],
                )
            )
        elements.append(dict(name="out", type="detector", diameter=20, position=[150, 120, 0], axis=[1, 0, 0]))
        source = dict(
            name="source",
            type="collimated",
            position=[0, 0, 0],
            axis=[1, 0, 0],
            diameter=4,
            wavelength_nm=587.6,
            rays=n,
        )
        scene = scene_from_dict(dict(sources=[source], elements=elements))
        return lambda: trace(scene, record_segments=False), scene, None
    if case == "split":
        scene = scene_from_dict(
            {
                "sources": [
                    dict(
                        name="source",
                        type="collimated",
                        position=[0, 0, 0],
                        axis=[1, 0, 0],
                        diameter=4,
                        wavelength_nm=587.6,
                        rays=n,
                    )
                ],
                "elements": [
                    dict(name="bs", type="beamsplitter", position=[30, 0, 0], yaw_deg=45, diameter=20, reflectance=0.5),
                    dict(name="forward", type="detector", position=[60, 0, 0], axis=[1, 0, 0], diameter=20),
                    dict(name="side", type="detector", position=[30, -30, 0], axis=[0, -1, 0], diameter=20),
                ],
            }
        )
        return lambda: trace(scene, record_segments=False), scene, None
    spec = replace(load_prescription("examples/sequential/pair.yaml"), wavelengths_nm=(587.6,), optimize=None)
    if case.startswith("long-"):
        front, rear = spec.lenses
        chain = tuple(replace(front, name=f"lens{i}") for i in range(7))
        spec = replace(spec, lenses=(*chain, rear))
    design = PreparedPrescription(spec, rays=n)
    scene = design.scene
    if case in ("summary", "detailed", "long-detailed"):
        return lambda: design.trace(detailed=case.endswith("detailed")), scene, design
    return lambda: trace(scene, record_segments=case == "history"), scene, design


def check(case, n, result, design):
    if case in ("summary", "detailed", "long-detailed"):
        row = result["by_source"]["source_1"]
        if row["hits"] != n or row["clipped"] or row["missed"] or row["tir"]:
            raise ValueError(row["hits"])
        if case == "summary":
            ref = design.trace(detailed=True)["by_source"]["source_1"]
            for key in ("hits", "power", "centroid_mm", "rms_radius_mm", "mean_opl_mm"):
                np.testing.assert_equal(row[key], ref[key])
        else:
            h = trace(design.scene, record_segments=False).detector_hits[design.detector]
            row.update(compare(row["rays"], h, n))
        return {k: v for k, v in row.items() if k != "rays"}
    if case in CONFOCAL:
        if result.rays_launched != n or result.stopped_at_bounce_limit or result.notes:
            raise ValueError((result.rays_launched, result.stopped_at_bounce_limit, result.notes))
        hits = result.detector_hits
        if set(hits) != {"camera", "power_ref", "power_sample", "spectrum"} or not result.blockers:
            raise ValueError("missing confocal detector or hardware")
        if ("beam_Q" in hits["camera"]) != (case == "confocal_spectrometer"):
            raise ValueError("unexpected wave mode")
        np.testing.assert_array_equal(np.unique(hits["spectrum"]["wavelength_nm"]), [532, 575, 637, 659, 680, 698])
        for h in hits.values():
            for key in ("x", "y", "dir", "opl", "power"):
                if not np.isfinite(h[key]).all():
                    raise ValueError(f"nonfinite {key}")
        return {name: dict(hits=len(h["ray"]), power=float(h["power"].sum())) for name, h in hits.items()}
    if result.rays_launched != n or result.escaped or result.stopped_at_bounce_limit or result.notes:
        raise ValueError((result.rays_launched, result.escaped, result.stopped_at_bounce_limit, result.notes))
    np.testing.assert_equal(result.seg_ray.size, 5 * n if case == "history" else 0)
    if case == "mirrors":
        h = result.detector_hits["out"]
        np.testing.assert_array_equal(result.surface_hits, [n] * 9)
        np.testing.assert_array_equal(h["ray"], np.arange(n))
        np.testing.assert_allclose(h["power"], 0.98**8 / n, rtol=1e-12, atol=0)
        np.testing.assert_allclose(h["opl"], 270, rtol=0, atol=1e-10)
        np.testing.assert_allclose(h["dir"], np.broadcast_to([0, 0, 1], (n, 3)), atol=1e-12)
        return dict(power=float(h["power"].sum()), max_opl_error_mm=float(np.max(abs(h["opl"] - 270))))
    if case == "split":
        for name in ("side", "forward"):
            h = result.detector_hits[name]
            np.testing.assert_array_equal(np.sort(h["ray"]), np.arange(n))
            np.testing.assert_allclose(h["opl"], 60, rtol=0, atol=1e-10)
            np.testing.assert_allclose(h["power"], 0.5 / n, rtol=1e-12, atol=0)
            np.testing.assert_allclose(h["dir"], np.broadcast_to([0, 0, 1], (n, 3)), atol=1e-12)
        return {name: float(h["power"].sum()) for name, h in result.detector_hits.items()}
    rows = design.trace(detailed=True)["by_source"]["source_1"]["rays"]
    return compare(rows, result.detector_hits[design.detector], n)


def compare(rows, h, n):
    np.testing.assert_array_equal(np.sort(h["ray"]), np.arange(n))
    np.testing.assert_array_equal(rows[:, 8], 0)
    expected = rows[h["ray"], :7]
    actual = np.column_stack((h["x"], h["y"], h["dir"], h["power"], h["opl"]))
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite hit")
    error = np.abs(expected - actual).max(axis=0)
    if np.any(error > [1e-10, 1e-10, 1e-12, 1e-12, 1e-12, 1e-12 / n, 1e-10]):
        raise ValueError(error)
    return dict(max_abs_error=error.tolist(), detector_power=float(h["power"].sum()))


def hit_digest(result):
    """Exact regression comparison for a fixed machine and build configuration."""
    digest = hashlib.sha256()
    for _, detector in sorted(result.detector_hits.items()):
        for name, values in sorted(detector.items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(values).data)
    for name in (
        "hit_power",
        "clipped_power",
        "surface_hits",
        "surface_wrong_medium",
        "surface_clipped",
        "surface_stopped",
        "surface_from_behind",
        "escaped",
        "total_internal_reflections",
        "stopped_at_bounce_limit",
    ):
        digest.update(np.asarray(getattr(result, name)).data)
    if result.blockers:
        for blocker in result.blockers:
            digest.update(np.asarray(blocker["rays"]).data)
            digest.update(np.asarray(blocker["power"]).data)
    return digest.hexdigest()


def measure(case, n, args):
    start = perf_counter()
    run, scene, design = prepare(case, n)
    setup = perf_counter() - start
    run()
    if args.loop:
        print(f"Sampling {case} pid {os.getpid()}", file=sys.stderr, flush=True)
        end = perf_counter() + args.loop
        while perf_counter() < end:
            run()
    times = []
    for i in range(args.repeats):
        start = perf_counter()
        result = run()
        times.append(1000 * (perf_counter() - start))
        if i + 1 < args.repeats:
            del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data = dict(
        case=case,
        rays=n,
        workers=workers(),
        setup_ms=setup * 1000,
        samples_ms=times,
        median_ms=median(times),
        mrays_s=n / median(times) / 1000,
        peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
    )
    if case == "history":
        report = []
        for _ in range(args.repeats + 1):
            start = perf_counter()
            summarize(scene, result, collisions="skipped")
            report.append(1000 * (perf_counter() - start))
        data["report_ms"] = report[1:]
    data["check"] = check(case, n, result, design)
    if case in ("long-hits", "mirrors", *CONFOCAL):
        data["hit_digest"] = hit_digest(result)
    del result
    if args.profile:
        profile = cProfile.Profile()
        profile.runcall(run)
        import pstats

        stats = pstats.Stats(profile)
        data["profile_ms"] = {
            name: 1000 * ct
            for (_, _, name), (_, _, _, ct, _) in stats.stats.items()
            if name
            in {
                "launch_batch",
                "native_transport",
                "collect",
                "bounces",
                "_run",
                "nearest",
                "seen_chunk",
                "pack_batch",
                "begin_recording",
            }
        }
        data["profile_ms"]["total"] = stats.total_tt * 1000
        profile.dump_stats(f"{args.profile}-{case}-{n}-{workers()}.prof")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *CONFOCAL), default=CASES)
    parser.add_argument("--rays", nargs="+", type=int, default=[100_000, 1_000_000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", help="prefix for separate cProfile passes")
    parser.add_argument("--loop", type=float, default=0, help="extra seconds per case for external sampling")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.rays + [args.repeats]) < 1:
        parser.error("expected positive ray and repeat counts")
    if args.child:
        print(json.dumps(measure(args.cases[0], args.rays[0], args), allow_nan=False))
        return
    rows = []
    for n in args.rays:
        for case in args.cases:
            cmd = [
                sys.executable,
                __file__,
                "--child",
                "--cases",
                case,
                "--rays",
                str(n),
                "--repeats",
                str(args.repeats),
                "--loop",
                str(args.loop),
            ]
            if args.profile:
                cmd.extend(["--profile", args.profile])
            row = json.loads(subprocess.check_output(cmd))
            rows.append(row)
            print(case, n, round(row["median_ms"], 2), "ms", round(row["peak_mib"]), "MiB", file=sys.stderr)
    print(
        json.dumps(
            dict(
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                platform=platform.platform(),
                python=platform.python_version(),
                numpy=np.__version__,
                cpus=os.cpu_count(),
                results=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
