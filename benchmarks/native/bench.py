"""Build and benchmark three isolated native prototypes. Run via uv from the repository root."""

import argparse
import ctypes as ct
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import workloads as w

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build" / "native"
LIBS = {lang: BUILD / (lang + ".dylib") for lang in ("cpp", "rust", "blood")}


def build_commands(directory):
    return {
        "cpp": ["clang++", "-std=c++17", "-O3", "-ffp-contract=off", "-dynamiclib", "kernels.cpp"],
        "rust": [
            "rustc",
            "--edition=2021",
            "--crate-type",
            "cdylib",
            "-C",
            "opt-level=3",
            "-C",
            "strip=symbols",
            "kernels.rs",
        ],
        "blood": [
            "blood",
            "build",
            "optics",
            "--release",
            "--opt",
            "3",
            "--emit",
            "cdylib",
            "--emit-header",
            str(directory / "blood.h"),
        ],
    }


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    commands = build_commands(BUILD)
    info = {}
    for lang, cmd in commands.items():
        version = subprocess.check_output([cmd[0], "--version"], text=True).splitlines()[0]
        start = perf_counter()
        subprocess.run([*cmd, "-o", str(LIBS[lang])], cwd=HERE / "blood" if lang == "blood" else HERE, check=True)
        info[lang] = dict(version=version, build_s=perf_counter() - start, bytes=LIBS[lang].stat().st_size)
    return info


def cold(lang):
    # Common cost of starting Python, importing NumPy and preparing buffers excluded.
    args, out = w.turn(4096)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = perf_counter()
    if lang == "numba":
        fn = w.production("turn", args, out)
    else:
        lib = ct.CDLL(str(LIBS[lang]))
        fn = w.native(lib, "turn", args, out, 1, None)
    loaded = perf_counter()
    fn()
    done = perf_counter()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                load_ms=(loaded - start) * 1000,
                call_ms=(done - loaded) * 1000,
                total_ms=(done - start) * 1000,
                peak_rss_delta_bytes=peak - before,
            )
        )
    )


def compare(out, ref):
    errors = []
    for a, b in zip(out, ref):
        if a.dtype.kind == "i":
            np.testing.assert_array_equal(a, b)
            continue
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11, equal_nan=False)
        finite = np.isfinite(b)
        errors.append(float(np.max(np.abs(a[finite] - b[finite]))))
    return errors


def bench(repeats):
    import numba as nb
    from control import discs

    rng = random.Random(381)
    libs = {key: ct.CDLL(str(path)) for key, path in LIBS.items()}
    results = []
    for label, name, make in [
        ("nearest", "nearest", w.nearest),
        ("turn", "turn", w.turn),
        ("turn_small", "turn", partial(w.turn, 4096)),
        ("field", "field", w.field),
        ("fibre", "field", w.fibre),
    ]:
        args, ref = make()
        nb.set_num_threads(1)
        base = w.production(name, args, ref)
        base()
        if name == "nearest":
            assert ref[1][:3].tolist() == [0, -1, -1] and np.isfinite(ref[0]).any()
        for workers in [1, 4]:
            nb.set_num_threads(workers)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                funcs = {"numba": base}
                outputs = {"numba": ref}
                for lang in [*libs] + (["specialized"] if name == "nearest" else []):
                    out = tuple(np.full_like(a, -999) for a in ref)
                    outputs[lang] = out
                    funcs[lang] = (
                        partial(discs, *args, *out)
                        if lang == "specialized"
                        else w.native(libs[lang], name, args, out, workers, pool)
                    )
                expected = tuple(a.copy() for a in ref)
                for lang, fn in funcs.items():
                    print("validate", label, workers, lang, flush=True)
                    fn()
                    compare(outputs[lang], expected)
                times = {k: [] for k in funcs}
                order = list(funcs)
                for _ in range(repeats):
                    rng.shuffle(order)
                    for lang in order:
                        start = perf_counter()
                        funcs[lang]()
                        times[lang].append((perf_counter() - start) * 1000)
                for lang, samples in times.items():
                    result = dict(
                        kernel=label,
                        rows=len(ref[0]),
                        beamlets=len(args[3]) if name == "field" else None,
                        workers=workers,
                        backend=lang,
                        ms=statistics.median(samples),
                        samples_ms=samples,
                        max_abs=compare(outputs[lang], expected),
                    )
                    print(label, workers, lang, round(result["ms"], 3), result["max_abs"], flush=True)
                    results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--out", type=Path, default=BUILD / "results.json")
    parser.add_argument("--cold", choices=[*LIBS, "numba"])
    parser.add_argument("--skip-startup", action="store_true")
    options = parser.parse_args()
    if options.cold:
        cold(options.cold)
        return
    result = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        build=build(),
        cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        engine=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
    )
    if not options.skip_startup:
        startup = {}
        with tempfile.TemporaryDirectory() as cache:
            for lang in [*LIBS, "numba"]:
                env = dict(os.environ, NUMBA_NUM_THREADS="1", NUMBA_CACHE_DIR=cache)
                startup[lang] = [
                    json.loads(subprocess.check_output([sys.executable, __file__, "--cold", lang], env=env, text=True))
                    for _ in range(6)
                ]
                print("startup", lang, startup[lang], flush=True)
        result["startup"] = startup
    result["results"] = bench(options.repeats)
    import numba

    result["numba"] = numba.__version__
    options.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
