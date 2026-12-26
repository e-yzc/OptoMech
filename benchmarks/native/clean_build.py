"""Measure fresh macOS builds in disposable directories, bypassing Blood's incremental store."""

import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from bench import HERE, LIBS, build_commands


def measure():
    timings = []
    rng = random.Random(17)
    for _ in range(5):
        for lang in rng.sample(list(LIBS), len(LIBS)):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / "source"
                root.mkdir()
                commands = build_commands(root)
                env = os.environ.copy()
                if lang == "blood":
                    for source in (HERE / "blood").glob("*.blood"):
                        shutil.copyfile(source, root / source.name)
                    env["HOME"] = d
                else:
                    source = "kernels.cpp" if lang == "cpp" else "kernels.rs"
                    shutil.copyfile(HERE / source, root / source)
                start = perf_counter()
                subprocess.run(
                    [*commands[lang], "-o", "lib.dylib"], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL
                )
                elapsed = perf_counter() - start
                timings.append(dict(language=lang, seconds=elapsed, bytes=(root / "lib.dylib").stat().st_size))
    return timings


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
