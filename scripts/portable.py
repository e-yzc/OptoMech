"""Windowless entry point for the bundled browser workspace."""

import multiprocessing
import os
import sys
from pathlib import Path


def start():
    home = Path.home() / ".optomech"
    home.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(home / "jit")
    if sys.stderr is None or sys.platform == "darwin" and not sys.stderr.isatty():
        sys.stdout = sys.stderr = (home / "viewer.log").open("a", encoding="utf-8", buffering=1)

    from optomech import main

    raise SystemExit(main(["gui", *sys.argv[1:]]))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    start()
