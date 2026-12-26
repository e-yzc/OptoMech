"""Windowless entry point for the bundled browser workspace."""

import multiprocessing
import os
import sys
import traceback
from pathlib import Path


def start():
    home = Path.home() / ".optomech"
    home.mkdir(exist_ok=True)
    if sys.stderr is None or sys.platform == "darwin" and not sys.stderr.isatty():
        sys.stdout = sys.stderr = (home / "viewer.log").open("a", encoding="utf-8", buffering=1)

    import kernel_cache

    kernel_cache.configure(home / "jit")
    if len(sys.argv) == 3 and sys.argv[1] == "--prepare-kernels":
        from optomech.view.documents import _SceneDoc

        scene = _SceneDoc(Path(sys.argv[2]), None, "cpu").current()
        if scene.get("error"):
            raise RuntimeError(scene["error"])
        return

    from optomech import main

    raise SystemExit(main(["gui", *sys.argv[1:]]))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        start()
    except Exception:
        # A windowless PyInstaller error dialog can leave unattended launches blocked.
        if sys.stderr is None or os.environ.get("OPTOMECH_SMOKE_TEST") != "1":
            raise
        traceback.print_exc()
        sys.exit(1)
