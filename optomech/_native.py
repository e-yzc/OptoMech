"""The CPU kernels shipped in the OptoMech wheel."""

import os

import _optomech_native as native

if getattr(native, "ABI_VERSION", None) != 33:
    raise ImportError("Incompatible OptoMech extension. Reinstall OptoMech or run uv sync --reinstall-package optomech.")


def workers() -> int:
    """Upper bound for native parallel loops. The extension also caps this at hardware concurrency."""
    cores = os.cpu_count() or 1
    limit = os.environ.get("OPTOMECH_NUM_THREADS")
    if limit is None:
        return cores
    if not limit.isdecimal() or int(limit) < 1:
        raise RuntimeError("OPTOMECH_NUM_THREADS must be a positive integer")
    return min(int(limit), cores)
