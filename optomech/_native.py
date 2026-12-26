"""Select the optional native kernels. Numba remains available as a reference."""

import os
from functools import cache
from types import ModuleType


@cache
def _load() -> ModuleType | None:
    try:
        import _optomech_native
    except ModuleNotFoundError as exc:
        if exc.name != "_optomech_native":
            raise
        return None
    if getattr(_optomech_native, "ABI_VERSION", None) != 2:
        raise RuntimeError("Incompatible optomech-native extension. Rebuild from ./native.")
    return _optomech_native


def backend() -> ModuleType | None:
    mode = os.environ.get("OPTOMECH_BACKEND", "auto")
    if mode == "numba":
        return None
    if mode not in ("auto", "cpp"):
        raise ValueError("OPTOMECH_BACKEND must be auto, numba or cpp")
    extension = _load()
    if mode == "cpp" and extension is None:
        raise RuntimeError("C++ kernels unavailable. Run with uv run --with ./native from the repo root.")
    return extension
