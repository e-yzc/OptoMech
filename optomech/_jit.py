"""Keep Numba in source builds and expose ordinary scalar helpers in the native viewer."""

import os
import sys
from typing import TYPE_CHECKING

if not TYPE_CHECKING and getattr(sys, "frozen", False):
    # C++ handles the array kernels. Geometry also calls a few scalar Python
    # implementations directly through the dispatcher's py_func attribute.
    def njit(**options):
        def decorate(function):
            function.py_func = function
            return function
        return decorate

    prange = range

    def get_thread_id() -> int:
        return 0

    def get_num_threads() -> int:
        return os.cpu_count() or 1
else:
    from numba import get_num_threads, get_thread_id, njit, prange  # noqa: F401
