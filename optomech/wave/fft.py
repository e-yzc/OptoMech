"""In-place complex transforms shared by pupil imaging and field propagation."""

import numpy as np

from .._native import native, workers


def transform(field: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Transform a writable C-contiguous complex128 grid using NumPy normalization."""
    native.fft2(field, inverse, workers())
    return field
