"""Check beamlet matching buffer bounds."""

import numpy as np
import pytest

from optomech._native import native


@pytest.mark.parametrize("entry,role", [(-1, 0), (1, 0), (0, 5), (0, -1)])
def test_invalid_entry_or_role(entry, role):
    z = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(1), z, z, np.array([entry]), z, np.array([role]), z)


def test_invalid_lengths_and_dtypes():
    z = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(2), z, z, z, z, z, z)
    with pytest.raises(ValueError):
        native.focus_neighbours(np.ones(1), z, z, z, z, z[:0], z)
    with pytest.raises(TypeError):
        native.focus_neighbours(np.ones(1), z.astype(np.int32), z, z, z, z, z)
