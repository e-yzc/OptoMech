"""Compare shared and exhaustive searches for hits, ties, clips and hardware."""

import numpy as np
import pytest

from optomech import scene_from_dict
from optomech.engine.batch import pack_batch


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("surfaces", [40, 65])
def test_shared_search_keeps_lane_diagnostics(monkeypatch, workers, surfaces):
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", str(workers))
    source = dict(
        name="s", type="collimated", position=[0, 0, 0], axis=[1, 0, 0], diameter=1, wavelength_nm=633, rays=1
    )
    detectors = [
        dict(name="small", type="detector", position=[30, 0.3, 0], axis=[1, 0, 0], diameter=0.1),
        dict(name="tie", type="detector", position=[100, -3, 0], axis=[1, 0, 0], diameter=1),
        dict(name="wide", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=20),
    ]
    detectors.extend(
        dict(name=f"side{i}", type="detector", position=[40, 20 + i, 0], axis=[1, 0, 0], diameter=1)
        for i in range(surfaces - 3)
    )
    obstacle = dict(name="post", center=[60, 5, 0], size=[2, 1, 1])
    scene = scene_from_dict(dict(sources=[source], elements=detectors, obstacles=[obstacle]))
    n = 4099
    pos = np.zeros((n, 3))
    # First packets fill a candidate list. Then a slight shift changes the
    # winner, a larger shift leaves the cached region, and one lane escapes.
    pos[96:128, 1] = 0.1
    pos[127, 1] = 0.3
    pos[160, 1] = 0.375
    pos[256:352, 1] = -3
    pos[511, 1] = 5
    pos[633, 1] = 95
    pos[1000:1700, 1] = np.linspace(-6, 6, 700)
    pos[-1, 1] = 0.3
    dirs = np.zeros_like(pos)
    dirs[:, 0] = 1
    geo = np.zeros(n, dtype=np.int64)
    order = (np.arange(n) % 17 == 8).astype(np.int64)
    power = np.geomspace(1, 1e-9, n)

    def search(indexed):
        geometry = pack_batch([scene], {}, True, None, indexed, 1 << 24, indexed)
        t, k, diagnostics = geometry.nearest(pos, dirs, geo, clip=(geo, order, power), E=1)
        return t, k, *diagnostics

    actual = search(True)
    for observed, expected in zip(actual, search(False), strict=True):
        np.testing.assert_array_equal(observed, expected)
    _, hit, _, _, first, _ = actual
    assert hit[127] == hit[-1] == 0
    assert first[160] == 0
    assert hit[256] == 1 and hit[0] == 2
    assert hit[511] >= surfaces
    assert hit[633] == -1


def test_overfull_list_retries_without_reusing_partial_candidates(monkeypatch):
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    source = dict(
        name="s", type="collimated", position=[0, 0, 0], axis=[1, 0, 0], diameter=1, wavelength_nm=633, rays=1
    )
    # The initial bundle sees only the large detector. Later bundles cross
    # more overlapping boxes than the local candidate list can hold.
    detectors = [
        dict(name=f"d{i}", type="detector", position=[50 - i, 5, 0], axis=[1, 0, 0], diameter=1)
        for i in range(40)
    ]
    detectors.append(dict(name="wide", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=20))
    scene = scene_from_dict(dict(sources=[source], elements=detectors))
    geometry = pack_batch([scene], {}, False, None, True, 1 << 24, True)
    n = 2048
    pos = np.zeros((n, 3))
    # The last ray of each packet keeps the original hint alive.
    pos[64:, 1] = 5
    pos[31::32, 1] = 0
    dirs = np.zeros_like(pos)
    dirs[:, 0] = 1
    distance, hit, _ = geometry.nearest(pos, dirs, np.zeros(n, dtype=np.int64))
    np.testing.assert_array_equal(hit, np.where(pos[:, 1] == 0, 40, 39))
    np.testing.assert_array_equal(distance, np.where(pos[:, 1] == 0, 100, 11))
