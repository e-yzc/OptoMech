"""Compare the reduced 637 nm camera branch to the complete fluorescence bench."""

import argparse
from pathlib import Path

import numpy as np

from optomech.design import prepare_scene
from optomech.scene import SceneError

SOURCE = "NV- 637"
ORDER = [
    *((name, face) for name in ("objective", "relay_2", "relay_1") for face in ("s3", "s2", "s1")),
    "dichroic",
    "longpass",
    *(("camera_lens", face) for face in ("s1", "s2", "s3")),
    "camera",
]


def verify(trial):
    hits = trial.hits("camera", source=SOURCE, occurrence=None)
    if len(np.unique(hits.events.path)) > 1 or len(hits.events.path) > len(hits.valid):
        raise SceneError("Multiple camera branches. Select one explicitly.")
    if not hits.valid.all() or not trial.check_path(ORDER, source=SOURCE).meets_minimum:
        raise SceneError("Incomplete or unexpected camera path")
    for encounter in ORDER:
        name, face = (encounter, None) if isinstance(encounter, str) else encounter
        yield trial.hits(name, face=face, source=SOURCE)


def check(path):
    full = prepare_scene(path).evaluate()
    reduced = prepare_scene(Path(__file__).resolve().parents[1] / "examples/fluorescence_branch.yaml").evaluate()
    for name, a, b in zip(ORDER, verify(full), verify(reduced), strict=True):
        np.testing.assert_array_equal(a.valid, b.valid)
        np.testing.assert_allclose(a.direction_world, b.direction_world, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.world, b.world, rtol=0, atol=1e-9)
        print(name, int(a.valid.sum()), "hits, max absolute difference (mm)", np.max(abs(a.world - b.world)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    check(parser.parse_args().assembly)
