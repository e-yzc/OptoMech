"""Measure next-hit coherence and time native kernels separately on the confocal scene."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from large_traces import CONFOCAL, check, hit_digest, prepare

from optomech._native import native, workers
from optomech.engine.kernels import X_COUNT, X_HI, X_LO


def observe(stats, args):
    # Positional native.nearest[_mask] arguments. The scene has one geometry.
    pos, direction = args[:2]
    boxes, index = args[12][0], args[13][0]
    distance, target = args[17:19]
    if len(target) < 2:  # skip the axial probe
        return
    stats["rows"] += len(target)
    stats["runs"] += int(np.count_nonzero(target[1:] != target[:-1])) + 1
    for width in (8, 32, 128):
        n = len(target) // width
        keys = target[: n * width].reshape(n, width)
        uniform = (keys == keys[:, :1]).all(axis=1) & (keys[:, 0] >= 0)
        stats[f"packets_{width}"] += n
        stats[f"uniform_{width}"] += int(uniform.sum())
        if width != 32 or not uniform.any():
            continue
        # Optimistic bounds using the measured hits. Sample every sixteenth
        # uniform packet in each call. Count objects in intersected BVH leaves.
        sample = np.flatnonzero(uniform)[::16]
        rows = sample[:, None] * width + np.arange(width)
        start = pos[rows]
        end = start + distance[rows, None] * direction[rows]
        lo = np.minimum(start.min(axis=1), end.min(axis=1))
        hi = np.maximum(start.max(axis=1), end.max(axis=1))
        leaves = index[:, X_COUNT] > 0
        lower = boxes[leaves, X_LO : X_LO + 3]
        upper = boxes[leaves, X_HI : X_HI + 3]
        overlap = ((lo[:, None] <= upper) & (hi[:, None] >= lower)).all(axis=2)
        stats["sampled_packets"] += len(sample)
        stats["leaf_objects"] += int((overlap @ index[leaves, X_COUNT]).sum())


def profile(case, rays):
    run, _, design = prepare(case, rays)
    stats, times = Counter(), Counter()

    def instrument(name):
        kernel = getattr(native, name)

        def measured(*args, **kwargs):
            start = perf_counter_ns()
            result = kernel(*args, **kwargs)
            times[name] += perf_counter_ns() - start
            if name.startswith("nearest"):
                observe(stats, args)
            elif name.startswith("clip_reduce"):
                stats["clip_events"] += int(result)
            return result

        return measured

    with ExitStack() as stack:
        for name in (
            "nearest",
            "nearest_mask",
            "clip_reduce",
            "clip_reduce_mask",
            "focus_neighbours",
            "count_foci",
            "interact",
            "interact_pol",
            "tally",
            "offspring",
            "regroup",
        ):
            if hasattr(native, name):
                stack.enter_context(patch.object(native, name, instrument(name)))
        result = run()
    check(case, rays, result, design)
    return dict(
        case=case,
        rays=rays,
        workers=workers(),
        hit_digest=hit_digest(result),
        counts=stats,
        kernel_ms={k: v / 1e6 for k, v in times.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, default=100000)
    args = parser.parse_args()
    print(json.dumps([profile(case, args.rays) for case in CONFOCAL], indent=2))
