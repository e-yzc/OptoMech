"""Numba control with exactly the same geometric restrictions as the AOT kernels."""

import numba as nb
import numpy as np


@nb.njit(parallel=True, cache=True)
def discs(pos, dirs, sf, boxes, tree, order, inf, dist, ids):
    for run in nb.prange(len(dist) // 32):
        hint = -1
        for i in range(np.int64(run) * 32, np.int64(run) * 32 + 32):
            best, idx = inf, -1
            node = -1
            while node < len(tree):
                start, size = 0, 1
                if node < 0:
                    if hint < 0:
                        node = 0
                        continue
                else:
                    lo, hi = 0.0, best + 1e-9
                    for axis in range(3):
                        l = boxes[node, axis] - pos[i, axis]
                        h = boxes[node, axis + 3] - pos[i, axis]
                        d = dirs[i, axis]
                        if d == 0:
                            if l > 0 or h < 0:
                                hi = -1.0
                        else:
                            inv = 1.0 / d
                            lo = max(lo, (l if d > 0 else h) * inv)
                            hi = min(hi, (h if d > 0 else l) * inv)
                    if lo > hi:
                        node = tree[node, 2]
                        continue
                    start, size = tree[node, 0], tree[node, 1]
                for m in range(start, start + size):
                    obj = hint if node < 0 else order[m]
                    if node >= 0 and obj == hint:
                        continue
                    if dirs[i, 2] == 0:
                        continue
                    t = (sf[obj, 2] - pos[i, 2]) / dirs[i, 2]
                    if t > 1e-9 and (t < best or (t == best and obj < idx)):
                        x = pos[i, 0] - sf[obj, 0] + t * dirs[i, 0]
                        y = pos[i, 1] - sf[obj, 1] + t * dirs[i, 1]
                        if x * x + y * y <= sf[obj, 14] ** 2:
                            best, idx = t, obj
                node += 1
            dist[i], ids[i], hint = best, idx, idx
