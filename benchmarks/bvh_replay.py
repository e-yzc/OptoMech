"""Capture a sample of real confocal search calls, then time only their native traversal."""

import hashlib
from unittest.mock import patch

import numpy as np
from large_traces import check, hit_digest, prepare

from optomech._native import native


def capture(n):
    trace, _, design = prepare("confocal_spectrometer", n)
    search = native.nearest_mask
    calls = []

    def record(*args):
        result = search(*args)
        # Skip the axial probe. Sample a contiguous window to preserve
        # coherence, rotating the offset across primary and neighbor rows.
        count = len(args[0])
        if count < 1024:
            return result
        size = min(16384, count)
        start = (len(calls) * 7 % 16) * ((count - size) // (16 * 32)) * 32
        saved = list(args)
        for index in (0, 1, 2, 17, 18, 19, 22):
            saved[index] = args[index][start : start + size].copy()
        saved[-1] = 1
        calls.append(saved)
        return result

    with patch.object(native, "nearest_mask", record):
        result = trace()
    check("confocal_spectrometer", n, result, design)
    checks = dict(trace_digest=hit_digest(result), calls=len(calls), rows=sum(len(a[0]) for a in calls))
    if not calls:
        raise ValueError("No packet-sized calls to replay")

    def digest():
        h = hashlib.sha256(checks["trace_digest"].encode())
        for a in calls:
            for index in (0, 1, 2, 17, 18, 19, 22):
                h.update(np.ascontiguousarray(a[index]).data)
        return h.hexdigest()

    def replay():
        for a in calls:
            search(*a)

    expected = digest()
    replay()
    if digest() != expected:
        raise ValueError("Replayed distances, object IDs or clipping masks differ from the full trace")
    return replay, expected, checks
