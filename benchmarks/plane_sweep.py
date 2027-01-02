"""Exact variance propagation for the clear final air gap of the large-trace lens pair."""

import argparse
import json
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np

from optomech import trace
from optomech._native import workers
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription


def sweep(design, offsets, ordered):
    if ordered:
        r = design.trace(detailed=True)["by_source"]["source_1"]["rays"]
        if np.any(r[:, 8]):
            raise ValueError("all rays must reach the sensor")
        x, y, dx, dy, dz, w = r[:, :6].T
    else:
        h = trace(design.scene, record_segments=False).detector_hits[design.detector]
        x, y, w = h["x"], h["y"], h["power"]
        dx, dy, dz = h["dir"].T
    if len(x) != design.rays or np.min(dz) <= 0:
        raise ValueError("expected the complete forward beam")
    # Hit coordinates are affine in plane displacement. Their power-weighted
    # central second moment is quadratic. Sum both transverse components.
    a = b = c = 0.0
    power = w.sum()
    for position, slope in ((x, dx / dz), (y, dy / dz)):
        # Both endpoints inside this conservative square imply containment
        # throughout. Even the smallest exported sensor radius is 41 mm.
        for edge in (offsets[0], offsets[-1]):
            if np.max(np.abs(position + edge * slope)) >= 20:
                raise ValueError("possible aperture crossing")
        u = position - (w * position).sum() / power
        v = slope - (w * slope).sum() / power
        a += (w * v * v).sum()
        b += 2 * (w * u * v).sum()
        c += (w * u * u).sum()
    return np.sqrt(((a * offsets + b) * offsets + c) / power)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, default=1_000_000)
    parser.add_argument("--planes", type=int, default=1025)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--general-reference", action="store_true", help="Retrace every plane with the non-sequential engine too"
    )
    args = parser.parse_args()
    if args.planes < 3 or args.repeats < 1:
        parser.error("need at least three planes and one repeat")
    spec = replace(load_prescription("examples/sequential/pair.yaml"), wavelengths_nm=(587.6,), optimize=None)
    front, rear = spec.lenses
    offsets = np.linspace(-1.0, 1.0, args.planes)
    design = PreparedPrescription(spec, rays=args.rays)
    results = dict(rays=args.rays, planes=args.planes, workers=workers())
    curves = {}
    for name in ("ordered", "general"):
        samples = []
        for _ in range(args.repeats + 1):
            start = perf_counter()
            curves[name] = sweep(design, offsets, name == "ordered")
            samples.append(perf_counter() - start)
        results[name + "_seconds"] = samples[1:]
    # Only count direct trace calls, excluding all preparation and validation.
    direct = []
    general = []
    reference = []
    for i, offset in enumerate(offsets):
        prescription = replace(spec, lenses=(front, replace(rear, gap_after=rear.gap_after + float(offset))))
        plane = PreparedPrescription(prescription, rays=args.rays)
        start = perf_counter()
        row = plane.trace()["by_source"]["source_1"]
        direct.append(perf_counter() - start)
        if row["hits"] != args.rays:
            raise ValueError("direct trace lost rays")
        reference.append(row["rms_radius_mm"])
        if args.general_reference or i in {0, len(offsets) // 2, len(offsets) - 1}:
            start = perf_counter()
            h = trace(plane.scene, record_segments=False).detector_hits[plane.detector]
            general.append(perf_counter() - start)
            w = h["power"]
            if len(w) != args.rays:
                raise ValueError("general trace lost rays")
            radius = np.sqrt(sum(np.average((h[k] - np.average(h[k], weights=w)) ** 2, weights=w) for k in ("x", "y")))
            np.testing.assert_allclose(radius, reference[-1], atol=1e-12, rtol=0)
            del h, w
    if args.general_reference:
        results["direct_general_seconds"] = sum(general)
        results["general_speedup"] = sum(general) / median(results["general_seconds"])
    results["direct_ordered_seconds"] = sum(direct)
    results["ordered_speedup"] = sum(direct) / median(results["ordered_seconds"])
    for name, curve in curves.items():
        if not np.isfinite(curve).all():
            raise ValueError("nonfinite radius")
        np.testing.assert_allclose(curve, reference, atol=1e-12, rtol=0)
        results[name + "_max_error_mm"] = float(np.max(abs(curve - reference)))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
