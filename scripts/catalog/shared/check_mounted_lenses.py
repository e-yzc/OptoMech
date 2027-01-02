"""Measure mounted singlets from cached Thorlabs STEP assemblies (dimensions in mm)."""

import json
import sys
from pathlib import Path

import build123d as bd
from OCP.BRepAdaptor import BRepAdaptor_Surface


def measure(path):
    parts = list(bd.import_step(path).solids())
    assert len(parts) == 3, len(parts)
    (glass,) = [s for s in parts if any(f.geom_type == bd.GeomType.SPHERE for f in s.faces())]
    plane = max((f for f in glass.faces() if f.geom_type == bd.GeomType.PLANE), key=lambda f: f.area)
    direction = tuple(plane.normal_at())
    i = max(range(3), key=lambda k: abs(direction[k]))
    assert abs(direction[i]) > 0.999999
    sign = round(direction[i])

    def bounds(s):
        b = s.bounding_box()
        return sorted(round(sign * tuple(p)[i], 6) for p in (b.min, b.max))

    def cylinders(s):
        out = set()
        for f in s.faces():
            if f.geom_type != bd.GeomType.CYLINDER:
                continue
            c = BRepAdaptor_Surface(f.wrapped).Cylinder()
            if abs(c.Axis().Direction().Coord()[i]) < 0.999999:
                continue
            if max(abs(v - axis[k]) for k, v in enumerate(c.Location().Coord()) if k != i) > 0.0001:
                continue
            out.add((round(2 * c.Radius(), 6), *bounds(f)))
        return sorted(out)

    ring, shell = sorted((s for s in parts if s is not glass), key=lambda s: bounds(s)[1] - bounds(s)[0])
    sphere = next(f for f in glass.faces() if f.geom_type == bd.GeomType.SPHERE)
    surf = BRepAdaptor_Surface(sphere.wrapped).Sphere()
    radius = surf.Radius()
    axis = list(surf.Location().Coord())
    center = sign * axis[i]
    rear = bounds(plane)[0]
    r = radius if center > rear else -radius
    front = center - r
    origin = (front + rear) / 2
    h, g, a = cylinders(shell), cylinders(glass), cylinders(ring)
    axis[i] = sign * origin

    def circles(s):
        out = set()
        for edge in s.edges():
            if edge.geom_type == bd.GeomType.CIRCLE and edge.radius > 4:
                lo, hi = bounds(edge)
                if abs(hi - lo) < 1e-5:
                    out.add((round(edge.radius * 2, 6), lo))
        return sorted(out)

    return dict(
        offset=axis,
        edges=circles(ring),
        seats=circles(shell),
        axis=i,
        sign=sign,
        origin=round(sign * origin, 7),
        t=round(rear - front, 6),
        r=round(r, 6),
        glass=g,
        body=bounds(shell),
        housing=h,
        ring=bounds(ring),
        lands=a,
    )


def process(path):
    try:
        return path.stem, measure(path)
    except Exception:
        import traceback

        return path.stem, dict(error=traceback.format_exc())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        for sku, result in pool.map(process, sorted(Path(sys.argv[1]).glob("L*-ML.step"))):
            print(json.dumps([sku, result]), flush=True)
