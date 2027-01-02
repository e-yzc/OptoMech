"""Measure axial thread envelopes and seating lands from locally cached supplier solids."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import build123d as bd
import yaml
from OCP.BRepAdaptor import BRepAdaptor_Surface

from optomech.parts import vendor

ROOT = Path(__file__).resolve().parents[3]
CAT = ROOT / "optomech/parts/catalog/thorlabs"


def land(solid, z, normal):
    """Radial interval of a planar shoulder normal to the axis."""
    faces = [
        f
        for f in solid.faces()
        if f.geom_type == bd.GeomType.PLANE and f.normal_at().Z * normal > 0.99999 and abs(f.center().Z - z) < 0.001
    ]
    face = max(faces, key=lambda f: f.area)
    radii = [e.radius for e in face.edges() if e.geom_type == bd.GeomType.CIRCLE and e.radius > 4]
    if not radii:
        raise ValueError(f"No circular edges at {z}")
    return [round(min(radii), 5), round(max(radii), 5)]


def cylinders(solid):
    for face in solid.faces():
        if face.geom_type != bd.GeomType.CYLINDER or face.area < 5:
            continue
        c = BRepAdaptor_Surface(face.wrapped).Cylinder()
        if abs(c.Axis().Direction().Z()) > 0.999999 and max(abs(v) for v in c.Location().Coord()[:2]) < 0.001:
            b = face.bounding_box()
            yield c.Radius() * 2, b.min.Z, b.max.Z


def external(path):
    r = yaml.safe_load((CAT / (path.stem + ".yaml")).read_text())
    s = r["source"]
    if vendor.file_sha256(path) != s["step_sha256"]:
        raise ValueError(f"{path.stem}: STEP revision changed")
    step = vendor.cell_record(r)["mechanical"]["step"]
    loc = bd.Plane(origin=step["origin"], x_dir=step["x"], z_dir=step["z"]).location.inverse()
    shell = max((loc * bd.import_step(path)).solids(), key=lambda a: a.bounding_box().size.Z)
    start = r["mechanical"]["cell"]["thread_start"]
    d, a, b = max((v for v in cylinders(shell) if v[1] >= start - 0.0001), key=lambda v: v[0])
    return dict(
        sku=path.stem,
        land=land(shell, start, 1),
        major=round(d, 6),
        first=round(a - start, 6),
        last=round(b - start, 6),
        tip=round(shell.bounding_box().max.Z - start, 6),
    )


def radial_overlap(a, b):
    return round(min(a[1], b[1]) - max(a[0], b[0]), 6)


def verify_sleeve(pn, body, m):
    """Check both thread spans in the seated frame, including imported spline surfaces."""
    bounds = body.bounding_box()
    base = m["body_front_z"]
    if abs(bounds.min.Z - base) > 0.001 or abs(bounds.size.Z - m["length"]) > 0.001:
        raise ValueError(f"{pn}: adapter length changed")
    recessed = m["carrier_seat"] == "internal"
    start = base if recessed else 0
    direction = 1 if recessed else -1
    seat = m["shoulder_to_seat"]
    spans = []
    for f in body.faces():
        if f.geom_type not in (bd.GeomType.BSPLINE, bd.GeomType.CYLINDER):
            continue
        b = f.bounding_box()
        spans.append((max(b.size.X, b.size.Y), b.min.Z, b.max.Z))

    def require(diameter, a, b):
        if not any(
            abs(d - diameter) < 0.001 and abs(lo - min(a, b)) < 0.001 and abs(hi - max(a, b)) < 0.001
            for d, lo, hi in spans
        ):
            raise ValueError(f"{pn}: missing thread or recess span {diameter}, {a}, {b}")

    require(m["shank_diameter"], start + direction * m["male_first"], start + direction * m["male_last"])
    # The SM1A6FW model shows the SM05 tap at its minor diameter.
    require(13.335 if pn == "SM1A6FW" else m["thread_diameter"], seat - m["tap_last"], seat - m["tap_first"])
    if m["recess_depth"]:
        require(m["recess_diameter"], seat, seat + m["recess_depth"])


def fixtures(folder):
    """Measure lands in the carrier frame after removing only the loose retaining ring."""
    import pymupdf

    from optomech.parts import audit, catalog

    for r in catalog.list_parts():
        m = r["mechanical"]
        if "cell_socket" not in m and r["kind"] != "cell_adapter":
            continue
        pn = r["part_number"]
        path = vendor.step_path(r)
        if vendor.file_sha256(path) != audit.recorded(r)["sha256"] or audit.recorded(r)["stale"]:
            raise ValueError(f"{pn}: recheck STEP")
        pdf = folder / (pn.replace("/", "_") + ".pdf")
        with pymupdf.open(pdf) as doc:
            text = "".join(doc[0].get_text().split())

        def marked(t):
            return t in text or {"SM1": "1.035-40", "SM05": "0.535-40", "SM2": "2.035-40"}[t] in text

        body = vendor.load_body(r)
        if "cell_socket" in m:
            s = m["cell_socket"]
            if not marked(s["thread"]) or len(body.solids()) != 2:
                raise ValueError(f"{pn}: check drawing and ring")
            part = max(body.solids(), key=lambda x: x.volume).rotate(bd.Axis.Y, -90)
            front = s["front"]
            if not any(
                abs(d - s["tap_diameter"]) < 0.001
                and abs(front - b - s["tap_first"]) < 0.001
                and abs(front - a - s["tap_last"]) < 0.001
                for d, a, b in cylinders(part)
            ):
                raise ValueError(f"{pn}: tap extent changed")
            outer = land(part, front, 1)
            inner = land(part, s["seat"], 1)
        else:
            verify_sleeve(pn, body, m)
            if not all(marked(m[k]) for k in ["external_thread", "internal_thread"]):
                raise ValueError(f"{pn}: check thread markings")
            if m["carrier_seat"] == "front":
                # Two coplanar lands on opposite sides of the counterbore.
                faces = [f for f in body.faces() if f.geom_type == bd.GeomType.PLANE and abs(f.center().Z) < 0.001]

                def limits(side):
                    f = max((f for f in faces if f.normal_at().Z * side > 0.999), key=lambda f: f.area)
                    radii = [e.radius for e in f.edges() if e.geom_type == bd.GeomType.CIRCLE]
                    return [round(min(radii), 5), round(max(radii), 5)]

                outer, inner = limits(-1), limits(1)
            else:
                outer, inner = land(body, 0, -1), land(body, m["shoulder_to_seat"], 1)
        yield (
            pn,
            (
                m,
                outer,
                inner,
                dict(
                    part=pn,
                    drawing_sha256=vendor.file_sha256(pdf),
                    step_sha256=vendor.file_sha256(path),
                    carrier_land=outer,
                    cell_or_stop_land=inner,
                ),
            ),
        )


def combinations(parts, profiles):
    from optomech.mechanics.cells import interface
    from optomech.parts import catalog
    from optomech.scene import SceneError

    for rec in catalog.list_parts("lens", "Thorlabs"):
        lens = rec["mechanical"]
        if "cell" not in lens:
            continue
        n = rec["part_number"]
        male = profiles[n]
        c = lens["cell"]
        for field, key in (("male_first", "first"), ("male_last", "last"), ("step_major", "major")):
            if abs(c[field] - male[key]) > 0.001:
                raise ValueError(f"{n}: remeasure {field}")
        if abs(c["back"] - c["thread_start"] - male["tip"]) > 0.001:
            raise ValueError(f"{n}: changed projection")
        for carrier, (m, outer, stop, _) in parts.items():
            if "cell_socket" not in m:
                continue
            socket = m["cell_socket"]
            for pn in [""] + [k for k, v in parts.items() if "external_thread" in v[0]]:
                adapter = parts[pn][0] if pn else None
                try:
                    fit = interface(lens, m, adapter)
                except SceneError:
                    continue
                cell_land = outer
                extra = {}
                if adapter:
                    _, foot, cell_land, _ = parts[pn]
                    recessed = adapter["carrier_seat"] == "internal"
                    extra["adapter_land_mm"] = radial_overlap(foot, stop if recessed else outer)
                    # A recessed sleeve must clear the cell's full OD up to the carrier mouth.
                    cavity = socket["tap_diameter"] if recessed else adapter["recess_diameter"]
                    extra["radial_clearance_mm"] = round((cavity - c["diameter"]) / 2, 6)
                width = radial_overlap(male["land"], cell_land)
                if min(width, *extra.values(), fit["depth_margin_mm"]) <= 0:
                    raise ValueError(f"{n} {pn} {carrier}: no seating land or clearance")
                status = "check major diameter" if abs(male["major"] - c["thread_diameter"]) > 0.001 else "nominal"
                yield dict(
                    lens=n,
                    carrier=carrier,
                    adapter=pn,
                    thread=lens["cell_thread"],
                    **fit,
                    **extra,
                    cell_land_mm=width,
                    carrier_tap_mm=socket["tap_diameter"],
                    step_major_mm=male["major"],
                    disposition=status,
                )


def report(folder, profiles, output):
    parts = dict(fixtures(folder))
    rows = list(combinations(parts, profiles))
    with output.open("w") as dest:
        writer = csv.DictWriter(dest, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps([v[-1] for v in parts.values()], indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        folder, source, output = map(Path, sys.argv[1:])
        with source.open() as stream:
            report(folder, {r["sku"]: r for r in map(json.loads, stream)}, output)
    elif len(sys.argv) == 2:
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(external, sorted(Path(sys.argv[1]).glob("L*-ML.step"))):
                print(json.dumps(row), flush=True)
    else:
        sys.exit("Specify STEP_DIR or DRAWING_DIR PROFILES.jsonl OUTPUT.csv")
