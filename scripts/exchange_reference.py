"""Create an exchange packet from one saved candidate or compare two packets."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from optomech.scene import SceneError
from optomech.scene.values import sag
from optomech.sequential.exchange import convert, read_system
from optomech.sequential.surface_paraxial import focal
from optomech.sequential.surfaces import SurfaceTrace

STATUS = ("detected", "clipped", "missed", "tir", "aim_failed")
LIMITS = {"index": 1e-10, "efl_mm": 1e-6, "rms_mm": 1e-7, "intercept_mm": 1e-7, "default": 1e-10}


def _last_intercept(face, frames, ray):
    """Back-project a detected ray to the last optical sag in its own vertex frame."""
    (vertex, axes), (sensor, rotation) = frames
    origin = (sensor - vertex + rotation[:, :2] @ ray[:2]) @ axes
    direction = ray[2:5] @ rotation.T @ axes
    if abs(direction[2]) < 1e-12:
        raise SceneError("Ray parallel to last vertex plane")
    z = 0.0
    for _ in range(40):
        xyz = origin + direction * ((z - origin[2]) / direction[2])
        r = math.hypot(*xyz[:2])
        height = sag(1 / face.radius, r, face.conic, face.asphere) + face.a2 * r**2
        if abs(z - height) < 1e-11:
            return xyz[:2]
        z = height
    raise SceneError("Last surface back-projection failed")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(data):
    if isinstance(data, dict):
        return {k: _finite(v) for k, v in data.items()}
    if isinstance(data, (tuple, list)):
        return [_finite(x) for x in data]
    if isinstance(data, float) and math.isinf(data):
        return str(data)
    return data


def _identity(x):
    return float(x) or 0.0  # Normalize signed zero without quantizing vendor units.


def generate(source, folder, count=512):
    system = read_system(source, [])
    trace = SurfaceTrace(system, count)
    field_ids = [tuple(map(_identity, field)) for field in trace.fields]
    if not 1 <= count <= 100000 or len(set(field_ids)) != len(trace.fields):
        raise SceneError("Use 1 to 100000 rays and distinct fields")
    waves = system.wavelengths_nm
    if len(set(map(_identity, waves))) != len(waves):
        raise SceneError("Use distinct wavelengths")
    frames = list(system.frames())
    last = trace.numbers[-2]
    surfaces = {}
    for i, row in enumerate(system.data()["surfaces"]):
        if i:
            pos, axes = frames[i - 1]
            row.update(vertex_mm=pos.tolist(), local_to_world=axes.tolist())
        surfaces[f"S{i}"] = row
    # A coordinate break changes the frame, not the refractive index. Collapse it
    # before testing axial symmetry or propagating a paraxial ray through glass.
    physical = replace(system, surfaces=system.absolute_faces(), optimize=None)
    centered = not any(f.transformed for f in physical.surfaces)
    channels = {}
    for wave, weight, table in zip(waves, system.wavelength_weights, trace.tables, strict=True):
        efl = None
        if centered:
            try:
                efl = focal(physical, "effective_focal_length_mm", wave)
            except SceneError:
                pass
        channels[str(_identity(wave))] = dict(
            weight=weight,
            efl_mm=efl,
            index={f"S{i}": float(row[4]) for i, row in zip(trace.numbers, table, strict=True)},
        )
    fields = {str(f): w for f, w in zip(field_ids, system.field_weights, strict=True)}
    try:
        revision = subprocess.check_output(
            ["git", "describe", "--always", "--dirty", "--abbrev=40"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = None
    model = dict(
        surfaces=surfaces,
        fields=fields,
        wavelengths=channels,
        primary_nm=waves[system.primary - 1],
        stop=trace.stop,
        entrance_pupil_mm=trace.pupil,
        aiming=system.aiming,
        aiming_reference=system.aiming_reference,
        image_fno=system.image_fno,
        spots={},
    )
    manifest = dict(
        version=1,
        revision=revision,
        source=source.name,
        source_sha256=_hash(source),
        units=dict(length="mm", wavelength="nm", angle="deg"),
        sampling=dict(
            count=count,
            rule="j=0..N-1, r=sqrt((j+0.5)/N), phi=j*pi*(3-sqrt(5))",
            coordinates="unit disk at stop for iterative aiming, entrance pupil otherwise",
        ),
        frame="local XY in mm, vertex origin, axes are columns of local_to_world",
        last_surface=last,
        rms="detected rays about their power-weighted centroid per field and wavelength",
        tolerances=LIMITS,
        model=model,
        diagnostics={},
        destination_checks="untested",
    )
    j = np.arange(count)
    phi = j * np.pi * (3 - np.sqrt(5))
    points = np.sqrt((j[:, None] + 0.5) / count) * np.c_[np.cos(phi), np.sin(phi)]
    with TemporaryDirectory(dir=folder.parent) as temp:
        root = Path(temp)
        for ext in ("zmx", "seq"):
            result = convert(source, root / f"candidate.{ext}")
            manifest["diagnostics"][ext] = result["diagnostics"]
        with (root / "rays.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("nm x_deg y_deg j u v status terminal last_x last_y image_x image_y power".split())
            for i, wave in enumerate(waves):
                for field in trace.fields:
                    rays = trace.sample(i, field, points)
                    hits = rays[rays[:, 8] == 0]
                    rms = None
                    if hits[:, 5].sum() > 0:
                        centroid = np.average(hits[:, :2], axis=0, weights=hits[:, 5])
                        rms = math.sqrt(np.average(((hits[:, :2] - centroid) ** 2).sum(axis=1), weights=hits[:, 5]))
                    model["spots"][str(tuple(map(_identity, (wave, *field))))] = dict(
                        rms_mm=rms, counts=dict(Counter(STATUS[int(r[8])] for r in rays))
                    )
                    for k, ray in enumerate(rays):
                        vals = [None] * 5
                        if not ray[8]:
                            xy = _last_intercept(system.surfaces[last], [frames[last - 1], frames[-1]], ray)
                            vals = [*xy, *ray[:2], ray[5]]
                        writer.writerow(
                            [float(wave), *field, k, *points[k], STATUS[int(ray[8])], trace.numbers[int(ray[7])], *vals]
                        )
        manifest["sha256"] = {p.name: _hash(p) for p in root.iterdir()}
        (root / "manifest.json").write_text(json.dumps(_finite(manifest), indent=2, allow_nan=False) + "\n")
        folder.mkdir()
        for p in root.iterdir():
            p.rename(folder / p.name)


def _diff(a, b, path="", limit=LIMITS["default"]):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                yield f"{path}/{key} missing from {'reference' if key not in a else 'candidate'}"
            else:
                yield from _diff(a[key], b[key], f"{path}/{key}", LIMITS.get(key, limit))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from _diff(x, y, f"{path}/{i}", limit)
    elif isinstance(a, (float, int)) and isinstance(b, (float, int)):
        if not math.isclose(a, b, rel_tol=0, abs_tol=limit):
            yield f"{path} {a} -> {b}"
    elif a != b:
        yield f"{path} {a} -> {b}"


def _physical_rows(manifest):
    """Map source row IDs to physical encounter order, keeping the recorded absolute frames."""
    model = manifest["model"]
    surfaces = model["surfaces"]
    ids = [i for i in range(len(surfaces)) if not surfaces[f"S{i}"]["coordinate_break"]]
    mapping = {source: number for number, source in enumerate(ids)}
    # Coordinate breaks split gaps arbitrarily. Vertex positions carry all three displacement components.
    model["surfaces"] = {f"S{mapping[i]}": surfaces[f"S{i}"] for i in ids}
    for i in ids[1:]:
        row = surfaces[f"S{i}"]
        for key in ("decenter_mm", "tilt_deg", "thickness"):
            del row[key]
    for channel in model["wavelengths"].values():
        indices = channel["index"]
        channel["index"] = {f"S{mapping[i]}": indices[f"S{i}"] for i in ids[1:]}
    model["stop"] = mapping[model["stop"]]
    manifest["last_surface"] = mapping[manifest["last_surface"]]
    return mapping


def _coordinates(key):
    return tuple(map(_identity, key.strip("()").split(",")))


def _match_channels(reference, candidate):
    """Match each distinct channel once, independent of order or decimal rounding boundaries."""

    def matcher(axis):
        targets = [_coordinates(k) for k in reference[axis]]

        @cache
        def resolve(point):
            matches = [
                target
                for target in targets
                if len(target) == len(point)
                and all(abs(x - y) <= LIMITS["default"] for x, y in zip(point, target, strict=True))
            ]
            if len(matches) > 1:
                raise SceneError(f"Ambiguous {axis} match for {point}")
            return matches[0] if matches else point

        return resolve

    waves = matcher("wavelengths")
    fields = matcher("fields")

    def channel(point):
        return (*waves(point[:1]), *fields(point[1:]))

    for axis, match in (("wavelengths", waves), ("fields", fields), ("spots", channel)):
        aligned = {}
        for key, value in candidate[axis].items():
            point = match(_coordinates(key))
            label = str(point[0] if axis == "wavelengths" else point)
            if label in aligned:
                raise SceneError(f"Ambiguous {axis} match for {key}")
            aligned[label] = value
        candidate[axis] = aligned
    return channel


def compare(reference, candidate):
    def read(folder, mapping, channel):
        rows = {}
        with (folder / "rays.csv").open() as stream:
            for row in csv.DictReader(stream):
                point = tuple(_identity(row.pop(k)) for k in ("nm", "x_deg", "y_deg"))
                key = (*channel(point), int(row.pop("j")))
                row["terminal"] = str(mapping[int(row["terminal"])])
                if key in rows:
                    raise SceneError(f"Duplicate ray {key}")
                rows[key] = {k: float(v) if v and k != "status" else v for k, v in row.items()}
        return rows

    manifests = []
    for label, folder in (("reference", reference), ("candidate", candidate)):
        manifest = json.loads((folder / "manifest.json").read_text())
        manifests.append(manifest)
        # Check each file against its own manifest. Reordered exports can legitimately differ in bytes.
        for name in ("candidate.zmx", "candidate.seq", "rays.csv"):
            path = folder / name
            if not path.is_file():
                yield f"{label}/{name} missing"
            elif _hash(path) != manifest.get("sha256", {}).get(name):
                yield f"{label}/{name} SHA-256 differs from manifest"
    a, b = manifests
    first, second = _physical_rows(a), _physical_rows(b)
    # Align both ray tables to the reference manifest, including older packets
    # whose manifest keys were rounded while the CSV held full precision.
    left_channel = _match_channels(a["model"], a["model"])
    right_channel = _match_channels(a["model"], b["model"])
    for key in ("version", "units", "sampling", "frame", "last_surface", "rms", "tolerances", "model"):
        yield from _diff(a[key], b[key], key)
    if not all((folder / "rays.csv").is_file() for folder in (reference, candidate)):
        return
    left, right = read(reference, first, left_channel), read(candidate, second, right_channel)
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            yield f"missing ray {key}"
        else:
            yield from _diff(left[key], right[key], f"ray {key}", LIMITS["intercept_mm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rays", type=int, default=512)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        failed = False
        for difference in compare(args.source, args.output):
            print(difference)
            failed = True
        raise SystemExit(int(failed))
    generate(args.source, args.output, args.rays)
