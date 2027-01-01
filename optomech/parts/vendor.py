"""Vendor CAD files. They are downloaded on request into a local cache and never committed.

A record points at its file with `mechanical.step.url`. The cache is `~/.cache/optomech`
unless OPTOMECH_CACHE is set.

Downloads are deliberately slow and narrow: only parts that are named or used by a scene,
one at a time, with a pause in between and a user agent that says what this is. The files
stay the vendor's; nothing here redistributes them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from functools import cache
from pathlib import Path
from typing import Any

from . import catalog
from .step_dimensions import MEASUREMENT_DECIMALS, PROFILE_TOLERANCE_MM, _extent, _measure_body, rim_lands
from .step_dimensions import _at_rim as _at_rim
from .step_dimensions import _post_shoulders as _post_shoulders
from .step_dimensions import _profile_errors as _profile_errors
from .step_dimensions import _sphere as _sphere

DELAY_S = 30.0  # pause between downloads; the vendor's robots.txt asks crawlers for 30 s


def cache_dir() -> Path:
    return Path(os.environ.get("OPTOMECH_CACHE", Path.home() / ".cache" / "optomech"))


def cell_record(record: dict) -> dict:
    """Use an assembly frame without submitting a barrel to the bare-glass STEP audit."""
    s = record["source"]
    z = s["step_axis"]
    step = dict(url=s["step_url"], origin=s["step_origin"], z=z, x=[0, 1, 0] if z[0] else [1, 0, 0])
    return dict(record, mechanical=dict(record["mechanical"], step=step))


def step_path(record: dict) -> Path | None:
    """Where this part's vendor STEP file lives in the cache, or None if the record names no file."""
    step = record["mechanical"].get("step")
    if not step:
        return None
    name = str(record["part_number"]).replace("/", "_") + ".step"
    return cache_dir() / "step" / record["vendor"].lower() / name


def has_step(record: dict) -> bool:
    path = step_path(record)
    return path is not None and path.is_file()


_HEAD, _TAIL = b"ISO-10303-21", b"END-ISO-10303-21;"


def _whole(data: bytes) -> bool:
    """True for a STEP file from its first line to its last: a download cut short has the first only."""
    return data.lstrip().startswith(_HEAD) and data.rstrip().endswith(_TAIL)


@cache
def _whole_file(path: str, mtime_ns: int, size: int) -> bool:
    with open(path, "rb") as f:
        head = f.read(256)
        f.seek(max(0, size - 256))
        return head.lstrip().startswith(_HEAD) and f.read().rstrip().endswith(_TAIL)


def step_usable(record: dict) -> bool:
    """The file is cached and is a whole STEP file. A cut-off or foreign file is not used: the part falls back to
    its model everywhere, and `fetch` and `audit` say so."""
    if not has_step(record):
        return False
    path = step_path(record)
    assert path is not None  # has_step
    try:
        stat = path.stat()
        return _whole_file(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_digest(record: dict) -> str:
    """A short digest of everything an audit depends on in the record: its optical and mechanical numbers and the
    part-frame datum (not the url, not the stored audit). A stored audit holds only while this is unchanged."""
    mech = {k: v for k, v in record["mechanical"].items() if k != "step"}
    step = {k: v for k, v in (record["mechanical"].get("step") or {}).items() if k in ("origin", "x", "z")}
    text = json.dumps({"optical": record.get("optical", {}), "mechanical": mech, "step": step}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _store(path: Path, data: bytes) -> None:
    """Write the file whole or not at all: an interrupted write must not leave half a body in the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, path)


def _by_hand(record: dict) -> str:
    return (f"the catalog model of {record['part_number']} is used meanwhile; to get the vendor body, save the STEP "
            f"file from the vendor's page and run: optomech fetch {record['part_number']} --from FILE")


def _agent() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"optomech/{version('optomech')} (CAD file fetch for parts in use)"
    except PackageNotFoundError:
        return "optomech (CAD file fetch for parts in use)"


def _download(url: str) -> bytes:
    import urllib.request

    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": _agent()}), timeout=60) as r:
        return r.read()


def barrel_record(record: dict) -> dict:
    """An identical manufacturer's part may have CAD distributed by another supplier."""
    equivalent = record["mechanical"].get("step_equivalent")
    return catalog.load_part(equivalent, "objective") if equivalent else record


def fetch(part_numbers: list[str], force: bool = False, delay_s: float = DELAY_S, progress=None,
          local: dict[str, str | Path] | None = None) -> list[dict]:
    """Download the STEP files of the named parts, one at a time with a pause between downloads.

    Files already in the cache are not requested again. There is no way to fetch the whole
    catalog at once: name the parts, or pass the parts of a scene.

    `local` maps a part number to a STEP file already on this machine (saved by hand from the vendor's page): it is
    copied into the cache and nothing is requested for that part. A failure never raises: the row says what failed
    and what to do, and every command that draws bodies uses the part's model until the file is there.
    """
    say = progress or (lambda message: None)
    given = {catalog.load_part(pn)["part_number"]: Path(f) for pn, f in (local or {}).items()}
    out, downloaded = [], 0
    for record in [catalog.load_part(pn) for pn in dict.fromkeys([*part_numbers, *given])]:
        requested = record["part_number"]
        if requested not in given:
            record = barrel_record(record)
        if "cell" in record["mechanical"]:
            record = cell_record(record)
        path = step_path(record)
        row = {"part_number": requested, "path": str(path) if path else None}
        if requested != record["part_number"]:
            row["step_equivalent"] = record["part_number"]
        if record["source"].get("synthetic"):
            row["status"] = "synthetic part: there is no vendor file, its model is its body"
        elif path is None:
            row["status"] = "no STEP file in the record (mechanical.step)"
        elif record["part_number"] in given:
            source = given[record["part_number"]]
            try:
                data = source.read_bytes()
                if not _whole(data):
                    raise ValueError("not a whole STEP file (it must start with ISO-10303-21 and end with END-ISO-10303-21;)")
                _store(path, data)
                row["status"] = "imported"
            except (OSError, ValueError) as e:
                row["status"], row["hint"] = f"failed: {source}: {e}", _by_hand(record)
        elif path.is_file() and not force and not step_usable(record):
            row["status"] = "cached file is not a whole STEP file"
            row["hint"] = f"download it again with: optomech fetch {record['part_number']} --force; " + _by_hand(record)
        elif path.is_file() and not force:
            row["status"] = "cached"
        else:
            if downloaded and delay_s > 0:
                say(f"waiting {delay_s:g} s before the next download")
                time.sleep(delay_s)
            url = row["url"] = record["mechanical"]["step"]["url"]
            say(f"downloading {record['part_number']}")
            downloaded += 1
            try:
                data = _download(url)
                if not data.lstrip().startswith(_HEAD):
                    raise ValueError("the server did not return a STEP file")
                if not _whole(data):
                    raise ValueError("the download was cut short")
                _store(path, data)
                row["status"] = "downloaded"
            except Exception as e:  # report per part and keep going
                row["status"], row["hint"] = f"failed: {e}", _by_hand(record)
        if path is not None and path.is_file():
            row["bytes"] = path.stat().st_size
            audited = (record["mechanical"]["step"].get("audit") or {}).get("sha256")
            if audited and step_usable(record):  # is this the file the record was checked against?
                row["matches_audited_file"] = file_sha256(path) == audited
        out.append(row)
    return out


# ---------------------------------------------------------------- bodies in the part frame


def has_body(record: dict) -> bool:
    """True when the file is cached and the record says where the part frame sits in it."""
    step = record["mechanical"].get("step") or {}
    return step_usable(record) and all(k in step for k in ("origin", "x", "z"))


def _no_body(record: dict) -> str:
    pn = record["part_number"]
    if has_step(record) and not step_usable(record):
        return f"the cached vendor file of '{pn}' is not a whole STEP file; run: optomech fetch {pn} --force"
    return (f"no vendor body for '{pn}'; run: optomech fetch {pn} (or, with the file saved by hand: "
            f"optomech fetch {pn} --from FILE)")


@cache
def _load(path: str, mtime: float, origin: tuple, x: tuple, z: tuple):
    import build123d as bd

    shape = bd.import_step(path)
    solids = shape.solids()
    if not solids:  # some vendor files hold surfaces only; close them into solids
        shape = bd.Compound(children=[bd.Solid(shell) for shell in shape.shells()])
    elif not all(_is_body(s) for s in solids):  # others hold faces as solids beside the part: those are left out
        shape = bd.Compound(children=[s for s in solids if _is_body(s)])
    return bd.Plane(origin=origin, x_dir=x, z_dir=z).location.inverse() * shape


def _is_body(solid) -> bool:
    """False for a face that a vendor file stores as a solid: an engraved letter (no volume) or a surface without
    bounds (no vertices, a bounding box of 1e100 mm and a volume to match)."""
    box = solid.bounding_box()
    return abs(solid.volume) > 1e-9 and max(abs(c) for c in (*box.min, *box.max)) < 1e6


def load_body(record: dict):
    """The vendor body moved into the engine's part frame (audit.FRAMES). Do not modify the result."""
    if not has_body(record):
        raise catalog.CatalogError(_no_body(record))
    step, path = record["mechanical"]["step"], step_path(record)
    assert path is not None  # has_body
    return _load(str(path), path.stat().st_mtime, tuple(step["origin"]), tuple(step["x"]), tuple(step["z"]))


def derived(record: dict, name: str, compute):
    """A value worked out from the vendor body (`compute()`), kept in the cache under `name` and
    reused until the STEP file or the record's datum changes. The value must be JSON."""
    if not has_body(record):
        raise catalog.CatalogError(_no_body(record))
    step_file, step = step_path(record), record["mechanical"]["step"]
    assert step_file is not None  # has_body
    stored = step_file.parent.parent.parent / name / step_file.parent.name / (step_file.stem + ".json")
    key = [step_file.stat().st_mtime_ns, step["origin"], step["x"], step["z"]]
    try:
        saved = json.loads(stored.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved[name]
    except (OSError, ValueError, KeyError):
        pass
    value = compute()
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_text(json.dumps({"key": key, name: value}), encoding="utf-8")
    return value


def extent(record: dict) -> tuple[list[float], list[float]]:
    """Opposite corners of the whole vendor body in the part frame, knobs and screws included."""
    lo, hi = derived(record, "extent", lambda: [list(c) for c in _extent(load_body(record), main_only=False)])
    return lo, hi


def measure(record: dict) -> dict[str, Any]:
    body = load_body(record)
    out = _measure_body(record, body)
    m = record["mechanical"]
    if "rim_lands" in m:
        out["rim_lands"] = rim_lands(body, m["diameter"] / 2)
    return out


def compare(record: dict, tolerance: float = 0.05) -> list[dict]:
    """Record value against the vendor body for every field that can be measured. `agrees` is True or False for a
    field compared, None for one that could not be read off the body (an aspheric face no point of which could be
    sampled); an aspheric face's row also gives the number of points compared (`samples`). An empty list: nothing
    of this record could be measured."""
    return compare_dimensions(record, measure(record), tolerance)


def compare_dimensions(record: dict, measured: dict[str, Any], tolerance: float,
                       *, recorded: bool = False) -> list[dict]:
    """Compare STEP measurements. Saved dimensions and profile errors have finite precision."""
    values = {**record.get("optical", {}), **record["mechanical"]}
    rows = []

    # Three decimals for lengths and four for sag errors in records
    # without explicit precision. Keep the body comparison at full precision.
    saved = ((record["mechanical"].get("step") or {}).get("audit") or {}) if recorded else {}
    digits = saved.get("decimals") if recorded else MEASUREMENT_DECIMALS
    if digits is not None and (type(digits) is not int or not 1 <= digits <= 12):
        raise catalog.CatalogError("STEP audit decimals must be an integer from 1 to 12")

    def comparison(delta, limit, places):
        half = 0.5 * 10**(-places)
        if recorded and delta - half <= limit < delta + half:
            return {"agrees": None, "difference_interval_mm": [max(0., delta-half), delta+half]}
        return {"agrees": delta <= limit}

    for field, got in measured.items():
        if field.startswith("profile"):  # aspheric face against the record's sag; the record's value is the sag itself
            error, samples = got
            places = digits or 4
            value = None if error is None else round(error, places)
            verdict = {"agrees": None} if error is None else comparison(error, PROFILE_TOLERANCE_MM, places)
            rows.append({"field": f"asphere{field[-1]} sag", "record": "profile",
                         "vendor_body": value, "difference": value, **verdict, "samples": samples})
            continue
        if field not in values:
            continue
        want = values[field]
        if field == "edge_thickness" and "edge_with_bevels" in measured:  # a vendor states either: the nearer one counts
            got = min(got, measured["edge_with_bevels"], key=lambda g: abs(float(want) - g))
        if field == "rim_lands":
            places = digits or 6
            delta = max((abs(a - b) for w, g in zip(want, got) for a, b in zip(w, g)), default=math.inf)
            if len(want) != len(got) or any(len(land) != 2 for land in got):
                delta = math.inf
            rows.append({"field": field, "record": want, "vendor_body": [[round(x, places) for x in g] for g in got],
                         "difference": None if math.isinf(delta) else round(delta, places),
                         **comparison(delta, min(.001, tolerance), places)})
            continue
        pairs = list(zip(want, got)) if isinstance(want, list) else [(want, got)]
        delta = max((0.0 if w == g else abs(float(w) - g) for w, g in pairs), default=math.inf)
        if isinstance(want, list) and len(want) != len(got):  # a face more or fewer than the record has
            delta = math.inf
        places = digits or 3
        body = [round(g, places) for g in got] if isinstance(got, list) else round(got, places)
        rows.append({"field": field, "record": want, "vendor_body": body,
                     "difference": None if math.isinf(delta) else round(delta, places),
                     **comparison(delta, tolerance, places)})
    return rows
