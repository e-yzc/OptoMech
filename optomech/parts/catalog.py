"""Vendor part records.

One YAML file per part at catalog/<vendor>/<file>.yaml. A record links the optical
model (what the tracer needs) to the mechanical data (what layout, collision checks
and the parts list need). Part frames: audit.FRAMES.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import yaml

from .catalog_schema import CLAMP_FIELDS as CLAMP_FIELDS
from .catalog_schema import FIBER_KIND as FIBER_KIND
from .catalog_schema import FIBER_MECHANICAL as FIBER_MECHANICAL
from .catalog_schema import FIBER_OPTICAL as FIBER_OPTICAL
from .catalog_schema import HOLE_KEYS, NON_TRACED, OPTIC_KINDS, CatalogError, _check
from .catalog_schema import MECHANICAL_FIELDS as MECHANICAL_FIELDS
from .catalog_schema import PRISM_OPTICAL as PRISM_OPTICAL
from .catalog_schema import _check_hole as _check_hole
from .catalog_schema import _positive_number as _positive_number

CATALOG_DIR = Path(__file__).parent / "catalog"
# libyaml's safe loader where PyYAML was built with it (about 8x faster on the records, the same data), else PyYAML's.
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _Catalog(Mapping[str, dict]):
    """One catalog load. Keep selection and file lookup independent of record decoding."""

    def __init__(self, meta: dict[str, list[str]], rows: dict[str, bytes], decoded: dict[str, dict]):
        self.meta = meta  # upper-case part number -> [relative path, kind, vendor], in file order
        self._rows = rows
        self._decoded = decoded

    def __iter__(self) -> Iterator[str]:
        return iter(self.meta)

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, key: str) -> dict:
        if key not in self._decoded:
            name, kind, vendor = self.meta[key]
            record = json.loads(self._rows[key], object_hook=_decode)
            _check(record, CATALOG_DIR / name)
            if (str(record["part_number"]).upper(), record["kind"], record["vendor"]) != (key, kind, vendor):
                raise CatalogError(f"{name}: inconsistent catalog index")
            self._decoded.setdefault(key, record)
        return self._decoded[key]


def _index(records: dict[str, dict]) -> _Catalog:
    out: dict[str, dict] = {}
    meta: dict[str, list[str]] = {}
    for name, record in records.items():
        path = CATALOG_DIR / name
        _check(record, path)
        key = str(record["part_number"]).upper()
        if key in out:  # two vendors, one name: a scene could not say which it means
            raise CatalogError(f"{path.parent.name}/{path.name}: part number '{record['part_number']}' is already "
                               f"used by a {out[key]['vendor']} record; rename one of them")
        out[key] = record
        meta[key] = [name, record["kind"], record["vendor"]]
    return _Catalog(meta, {}, out)


def _encode(value):
    """YAML includes dates and infinite optical radii, neither a JSON scalar."""
    if isinstance(value, dict):
        if any(not isinstance(k, str) or k in ("$date", "$float") for k in value):
            raise ValueError("Unrepresentable catalog key")
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if type(value) is datetime.date:
        return {"$date": value.isoformat()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": str(value)}
    return value


def _decode(obj: dict):
    if "$date" in obj:
        return datetime.date.fromisoformat(obj["$date"])
    if "$float" in obj:
        return float(obj["$float"])
    return obj


def _sources() -> dict[str, bytes]:
    prefetched = None
    if __package__:  # Wheel and portable builds also execute this file as a standalone script.
        from .._prefetch import take

        prefetched = take(CATALOG_DIR)
    paths = {f"{p.parent.name}/{p.name}": p for p in sorted(CATALOG_DIR.glob("*/*.yaml"))}
    if prefetched is not None and paths.keys() == prefetched.keys():
        return {name: prefetched[name] for name in paths}
    return {name: path.read_bytes() for name, path in paths.items()}


def _parse(files: dict[str, bytes]) -> dict[str, dict]:
    return {name: yaml.load(data, Loader=_LOADER) for name, data in files.items()}


def _fingerprint(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, data in files.items():
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


# Bump for changes to validation or encoding. Each snapshot is built from a fully checked catalog.
_SCHEMA = 5


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _pack(files: dict[str, bytes], records: _Catalog) -> bytes:
    # One JSON array. A literal newline cannot occur inside a compact JSON value, so
    # each part can be decoded independently. Protect the index and all rows together.
    header = _json([_SCHEMA, _fingerprint(files), records.meta])
    payload = b",\n".join([header, *(_json(_encode(record)) for record in records.values())])
    return b"[" + _json(hashlib.sha256(payload).hexdigest()) + b",\n" + payload + b"]"


def _unpack(raw: bytes, files: dict[str, bytes] | None) -> _Catalog:
    checksum, _, payload = raw.partition(b",\n")
    if not payload.endswith(b"]") or checksum != b"[" + _json(hashlib.sha256(payload[:-1]).hexdigest()):
        raise ValueError("damaged catalog snapshot")
    header, *rows = payload[:-1].split(b",\n")
    schema, digest, meta = json.loads(header)
    if schema != _SCHEMA or len(rows) != len(meta):
        raise ValueError("outdated catalog snapshot")
    if files is not None and (digest != _fingerprint(files) or [m[0] for m in meta.values()] != list(files)):
        raise ValueError("edited catalog")
    return _Catalog(meta, dict(zip(meta, rows, strict=True)), {})


def snapshot_bytes() -> bytes:
    """Build the packaged snapshot directly from validated YAML, ignoring any developer cache."""
    files = _sources()
    return _pack(files, _index(_parse(files)))


def _write_cache(path: Path, files: dict[str, bytes], records: _Catalog) -> None:
    # Competing CLI processes can each publish a complete file. A read-only checkout still works.
    with suppress(OSError, TypeError, ValueError):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / path.name
            tmp.write_bytes(_pack(files, records))
            tmp.replace(path)


@cache
def _records() -> _Catalog:
    root = Path(__file__).resolve().parents[2]
    checkout = CATALOG_DIR == root / "optomech/parts/catalog" and (root / "pyproject.toml").is_file()
    snapshot = root / f".cache/catalog-v{_SCHEMA}.json" if checkout else CATALOG_DIR / "snapshot.json"
    # Frozen apps and the offline viewer ship immutable catalogs. A checkout or regular
    # wheel can be edited, so verify all file names and contents even on a cache hit.
    fixed = getattr(sys, "frozen", False) or sys.platform == "emscripten"
    files = None if fixed else _sources()
    try:
        return _unpack(snapshot.read_bytes(), files)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        pass
    if files is None:
        files = _sources()
    records = _index(_parse(files))
    if checkout:
        _write_cache(snapshot, files, records)
    return records


def record_path(part_number: str) -> Path:
    """The file a part's record was read from, out of the index the catalog's cached load keeps: no file is opened.
    A file moved or removed since that load makes the catalog load again once."""
    key = str(load_part(part_number)["part_number"]).upper()  # an unknown part raises here, as load_part does
    meta = _records().meta.get(key)
    path = CATALOG_DIR / meta[0] if meta else None
    if path is not None and not path.is_file():
        _records.cache_clear()
        meta = _records().meta.get(key)
        path = CATALOG_DIR / meta[0] if meta else None
    if path is None:  # a synthetic_mounts fixture, or a part whose file went away
        raise CatalogError(f"no record file for '{part_number}'")
    return path


def list_parts(kind: str | None = None, vendor: str | None = None) -> list[dict]:
    records = _records()
    return [records[key] for key, (_, k, v) in records.meta.items() if (kind is None or k == kind)
            and (vendor is None or v.lower() == vendor.lower())]


def vendors() -> list[str]:
    return sorted({v for _, _, v in _records().meta.values()})


def is_synthetic(part_number: str) -> bool:
    """True for a generated part (`source.synthetic`, see the generic generators): no vendor sells it, so it has no vendor
    body, drawing or item page, and its model is its body."""
    return bool(load_part(part_number)["source"].get("synthetic", False))


_fixtures: ContextVar[dict[str, dict]] = ContextVar("synthetic_mounts")


@contextmanager
def synthetic_mounts(*paths: Path) -> Iterator[None]:
    """Resolve additional synthetic mounts by explicit name only within this context."""
    records = dict(_fixtures.get({}))
    for path in paths:
        record = yaml.load(path.read_text(encoding="utf-8"), Loader=_LOADER)
        _check(record, path)
        key = record["part_number"].upper()
        if record["kind"] != "mount" or record["source"].get("synthetic") is not True or key in _records():
            raise CatalogError(f"{path.name}: expected a synthetic mount with a unique part number")
        if key in records and records[key] != record:
            raise CatalogError(f"{path.name}: duplicate mount '{key}'")
        records[key] = record
    token = _fixtures.set(records)
    try:
        yield
    finally:
        _fixtures.reset(token)


def load_part(part_number: str, kind: str | None = None) -> dict:
    key = str(part_number).upper()
    record = _records().get(key) or _fixtures.get({}).get(key)
    if record is None:
        known = sorted(r["part_number"] for r in list_parts(kind))
        raise CatalogError(f"unknown part '{part_number}'. Known{' ' + kind if kind else ''} parts: {', '.join(known)}")
    if kind is not None and record["kind"] != kind:
        raise CatalogError(f"'{part_number}' is a {record['kind']}, but a {kind} is needed here")
    return record


def element_params(part_number: str) -> dict:
    """Flatten an optic's record into the parameters the scene builder expects."""
    return optic_params(load_part(part_number))


def optic_params(record: dict) -> dict:
    """Use the same scene fields for both proposed and installed optics."""
    part_number = record["part_number"]
    if record["kind"] == "objective":
        if "shoulder_to_nose" not in record["mechanical"]:
            raise CatalogError(f"{part_number}: missing objective barrel datums")
        o = record["optical"]
        return {"type": "ideal_lens", "focal_length": o["focal_length"], "diameter": o["pupil_diameter"],
                "housing_diameter": record["mechanical"]["diameter"]}
    if record["kind"] == "fiber_mount":
        m = record["mechanical"]
        return {"type": "detector", "diameter": m["diameter"], "clear_aperture": m["clear_aperture"]}
    if record["kind"] not in OPTIC_KINDS:
        raise CatalogError(f"'{part_number}' is a {record['kind']}, not an optic; use it under 'mount' or 'table'")
    params = {"type": record["kind"]}
    if "diameter" in record["mechanical"]:
        params["diameter"] = record["mechanical"]["diameter"]
    # clear_aperture included: light outside it meets the bezel
    params.update({k: v for k, v in record["optical"].items() if k not in NON_TRACED and k not in HOLE_KEYS})
    optical = record["optical"]
    if "hole_diameter" in optical:  # a pinhole: the hole passes light, the disc around it stops it
        params["aperture"] = {"annulus": [optical["hole_diameter"], params.pop("diameter")]}
    elif "hole_range" in optical:  # an iris: the scene sets the opening within the range (scene/elements.py)
        params["opening_range"] = list(optical["hole_range"])
    if "ar_reflectance" in params and "wavelength_range_nm" in record["optical"]:  # the coating holds over its band
        params["ar_band_nm"] = list(record["optical"]["wavelength_range_nm"])
    if "cube_side" in record["mechanical"]:
        params["cube_side"] = record["mechanical"]["cube_side"]
    return params


def splitter_substrate(part_number: str) -> dict | None:
    """Opt-in geometry from a splitter's nominal material and the existing mechanical dimensions.

    The measured R and T are for the whole component, so the extra interfaces have no added loss.
    """
    return _splitter_substrate(load_part(part_number))


def _splitter_substrate(record: dict) -> dict | None:
    nominal = record.get("nominal", {})
    if record["kind"] != "beamsplitter" or "substrate" not in nominal:
        return None
    model = {"substrate": nominal["substrate"]}
    mech = record["mechanical"]
    if "cube_side" not in mech:
        model["thickness"] = mech["thickness"]
        if "wedge_arcmin" in nominal:
            model["wedge_deg"] = nominal["wedge_arcmin"] / 60
    return model


def price_usd(part_number: str) -> float | None:
    """The vendor list price in USD, None where the record has none."""
    return (load_part(part_number).get("commercial") or {}).get("price_usd")


def wavelength_range_nm(part_number: str) -> tuple[float, float] | None:
    """Where the part's coating (or uncoated glass) is specified to work, None where the record does not say."""
    band = (load_part(part_number).get("optical") or {}).get("wavelength_range_nm")
    return None if band is None else (float(band[0]), float(band[1]))


def cache_token() -> object:
    """An opaque identity for caches holding derived part measurements."""
    return _records()


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(snapshot_bytes())
