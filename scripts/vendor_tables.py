"""Read offline product tables as draft catalog records. No downloads or catalog writes.

Use a UTF-8 CSV with Stock Number (Edmund) or Item # (Thorlabs), Kind, Description,
Drawing URL or Product URL, Checked, and the dimensions below. Length columns take
(mm), (inches) or explicit units on each value. STEP Origin (mm), STEP X and STEP Z
are three-component vectors. Prices require an explicit USD designation and a date.
"""

from __future__ import annotations

import csv
import functools
import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

_IDS = {"Edmund Optics": ("stock number", "stock #", "stock no", "sku"),
        "Thorlabs": ("item #", "item number", "item no", "item")}
_LENGTHS = {
    "diameter": "diameter|dia|outer diameter|maximum diameter",
    "thread_length": "thread length|mounting projection",
    "thread_diameter": "thread diameter",
    "shoulder_to_nose": "shoulder to nose|length excluding threads",
    "working_distance": "working distance|wd",
    "tube_lens_focal_length": "tube lens focal length|compatible tube lens focal length",
    "parfocal_length": "parfocal length|parfocal distance",
    "focal_length": "focal length|focal length fl|efl|effective focal length",
    "thickness": "thickness|center thickness ct|center thickness|ct|t c",
    "edge_thickness": "edge thickness et|edge thickness|et|t e",
    "clear_aperture": "clear aperture ca|clear aperture|ca",
    "r1": "radius r1|radius of curvature r1|radius of curvature|r1|r",
    "r2": "radius r2|radius of curvature r2|r2",
    "efl": "effective focal length efl|effective focal length|focal length|efl|f",
    "bfl": "back focal length bfl|back focal length|bfl|f b",
    "optic_diameter": "size of compatible optics|optic diameter|optics diameter",
    "axis_height": "centerline height|optical axis height|axis height|optical height",
    "min_optic_thickness": "min. thickness of compatible optics|min optic thickness",
    "max_optic_thickness": "max. thickness of compatible optics|max optic thickness",
    "shoulder_x": "shoulder x",
    "shoulder_aperture": "shoulder aperture",
    "ring_aperture": "ring aperture",
    "ring_thickness": "ring thickness",
    "screw_tip_diameter": "screw tip diameter",
    "screw_from_shoulder": "screw from shoulder",
    "post_offset": "post offset",
    "seat_depth": "seat depth",
    "width": "width|overall width",
    "height": "height|holder height",
    "length": "length|l",
    "bore_depth": "bore depth|post hole depth",
    "bore_diameter": "bore diameter",
    "post_diameter": "post diameter|compatible post diameter",
    "reach_min": "reach min|minimum reach",
    "reach_max": "reach max|maximum reach",
    "hole_from_end": "hole from end",
}
_REQUIRED = {
    "lens": "diameter thickness r1 r2",
    "objective": "diameter working_distance tube_lens_focal_length parfocal_length",
    "mirror": "diameter thickness",
    "mount": "optic_diameter axis_height width thickness",
    "post": "diameter length",
    "post_holder": "diameter height bore_depth",
    "base": "length width thickness hole_from_end reach_min reach_max",
}
_THREADS = {"mount": {"post_thread": "compatible post|post thread"},
            "post": {"stud_thread": "male thread|stud thread"},
            "post_holder": {"base_thread": "mounting threads|base thread"},
            "base": {"holder_thread": "holder thread", "table_thread": "table thread"}}
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_MAG = r"(?:\d+(?:\.\d*)?|\.\d+)"
_UNIT = r'mm|inches|inch|in|"'
_SCALE = {"mm": 1., "inches": 25.4, "inch": 25.4, "in": 25.4, '"': 25.4}
_DASH = str.maketrans({"–": "-", "−": "-", "″": '"', "₁": "1", "₂": "2"})


def _key(s: str) -> str:
    return " ".join(s.translate(_DASH).strip().rstrip(":.").lower().replace("_", " ").split())


def _number(value: str) -> float:
    if not re.fullmatch(_NUM, value) or not math.isfinite(float(value)):
        raise ValueError("expected a finite decimal")
    return float(value)


def _length(value: str, unit: str, signed: bool = False, allow_zero: bool = False) -> float:
    # Take the nominal dimension only for explicit symmetric or bilateral tolerances.
    m = re.fullmatch(rf'Ø?\s*({_NUM})\s*(?:±\s*{_MAG}|\+{_MAG}\s*/\s*-{_MAG})?\s*({_UNIT})?', value, re.I)
    if not m or not (m[2] or unit):
        raise ValueError("expected a length in mm or inches")
    suffix = (m[2] or unit).lower()
    if unit and _SCALE[unit] != _SCALE[suffix]:
        raise ValueError("units contradict column heading")
    n = _number(m[1]) * _SCALE[suffix]
    if not math.isfinite(n) or (n == 0 and not allow_zero) or (not signed and n < 0):
        raise ValueError("invalid length")
    return n


def _thread(s: str) -> str:
    s = s.replace(" ", "").replace("×", "x").replace("¼", "1/4").upper()
    known = {"M4X0.7": "M4", "M6X1": "M6", "M6X1.0": "M6", "8/32": "8-32", "#8-32": "8-32"}
    if s not in known and s not in {"M4", "M6", "8-32", "1/4-20"}:
        raise ValueError("unrecognized thread")
    return known.get(s, s)


def _link(s: str) -> str:
    u = urlsplit(s)
    if u.scheme != "https" or not u.hostname or u.username is not None or u.port not in (None, 443) or re.search(r"[\s\\]", s):
        raise ValueError("expected an HTTPS URL")
    return s


def _vector(s: str) -> list[float]:
    values = re.split(r"\s*,\s*|\s+", s.removeprefix("[").removesuffix("]").strip())
    if len(values) != 3:
        raise ValueError("expected three components")
    return [_number(x) for x in values]


@functools.lru_cache(maxsize=512)
def _dimension_header(name: str) -> tuple[str, str]:
    base = re.sub(rf" (?:\((?:{_UNIT})\)|(?:{_UNIT}))$", "", name)
    return base, name[len(base):].strip(" ()")


def _row(data: dict[str, str], vendor: str, pn: str, path: Path, line: int) -> tuple[dict | None, list[str]]:
    errors: list[str] = []

    def field(names, parse=str, *, required=False):
        values = [data[k] for k in names.split("|") if data.get(k)]
        label = names.split("|")[0]
        if not values:
            if required:
                errors.append(f"missing {label}")
            return None
        if len(values) > 1:
            errors.append(f"ambiguous {label}")
            return None
        try:
            return parse(values[0])
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            return None

    shape = _key(data.get("type", ""))
    kind = _key(data.get("kind", "")).replace(" ", "_")
    if not kind and shape in ("plano-convex lens", "plano-concave lens"):
        kind = "lens"
    if kind not in _REQUIRED:
        return None, ["missing or unsupported kind"]
    if data.get("vendor", vendor).casefold() != vendor.casefold():
        return None, ["vendor mismatch"]
    checked = field("checked|date checked", lambda s: date.fromisoformat(s).isoformat())
    product = field("product url|item url", _link)
    drawing = field("drawing url|pdf drawing|source url", _link)
    if not (drawing or product):
        errors.append("missing drawing or product URL")
    source = {"note": f"Draft from {path.name}, line {line}. Check dimensions and STEP datum before use."}
    if checked:
        source["checked"] = checked
    if drawing or product:
        source["url"] = drawing or product
    mech: dict = {}
    rec = {"part_number": pn, "vendor": vendor, "kind": kind, "mechanical": mech, "source": source,
           "description": field("description|product name|name", required=True) or ""}
    commercial = {"url": product} if product else {}
    price = field("price (usd)|price usd|unit price (usd)", lambda v: _number(v.removeprefix("$").strip()))
    if price is not None:
        if price > 0 and checked:
            commercial["price_usd"] = price
        else:
            errors.append("USD price requires a positive amount and Checked date")
    if commercial:
        rec["commercial"] = commercial
        if checked:
            commercial["checked"] = checked
    step = {}
    for key, names, parse in (("url", "step url|step", _link), ("origin", "step origin (mm)|step origin mm", _vector),
                              ("x", "step x", _vector), ("z", "step z", _vector)):
        if (v := field(names, parse)) is not None:
            step[key] = v
    if step:
        mech["step"] = step
    for key, names in _THREADS.get(kind, {}).items():
        if v := field(names, _thread):
            mech[key] = v

    if kind == "post" and (datum := field("length between shoulders")):
        if datum.lower() in ("true", "false"):
            mech["length_between_shoulders"] = datum.lower() == "true"
        else:
            errors.append("length between shoulders must be true or false")

    optical: dict = {}
    nominal: dict = {}
    if kind in ("lens", "mirror", "objective"):
        rec["optical"] = optical
        if coating := field("coating"):
            optical["coating"] = coating
        if band := field("wavelength range (nm)|wavelength range nm|wavelength range"):
            m = re.fullmatch(rf"({_NUM})\s*-\s*({_NUM})\s*(nm)?", band.translate(_DASH), re.I)
            if m and ("wavelength range" not in data or m[3]) and 0 < float(m[1]) < float(m[2]) < math.inf:
                optical["wavelength_range_nm"] = [float(m[1]), float(m[2])]
            else:
                errors.append("invalid wavelength range in nm")
    if kind == "lens":
        if material := field("substrate|material|glass", required=True):
            optical["material"] = material
        wl = field("focal length specification wavelength (nm)|design wavelength (nm)", _number)
        if wl is not None:
            if wl > 0:
                nominal["wavelength_nm"] = wl
            else:
                errors.append("invalid reference wavelength")
    if kind == "mirror":
        r = field("reflectance (%)|reflectivity (%)", lambda v: _number(v.removesuffix("%")), required=True)
        if r is not None:
            if 0 <= r <= 100:
                optical["reflectance"] = r / 100
            else:
                errors.append("invalid reflectance")

    if kind == "objective":
        for key, labels in (("na", "na|numerical aperture|numerical aperture na"), ("magnification", "magnification")):
            if (value := field(labels, required=True)) is None:
                continue
            try:
                optical[key] = _number(value.lower().rstrip("x×").strip() if key == "magnification" else value)
                if optical[key] <= 0 or (key == "na" and optical[key] >= 1):
                    errors.append(f"invalid {key}")
            except ValueError as exc:
                errors.append(f"{key}: {exc}")
        if field("immersion", str.lower, required=True) != "air":
            errors.append("only air objectives are supported")
        else:
            optical["immersion"] = "air"
        if field("conjugate", str.lower, required=True) != "infinity":
            errors.append("only infinity objectives are supported")
        if thread := field("external thread|mounting threads"):
            mech["external_thread"] = thread

    optional = {"objective": "length focal_length shoulder_to_nose thread_length thread_diameter",
                "lens": "clear_aperture edge_thickness efl bfl", "mirror": "clear_aperture",
                "mount": ("clear_aperture min_optic_thickness max_optic_thickness shoulder_x shoulder_aperture "
                          "ring_aperture ring_thickness screw_tip_diameter screw_from_shoulder post_offset seat_depth"),
                "post_holder": "post_diameter bore_diameter"}
    required = _REQUIRED[kind].split()
    dimensions: dict[str, list[tuple[str, str]]] = {}
    for name, value in data.items():
        base, unit = _dimension_header(name)
        dimensions.setdefault(base, []).append((unit, value.translate(_DASH)))
    for key in required + optional.get(kind, "").split():
        aliases = _LENGTHS[key].split("|")
        if kind == "post_holder" and key == "height":
            aliases += ["length"]
        found = [pair for name in aliases for pair in dimensions.get(name, [])]
        if not found:
            if key == "r2" and shape in ("plano-convex lens", "plano-concave lens"):
                optical["r2"] = math.inf
            elif key in required:
                errors.append(f"missing {key}")
            continue
        # Vendor pages sometimes give both units. Retain the metric nominal only
        # when the explicitly labeled inch column independently gives the same value.
        offset = key in ("shoulder_x", "post_offset")
        if len(found) == 2 and {u and _SCALE[u] for u, _ in found} == {1., 25.4}:
            try:
                a, b = (_length(v, u, signed=True, allow_zero=offset) for u, v in found)
                if math.isclose(a, b, rel_tol=0, abs_tol=1e-9):
                    found = [pair for pair in found if pair[0] == "mm"]
            except ValueError:
                pass
        if len(found) != 1:
            errors.append(f"ambiguous {key}")
            continue
        unit, raw = found[0]
        try:
            if key in ("r1", "r2") and raw.lower() in ("plano", "flat", "inf", "infinity", "∞"):
                optical[key] = math.inf
                continue
            if key == "optic_diameter" and (m := re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", raw)):
                lo, hi = (_length(x, unit) for x in m.groups())
                if lo >= hi:
                    raise ValueError("invalid range")
                mech.update(optic_diameter=hi, optic_diameter_range=[lo, hi])
                continue
            if key in ("efl", "bfl") and "@" in raw:
                raw, nm = raw.split("@", 1)
                if not nm.strip().lower().endswith("nm"):
                    raise ValueError("expected reference wavelength in nm")
                w = _number(nm.strip()[:-2].strip())
                if w <= 0 or nominal.get("wavelength_nm", w) != w:
                    raise ValueError("invalid or inconsistent reference wavelength")
                nominal["wavelength_nm"] = w
            target = mech
            if key in ("efl", "bfl"):
                target = nominal
            if kind == "objective" and key in ("working_distance", "tube_lens_focal_length", "parfocal_length", "focal_length"):
                target = optical
            if (key in ("r1", "r2") or (kind == "lens" and key == "thickness")
                    or (key == "clear_aperture" and kind in ("lens", "mirror"))):
                target = optical
            target[key] = _length(raw.strip(), unit, offset or key in ("r1", "r2", "efl", "bfl"), allow_zero=offset)
        except ValueError as exc:
            errors.append(f"{key}: {exc}")
    if kind == "objective" and not errors:
        datums = {"shoulder_to_nose", "thread_length", "thread_diameter"}
        if step or datums.intersection(mech):
            missing = (datums | {"external_thread"}) - mech.keys()
            if missing:
                errors.append(f"missing objective barrel fields: {sorted(missing)}")
            else:
                length = mech["thread_length"] + mech["shoulder_to_nose"]
                if not math.isclose(mech.setdefault("length", length), length, abs_tol=.001):
                    errors.append("objective length disagrees with mounting projection and shoulder to nose")
        f = optical["tube_lens_focal_length"] / optical["magnification"]
        if not math.isclose(optical.setdefault("focal_length", f), f):
            errors.append("objective focal length disagrees with magnification and tube lens")
        optical["pupil_diameter"] = 2 * f * optical["na"]
        source["note"] += " Ideal pupil estimated from twice the focal length times NA."
    if nominal:
        rec["nominal"] = nominal
    return rec, errors


def read_table(path: Path, vendor: str) -> Iterator[tuple[int, dict | None, list[str]]]:
    """Yield physical row-start lines, partial drafts and diagnostics. Reject both copies of duplicate IDs.

    Two passes keep memory proportional to distinct IDs, independent of product descriptions or metadata.
    An unrecoverable CSV syntax error terminates the table.
    """
    if vendor not in _IDS:
        raise ValueError(f"unsupported vendor: {vendor}")
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        try:
            header = [_key(x) for x in next(rows, [])]
            ids = [i for i, name in enumerate(header) if name in (*_IDS[vendor], "part number")]
            if not header or "" in header or len(set(header)) != len(header) or len(ids) != 1:
                yield 1, None, ["expected unique nonempty headers and one vendor part number column"]
                return
            idx = ids[0]

            def identifier(row):
                raw = row[idx].strip() if idx < len(row) else ""
                return raw.removeprefix("#").strip() if vendor == "Edmund Optics" else raw

            seen = Counter(identifier(row).casefold() for row in rows if row)
            source.seek(0)
            rows = csv.reader(source, strict=True)
            next(rows)
            while True:
                line = rows.line_num + 1
                row = next(rows, None)
                if row is None:
                    break
                if not row:
                    continue
                pn = identifier(row)
                if len(row) != len(header):
                    yield line, None, ["wrong column count"]
                elif not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.+_-]*(?:/[a-zA-Z0-9_-]+)?", pn) or ".." in pn:
                    yield line, None, ["missing or invalid part number"]
                elif seen[pn.casefold()] > 1:
                    yield line, None, [f"duplicate part number: {pn}"]
                else:
                    data = {k: v.strip() for k, v in zip(header, row, strict=True) if v.strip()}
                    yield line, *_row(data, vendor, pn, path, line)
        except (csv.Error, UnicodeError) as exc:
            yield max(1, rows.line_num), None, [f"cannot read CSV: {exc}"]
