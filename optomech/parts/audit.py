"""Catalog audit: each record next to the vendor body it was checked against.

`part_audit` is the data (also printed by `optomech audit`); `serve` is a page that shows
the vendor body, the engine's own model of the part and the part frame on top of each other.

`record_audit` writes the outcome into the record (`mechanical.step.audit`): the date, the verdict, what was
measured, and the size and SHA-256 of the file it was measured on. With that a record stays checked on a machine
that has no vendor file, and after the vendor moves or revises the file: `part_audit` reports the stored verdict
while the record is unchanged, and says when the cached file is not the one that was audited.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from ..view.assets import THREE_MODULES
from . import catalog, vendor

_PAGE = Path(__file__).parents[1] / "view" / "static" / "catalog.html"

# Where the part frame sits, by kind.
FRAMES = {
    "cell_adapter": "Origin on the carrier seat, +z toward the mounted lens.",
    "objective_adapter": "Origin at the carrier seating face, +z toward the specimen.",
    "objective": "Standalone barrel centred on the axial envelope. +z points toward the specimen.",
    "fiber_cable": "Origin at the first facet core, x along the plug into the boot. Only the seated end is used.",
    "fiber_mount": "x along the adapter axis into the connector, z toward the top. See the drawing datum in source.note.",
    "lens": "Origin midway between the two vertices. z is the optical axis, from the r1 surface to the r2 surface.",
    "mirror": "Origin at the centre of the reflecting face. z is the normal, pointing out of the face.",
    "beamsplitter": "Origin at the cube centre. z is the normal of the splitting plane, y is up.",
    "detector": "Origin at the centre of the sensor. x is the direction the light travels, into the camera; z is up.",
    "adapter": "Origin at the centre of the lower end. z runs up the sleeve.",
    "block": "Origin at the centre of the face. z is its normal.",
    "filter": "Origin at the centre of the coated face. z is its normal, the way the light passes.",
    "grating": "Origin at the centre of the ruled face. z is its normal, out of the face for a reflecting grating, the "
               "way the light passes for a transmitting one; y runs along the grooves.",
    "phase_plate": "Origin at the centre of the face the light enters (the flat face of an axicon). z is its normal, "
                   "the way the light passes; the phase is added in that plane, the glass lies beyond it.",
    "polarizer": "Origin at the centre of the front face. z is its normal, the way the light passes.",
    "waveplate": "Origin at the centre of the front face. z is its normal, the way the light passes.",
    "faraday_rotator": "Origin at the centre of the housing. z is its axis: light along +z is turned by rotation_deg "
                       "from x toward y.",
    "prism": "Origin at the profile's [0, 0] at mid height. z is the element axis (the profile's first coordinate), x "
             "the profile's second, y the height (up at roll 0).",
    "aom": "Origin at the centre of the housing, on the sound column. z is its axis, the way the light passes; the "
           "sound travels along +x.",
    "mount": "Origin on the optical axis at mid thickness. x is the optical axis pointing out of the front, z is up.",
    "post": "Origin at the centre of the bottom end. z runs up the post.",
    "post_holder": "Origin at the centre of the bottom face. z is up, x points along the thumbscrew.",
    "base": "Origin under the post holder hole, on the bottom face. x points along the slot, z is up.",
    "breadboard": "Origin at the corner with the smallest x and y, on the top face. z is up.",
    "fiber": "None: a fibre is the mode of a detector's face (its axis is the detector's), not a solid part.",
}

CLAMP_FRAME = ("Origin on the post axis, at the height where the optic rests on the bottom arm. x is the optical axis "
               "pointing out of the front, y from the post toward the optic, z is up.")


def _plain(value):
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def recorded(record: dict) -> dict | None:
    """The audit stored in the record, or None. `stale` when the record's numbers or datum changed since: the stored
    verdict then says nothing about the record as it is now."""
    stored = (record["mechanical"].get("step") or {}).get("audit")
    if not isinstance(stored, dict):
        return None
    out = _plain({k: (str(v) if k == "checked" else v) for k, v in stored.items()})
    out["stale"] = stored.get("record") != vendor.record_digest(record)
    return out


NOT_MEASURED = "not measured"


def verdict(rows: list[dict]) -> str:
    """The verdict on `vendor.compare`'s rows. `differs: FIELDS` when a field compared is out of tolerance; `agrees`
    when at least one field was compared and every one agrees; `not measured` when none was (the audit has no rule
    for the kind, or none of the record's fields could be read off the body). Fields that could not be read off the
    body are named after it: `agrees; not measured: asphere1 sag`."""
    differing = [c["field"] for c in rows if c["agrees"] is False]
    unread = [c["field"] for c in rows if c["agrees"] is None]
    if differing:
        status = f"differs: {', '.join(differing)}"
    elif any(c["agrees"] for c in rows):
        status = "agrees"
    else:
        return NOT_MEASURED + (f": {', '.join(unread)}" if unread else "")
    return status + (f"; {NOT_MEASURED}: {', '.join(unread)}" if unread else "")


def bfl_tolerance_mm(bfl: float) -> float:
    """Catalog consistency screen, independent of the mechanical tolerances."""
    if isinstance(bfl, bool) or not math.isfinite(bfl):
        raise ValueError("Expected a finite nominal back focal length")
    return max(.06, abs(bfl) * .01)


def prescription_digest(record: dict) -> str:
    """Bind the focal check to this part, its prescription, published values and source."""
    fields = {k: record.get(k) for k in ("vendor", "part_number", "source", "nominal")}
    fields["geometry"] = vendor.record_digest(record)
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def lens_tier(record: dict) -> str:
    """Highest recorded lens evidence. Assembly checks belong to individual pairs."""
    stored = recorded(record)
    if stored:
        if stored["stale"]:
            return "stale"
        return "step" if stored["status"] == "agrees" else "review"
    evidence = record.get("lens_check")
    if not evidence:
        return "unverified"
    if evidence.get("digest") != prescription_digest(record):
        return "stale"
    if "cell" in record["mechanical"]:
        return "cell"
    tier = evidence.get("tier")
    if tier not in ("prescription", "drawing"):
        return "review"
    return str(tier)


def checks(record: dict) -> dict:
    """What has been checked of a record, as `parts` and `get_part` show it: `body_audit`, the stored machine check
    of the record's outer dimensions and part frame against the vendor STEP body (`audit PART --record`):
    `agrees (DATE)`, `differs: FIELDS (DATE)` or `not measured (DATE)` (the body is on file but the audit has no rule
    that measures this kind), `stale` added when the record changed since, `none` when never recorded, `synthetic`
    for a generated part, `no body (fiber)`."""
    src = record["source"]
    if src.get("synthetic"):
        body = "synthetic"
    elif record["kind"] == "fiber":
        body = "no body (fiber)"
    elif (stored := recorded(record)) is None:
        body = "none"
    else:
        body = f"{stored.get('status')} ({stored.get('checked')})" + (", stale" if stored["stale"] else "")
    result = {"body_audit": body}
    if record["kind"] == "lens" and not src.get("synthetic"):
        result["lens_verification"] = lens_tier(record)
        if src.get("geometry_from"):
            result["prescription_basis"] = "inferred from " + ", ".join(src["geometry_from"])
        if cell := record["mechanical"].get("cell_thread"):
            result["cell"] = f"{cell}, glass only"
            if "cell" in record["mechanical"]:
                result["cell"] = f"{cell}, seated"
                result["body_audit"] = "mounted STEP and drawing checked"
                if src.get("cell_review"):
                    result["cell_review"] = src["cell_review"]
    return result


_DIMENSIONS = frozenset("""
    body_front_z shoulder_to_seat shoulder_to_nose thread_length
    plug_length plug_front_x plug_diameter jacket_diameter
    diameter edge_thickness thickness width axis_height clear_aperture optic_diameter size cube_side
    min_optic_thickness max_optic_thickness optic_diameter_range post_diameter height seat_depth post_offset front_plate_thickness pitch hole_inset length
    rim_lands screw_tip_diameter screw_from_shoulder flat_rim_width shoulder_x shoulder_aperture ring_thickness ring_aperture
    tap_offset body_offset bore_depth bore_diameter max_optic_height base_height top_height seat_x seat_y
    body_x body_y hole_from_end reach_min reach_max r1 r2 radii thicknesses radius hole_diameter hole_range
""".split())


def _dimensions(record: dict, tolerance_mm: float) -> dict:
    source, mech = record["source"], record["mechanical"]
    step = mech.get("step") or {}
    stored = recorded(record)
    measured = {}
    if source.get("synthetic"):
        status = "synthetic"
    elif record["kind"] == catalog.FIBER_KIND:
        status = "no_body"
    elif not stored:
        status = "not_recorded"
    elif stored["stale"]:
        status = "stale"
    else:
        status = "not_measured"
        # Keep infinite radii as numbers until the comparison is complete.
        for key, value in step["audit"].get("measured", {}).items():
            if key in ("asphere1 sag", "asphere2 sag"):
                side = key.removeprefix("asphere").removesuffix(" sag")
                measured["profile" + side] = (value["error"], value["samples"])
            else:
                measured[key] = value
    rows = vendor.compare_dimensions(record, measured, tolerance_mm, recorded=True)
    if rows:
        status = ("differs" if any(r["agrees"] is False for r in rows) else
                  "uncertain" if any(r["agrees"] is None for r in rows) else "agrees")
    # Preserve vendor caveats where a result still needs human review.
    # A STEP URL alone cannot locate the optic or the camera sensor.
    review = {}
    if status in ("not_recorded", "stale", "uncertain", "differs", "not_measured"):
        review["source_note"] = source.get("note")
        review["missing_step_frame"] = [k for k in ("origin", "x", "z") if k not in step]
    dimensions = _DIMENSIONS.intersection(mech.keys() | record.get("optical", {}).keys())
    return {
        "part_number": record["part_number"], "vendor": record["vendor"], "kind": record["kind"],
        "source_url": source.get("url"), "source_checked": str(source["checked"]) if source.get("checked") else None,
        "step_url": step.get("url"), "record_digest": vendor.record_digest(record),
        "recorded": {k: v for k, v in stored.items() if k != "measured"} if stored else None,
        "status": status, "checks": _plain(rows), **review,
        "unchecked_fields": sorted(dimensions.difference(row["field"] for row in rows)),
    }


def audit_catalog_dimensions(part_numbers: list[str] | None = None, *, tolerance_mm: float = .05) -> dict:
    """Compare recorded STEP measurements without accessing vendor files or importing CAD.

    The status applies only to the measured dimensions. A stale audit cannot
    certify an edited record. Values straddling a tolerance after rounding are uncertain.
    """
    from collections import Counter

    if (isinstance(tolerance_mm, bool) or not isinstance(tolerance_mm, (int, float))
            or not math.isfinite(tolerance_mm) or tolerance_mm < 0):
        raise catalog.CatalogError("tolerance_mm must be a finite, nonnegative number")
    if part_numbers is None:
        records = catalog.list_parts()
    else:
        records = [catalog.load_part(pn) for pn in dict.fromkeys(part_numbers)]
    parts = [_dimensions(record, tolerance_mm) for record in records]
    return {"parts": parts, "summary": dict(Counter(p["status"] for p in parts)),
            "tolerance_mm": tolerance_mm, "profile_tolerance_mm": vendor.PROFILE_TOLERANCE_MM,
            "scope": "Recorded STEP dimensions only. Verify unchecked fields against the current vendor drawing."}


def listing_row(record: dict) -> dict:
    """Public catalog summary shared by the CLI and the standalone catalog build."""
    return {
        "part_number": record["part_number"],
        "vendor": record["vendor"],
        "kind": record["kind"],
        "description": record["description"],
        **checks(record),
        "orderable": not record["source"].get("synthetic", False),
    }


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _with_audit(text: str, block: dict) -> str:
    """The record's YAML text with `block` as the `audit` entry of its `step` block, every other character kept
    (comments included). An earlier audit entry is replaced."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.strip() == "step:"), None)
    if start is None:
        raise catalog.CatalogError("the record has no 'step:' block under 'mechanical' to store an audit in")
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > _indent(lines[start])):
        end += 1
    while not lines[end - 1].strip():  # blank lines after the block stay after it
        end -= 1
    body = lines[start + 1:end]
    child = _indent(next(line for line in body if line.strip() and not line.lstrip().startswith("#")))
    kept, skipping = [], False
    for line in body:
        if line.strip() and _indent(line) <= child:
            skipping = line.strip() == "audit:"
        if not skipping:
            kept.append(line)
    dumped = yaml.safe_dump({"audit": block}, sort_keys=False, width=1000).rstrip("\n").split("\n")
    return "\n".join(lines[:start + 1] + kept + [" " * child + line for line in dumped] + lines[end:])


def measure_record(record: dict) -> dict:
    """Measure an installed or staged record against its local STEP without writing it."""
    pn, step = record["part_number"], record["mechanical"].get("step") or {}
    if vendor.step_usable(record) and not all(k in step for k in ("origin", "x", "z")):
        raise catalog.CatalogError(f"the record of '{pn}' has no part-frame datum; give mechanical.step its origin, x and z "
                                   "(docs/catalog-schema.md) before auditing it")
    if not vendor.has_body(record):
        raise catalog.CatalogError(vendor._no_body(record))
    file = vendor.step_path(record)
    assert file is not None  # has_body
    checks = vendor.compare(record)
    block = {"checked": datetime.date.today(), "status": verdict(checks), "decimals": vendor.MEASUREMENT_DECIMALS,
             "sha256": vendor.file_sha256(file), "bytes": file.stat().st_size, "record": vendor.record_digest(record),
             "measured": {c["field"]: {"error": c["vendor_body"], "samples": c["samples"]} if "samples" in c
                          else c["vendor_body"] for c in checks if c["agrees"] is not None}}
    return block


def record_audit(part_number: str) -> dict:
    """Audit one part against its cached vendor body and store the outcome in its record file. Returns the audit."""
    record = catalog.load_part(part_number)
    pn = record["part_number"]
    step = record["mechanical"].get("step") or {}
    block = measure_record(record)
    path = catalog.record_path(pn)
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    text = _with_audit(raw.decode("utf-8").replace("\r\n", "\n"), block)
    written = yaml.safe_load(text)
    before = {**record, "mechanical": {**record["mechanical"], "step": {k: v for k, v in step.items() if k != "audit"}}}
    after_step = dict(written["mechanical"]["step"])
    if after_step.pop("audit", None) != block or {**written, "mechanical": {**written["mechanical"], "step": after_step}} != before:
        raise catalog.CatalogError(f"could not place the audit in {path.name} without changing the record; add it by hand "
                                   f"under mechanical.step:\n{yaml.safe_dump({'audit': block}, sort_keys=False)}")
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    catalog._records.cache_clear()
    return part_audit(pn)


def part_audit(part_number: str, meshes: bool = False) -> dict:
    """Everything needed to judge one record: its fields, its sources and the vendor body."""
    record = catalog.load_part(part_number)
    mech = record["mechanical"]
    step = mech.get("step") or {}
    path = vendor.step_path(record)
    out = {
        "part_number": record["part_number"], "vendor": record["vendor"], "kind": record["kind"],
        "description": record["description"],
        "source": _plain({k: (str(v) if k == "checked" else v) for k, v in record["source"].items()}),
        "fields": _plain({**{f"optical.{k}": v for k, v in record.get("optical", {}).items()},
                          **{f"mechanical.{k}": v for k, v in mech.items() if k != "step"},
                          **{f"nominal.{k}": v for k, v in record.get("nominal", {}).items()}}),
        "frame": CLAMP_FRAME if record["mechanical"].get("style") == "clamp" else FRAMES[record["kind"]],
        "step": {"url": step.get("url"), "cached": vendor.has_step(record), "file": str(path) if path else None,
                 "datum": {k: step[k] for k in ("origin", "x", "z") if k in step}},
        "used_in_assemblies": "vendor body" if record["kind"] not in catalog.OPTIC_KINDS or "axis_height" in mech
                              else "engine model (the traced geometry)",
        "checks": [], "status": "no vendor body",
    }
    if record["kind"] == "objective":
        out["used_in_assemblies"] = "ideal pupil with barrel placed from the parfocal shoulder"
    if record["source"].get("synthetic"):  # a generated part: the record is the part, there is nothing to hold it to
        out["status"], out["used_in_assemblies"] = "synthetic", "engine model (the record is the part)"
        out["hint"] = "A generated part (optomech.parts.generic): no vendor body exists. tests/parts/test_generic.py holds the generator."
        if meshes:
            _model_preview(record, out)
        return out
    if record["kind"] == catalog.FIBER_KIND:  # a mode, not a solid: nothing to hold to a vendor body
        out["status"], out["used_in_assemblies"] = "no body (fiber)", "none (the mode of a detector's face)"
        out["hint"] = ("A fibre has no solid in an assembly. Its numbers are held to the vendor's spec sheet "
                       "(source.url) and its MFD model to them by tests/physics/test_fibre_modes.py.")
        return out
    stored = recorded(record)
    if stored:
        out["recorded"] = stored
    if not vendor.has_body(record):
        pn = record["part_number"]
        if vendor.has_step(record) and not vendor.step_usable(record):
            out["hint"] = f"The cached file is not a whole STEP file. Run: optomech fetch {pn} --force"
        elif step.get("url") and not all(k in step for k in ("origin", "x", "z")):
            out["hint"] = ("The record has no part-frame datum (mechanical.step origin, x and z), so the vendor body "
                           "cannot be placed and the engine's own model is used. Fetching the file changes nothing.")
        elif step.get("url"):
            out["hint"] = f"Run: optomech fetch {pn} (or, with the file saved by hand: optomech fetch {pn} --from FILE)"
        else:
            out["hint"] = "The record names no STEP file."
        if stored and not stored["stale"]:  # checked before, on a file this machine does not have: the verdict holds
            out["status"] = f"{stored['status']} (recorded {stored['checked']})"
        elif stored:
            out["hint"] = (f"The record changed since its audit of {stored['checked']}, so that verdict no longer holds. "
                           f"{out['hint']}, then: optomech audit {pn} --record")
        if meshes:
            _model_preview(record, out)
        return out

    from ..mechanics import cad

    body = vendor.load_body(record)
    model = cad.model_body(record)
    out["checks"] = _plain(vendor.compare(record))
    out["status"] = verdict(out["checks"])
    if out["status"].startswith(NOT_MEASURED):
        out["hint"] = (f"Nothing of this record was measured on its vendor body: the audit has no rule for a "
                       f"{record['kind'].replace('_', ' ')}, or none of the fields it reads could be read off this body. "
                       "Check the body by eye against the engine model.")
    solids = body.solids()
    assert path is not None  # has_body
    out["step"].update(bytes=path.stat().st_size, solids=len(solids), sha256=vendor.file_sha256(path))
    if stored:
        out["step"]["matches_audited_file"] = out["step"]["sha256"] == stored.get("sha256")
        if not out["step"]["matches_audited_file"]:
            out["note"] = (f"The cached file is not the one audited on {stored['checked']} ({stored.get('bytes')} bytes then, "
                           f"{out['step']['bytes']} now): the vendor may have revised it. The checks above are against the "
                           f"cached file; to make it the audited one: optomech audit {record['part_number']} --record")
        elif stored["stale"] or stored["status"] != out["status"]:
            out["note"] = (f"The record changed since its audit of {stored['checked']}; store this one with: "
                           f"optomech audit {record['part_number']} --record")
    else:
        out["note"] = f"Not stored in the record yet: optomech audit {record['part_number']} --record"
    volumes = {"vendor_body_mm3": round(sum(s.volume for s in solids), 1), "engine_model_mm3": round(sum(s.volume for s in model.solids()), 1)}
    if record["kind"] != "breadboard":  # hundreds of holes make this intersection slow and it says little
        volumes["shared_mm3"] = round(cad._overlap(body, model)[0], 1)
    out["volumes"] = volumes
    if meshes:
        lo, hi = vendor._extent(body, main_only=False)
        tolerance = max(0.02, max(hi[i] - lo[i] for i in range(3)) / 3000)
        out["meshes"] = {"vendor": cad.vendor_mesh(record["part_number"]), "model": cad.mesh(model, tolerance)}  # vendor mesh comes from the cache
        out["extent"] = [list(lo), list(hi)]
    return out


def _model_preview(record: dict, out: dict) -> None:
    """The engine model alone, for the page, where there is no vendor body to set it against (a generated part, a
    vendor part whose file is not here). A fibre has no solid: nothing is drawn. Without the CAD kernel the page says
    so instead of drawing."""
    if record["kind"] == catalog.FIBER_KIND:
        return
    try:
        from ..mechanics import cad

        model = cad.model_body(record)
        box = model.bounding_box()
        lo, hi = tuple(box.min), tuple(box.max)
        out["meshes"] = {"model": cad.mesh(model, max(0.02, max(hi[i] - lo[i] for i in range(3)) / 3000))}
        out["extent"] = [list(lo), list(hi)]
    except ModuleNotFoundError as e:
        out["preview"] = f"{e}. Drawing the engine model needs the 'cad' extra."
    except catalog.CatalogError as e:
        out["preview"] = str(e)


def _summary(statuses: list[str]) -> dict:
    return {"parts": len(statuses), "agree": sum(s.startswith("agrees") for s in statuses),
            "differ": sum(s.startswith("differs") for s in statuses),
            "not_measured": sum(s.startswith(NOT_MEASURED) for s in statuses),
            "from_record": sum("(recorded" in s for s in statuses),
            "synthetic": sum(s == "synthetic" for s in statuses),
            "fiber": sum(s == "no body (fiber)" for s in statuses),
            "no_vendor_body": sum(s == "no vendor body" for s in statuses)}


def audit(part_numbers: list[str] | None = None, record: bool = False) -> dict:
    """`agree`, `differ` and `not_measured` count verdicts from a vendor body on this machine and stored ones alike;
    `from_record` is how many of them are stored verdicts (no body here)."""
    if record and not part_numbers:
        raise catalog.CatalogError("name the parts whose audit to store: optomech audit PART ... --record")
    one = record_audit if record else part_audit
    parts = [one(pn) for pn in (part_numbers or [r["part_number"] for r in catalog.list_parts()])]
    return {"parts": parts, "summary": _summary([p["status"] for p in parts])}


def listing() -> dict:
    """Every part with the verdict stored in its record, as the catalog page lists them, without loading a vendor
    body: `audit` measures each cached body, `part_audit` one. `status` is the stored verdict, `(recorded DATE)` added
    where this machine has no body; `stale: VERDICT (recorded DATE)` where the record changed since; `not recorded`
    where a body is here but no audit was stored; `no vendor body`, `synthetic` and `no body (fiber)` as in
    `part_audit`. The summary counts as `audit`'s does, `stale` and `not_recorded` apart."""
    parts = []
    for record in catalog.list_parts():
        if record["source"].get("synthetic"):
            status = "synthetic"
        elif record["kind"] == catalog.FIBER_KIND:
            status = "no body (fiber)"
        elif (stored := recorded(record)) is not None:
            here = vendor.has_body(record)
            status = f"{stored['status']}" + ("" if here else f" (recorded {stored['checked']})")
            if stored["stale"]:
                status = f"stale: {stored['status']} (recorded {stored['checked']})"
        else:
            status = "not recorded" if vendor.has_body(record) else "no vendor body"
        parts.append({"part_number": record["part_number"], "vendor": record["vendor"], "kind": record["kind"],
                      "description": record["description"], "status": status})
    statuses = [p["status"] for p in parts]
    return {"parts": parts, "summary": {**_summary(statuses), "stale": sum(s.startswith("stale") for s in statuses),
                                        "not_recorded": sum(s == "not recorded" for s in statuses)}}


def serve(port: int = 8766) -> None:
    cache: dict[str, bytes] = {}
    lock = threading.Lock()

    def cached(key: str, make) -> bytes:
        with lock:
            if key not in cache:
                try:
                    cache[key] = json.dumps(make()).encode()
                except (catalog.CatalogError, RuntimeError, OSError) as e:
                    return json.dumps({"error": str(e)}).encode()
                except ModuleNotFoundError as e:  # the CAD kernel is an extra: say so instead of ending the thread
                    return json.dumps({"error": f"{e}. The vendor body needs the 'cad' extra."}).encode()
            return cache[key]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, content_type: str):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            # The Host must be this server by a loopback name: a page elsewhere whose name resolves here is refused.
            if (self.headers.get("Host") or "") not in {f"{h}:{port}" for h in ("localhost", "127.0.0.1", "[::1]")}:
                self.send_error(403)
                return
            url = urlparse(self.path)
            if url.path == "/":
                self._send(_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/instrument.css":
                self._send(_PAGE.with_name("instrument.css").read_bytes(), "text/css; charset=utf-8")
            elif url.path == "/lighting.js":
                self._send(_PAGE.with_name("lighting.js").read_bytes(), "text/javascript; charset=utf-8")
            elif url.path in THREE_MODULES:
                self._send(THREE_MODULES[url.path].read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/api/parts":  # the stored verdicts: no vendor body is loaded for the list
                self._send(cached("*", listing), "application/json")
            elif url.path == "/api/part":  # one part measured on its vendor body now, with the meshes to draw
                pn = parse_qs(url.query).get("pn", [""])[0]
                self._send(cached(pn, lambda: part_audit(pn, meshes=True)), "application/json")
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"OptoMech catalog audit: http://localhost:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
