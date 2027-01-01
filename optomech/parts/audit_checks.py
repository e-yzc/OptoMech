"""Interpret stored vendor audits and compare recorded dimensions."""

from __future__ import annotations

import hashlib
import json
import math

from . import catalog, vendor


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
