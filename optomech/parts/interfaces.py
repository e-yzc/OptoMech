"""Mechanical interfaces used in both explicit stacks and automatic selection."""

from __future__ import annotations

import re

# Catalog diameters describe nominal sizes. A measured bore is a different
# constraint: only allow the last micrometre of rounding, with a warning.
NOMINAL_MM = 0.1
ROUNDING_MM = 0.001
_EPS = 1e-9


def carrier_thread(record: dict) -> str | None:
    if thread := record["mechanical"].get("post_thread"):
        return str(thread)
    # A dual-size counterbore accepts a through screw, not a threaded stud.
    if "#8 (M4) counterbore" in record["description"]:
        return None
    match = re.search(r"\b(M[46])\b(?:\)|\s)*\s*(?:tap|counterbore|stud)", record["description"], re.I)
    return match[1].upper() if match else None


def post_thread(record: dict) -> str | None:
    if thread := record["mechanical"].get("stud_thread"):
        return str(thread)
    match = re.search(r"\b(M[46])\s+(?:stud|setscrew)", record["description"], re.I)
    return match[1].upper() if match else None


def attachment_thread(record: dict, field: str) -> str | None:
    # The original Thorlabs metric /M boards, bases and post holders all use M6 here.
    if thread := record["mechanical"].get(field):
        return str(thread)
    if record["vendor"] == "Thorlabs" and record["part_number"].endswith("/M"):
        return "M6"
    return None


def support_error(post: dict, holder: dict, base: dict | None, board: dict) -> str | None:
    p, h = post["mechanical"], holder["mechanical"]
    d = p["diameter"]
    if "post_diameter" in h and abs(h["post_diameter"] - d) > ROUNDING_MM + _EPS:
        return f"Holder takes {h['post_diameter']:g} mm posts, got {d:g} mm."
    if "bore_diameter" in h and not -ROUNDING_MM - _EPS <= h["bore_diameter"] - d <= 0.5 + _EPS:
        return f"Holder bore {h['bore_diameter']:g} mm does not fit a {d:g} mm post."
    top, bottom = attachment_thread(holder, "base_thread"), attachment_thread(board, "table_thread")
    if base is None:
        pairs = [("holder to table", top, bottom)]
    else:
        pairs = [("holder to base", top, attachment_thread(base, "holder_thread")),
                 ("base to table", attachment_thread(base, "table_thread"), bottom)]
    for joint, a, b in pairs:
        if a and b and a != b:
            return f"Incompatible {joint} threads ({a} and {b})."
    return None


def adapter_threads(record: dict) -> tuple[str | None, str | None]:
    match = re.search(r"internal (M[46])\b.*external (M[46])\b", record["description"], re.I)
    return (match[1].upper(), match[2].upper()) if match else (None, None)


def with_threads(record: dict) -> dict:
    """Give the native reader the same legacy thread information used in support selection."""
    kind = record["kind"]
    fields: dict[str, str | None] = {}
    if kind == "mount":
        fields["post_thread"] = carrier_thread(record)
    elif kind == "adapter":
        fields["internal_thread"], fields["external_thread"] = adapter_threads(record)
    elif kind == "post":
        fields["stud_thread"] = post_thread(record)
    elif kind == "post_holder":
        fields["base_thread"] = attachment_thread(record, "base_thread")
    elif kind in ("base", "breadboard"):
        fields["table_thread"] = attachment_thread(record, "table_thread")
        if kind == "base":
            fields["holder_thread"] = attachment_thread(record, "holder_thread")
    extra = {k: v for k, v in fields.items() if v}
    return dict(record, mechanical={**record["mechanical"], **extra})
