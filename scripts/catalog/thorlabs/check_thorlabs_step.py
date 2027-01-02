"""Rebuild the Thorlabs dimension report using only the locally cached, reviewed revisions."""

import csv
import sys

from optomech.parts import audit, catalog, vendor

HEADER = ["Part", "Kind", "Evidence", "Outcome", "Compared fields", "Unchecked fields", "Record digest", "STEP SHA-256"]


def check(record):
    number = record["part_number"]
    step = record["mechanical"].get("step")
    digest = ""
    if step:
        path = vendor.step_path(record)
        if not vendor.step_usable(record) or vendor.file_sha256(path) != step["audit"]["sha256"]:
            raise ValueError(f"{number}: missing, incomplete or changed vendor file")
        digest = step["audit"]["sha256"]
        if vendor.has_body(record):
            evidence = "STEP measurement"
            try:
                block = audit.measure_record(record)
            finally:
                vendor._load.cache_clear()
            record = dict(record, mechanical=dict(record["mechanical"], step=dict(step, audit=block)))
        else:
            evidence = "Excluded from CAD"
    else:
        evidence = "No solid model" if record["kind"] == "fiber" else "Prescription only"
    if "cell" in record["mechanical"]:
        evidence = "Mounted assembly (see mounted-lenses.csv)"
    result = audit._dimensions(record, .05)
    compared = sorted(c["field"] for c in result["checks"])
    return [number, record["kind"], evidence, result["status"], " | ".join(compared),
            " | ".join(result["unchecked_fields"]), vendor.record_digest(record), digest]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for part in catalog.list_parts(vendor="Thorlabs"):
        writer.writerow(check(part))
        sys.stdout.flush()
