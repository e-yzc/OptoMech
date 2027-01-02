"""Keep the verified batch traceable to the recorded vendor measurements without accessing the network."""

import csv
from pathlib import Path

from optomech.parts import audit, catalog


def test_edmund_evidence_matches_stored_audits():
    path = Path(__file__).parents[2] / "docs/catalog/reports" / "edmund-audit.csv"
    with path.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows and len({r["Part"] for r in rows}) == len(rows)
    checks = audit.audit_catalog_dimensions([row["Part"] for row in rows])
    for row, part in zip(rows, checks["parts"], strict=True):
        assert part["vendor"] == "Edmund Optics"
        assert part["status"] == row["STEP result"] == "agrees", part["part_number"]
        assert part["recorded"]["sha256"] == row["STEP SHA-256"]
        assert part["source_url"] == row["Drawing"] and part["step_url"] == row["STEP"]
        assert len(part["checks"]) == int(row["Check count"])
        assert row["Source notes"] == catalog.load_part(part["part_number"])["source"]["note"]
