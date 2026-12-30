"""Verification suite: the engine checked against closed forms and independent open-source references.

Run it with the references installed:

    uv run --with optiland==0.6.3 pytest tests/verification -q

Set OPTOMECH_VERIFY_REPORT=path.json to also write every compared number (engine, reference, tolerance)
to a file, so the comparisons can be read without rerunning the suite.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

_ROWS: list[dict] = []


@pytest.fixture
def record(request):
    """record(quantity, engine, reference, tol, reference_from=...) checks |engine - reference| <= tol and logs it."""

    def check(quantity: str, engine, reference, tol: float, reference_from: str = "closed form"):
        e, r = _flat(engine), _flat(reference)
        err = max(abs(a - b) for a, b in zip(e, r)) if e else 0.0
        _ROWS.append({"test": request.node.nodeid.split("::", 1)[-1], "file": Path(request.node.fspath).name,
                      "quantity": quantity, "engine": e, "reference": r, "error": err, "tolerance": tol,
                      "reference_from": reference_from, "ok": bool(err <= tol and len(e) == len(r))})
        assert len(e) == len(r), f"{quantity}: engine gives {len(e)} numbers, reference {len(r)}"
        assert err <= tol, f"{quantity}: engine {e} vs {reference_from} {r}, error {err:.3g} > {tol:.3g}"

    return check




def _flat(v) -> list[float]:
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [x for item in v for x in _flat(item)]
    return [float(v)]


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("OPTOMECH_VERIFY_REPORT")
    if path and _ROWS:
        Path(path).write_text(json.dumps(_ROWS, indent=1))
