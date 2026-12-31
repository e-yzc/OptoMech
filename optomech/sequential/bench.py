"""Shared parsing and bench conversion for centred prescriptions."""

import json
from typing import TYPE_CHECKING

from .._native import native
from ..scene.values import SceneError
from .model import Prescription

if TYPE_CHECKING:
    from .exchange import System


def unpack(data: dict):
    """Normalize radii, clearances and bench coordinates with the CLI's C++ parser."""
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise SceneError("sequential prescription must be a mapping with named keys")
    if not isinstance(data.get("lenses"), list) or not isinstance(data.get("wavelengths_nm"), list):
        raise SceneError("lenses and wavelengths_nm must be nonempty lists")
    try:
        return native.prescription(json.dumps(data, ensure_ascii=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise SceneError(str(exc)) from None


def to_bench(spec: "Prescription | System") -> dict:
    """Place air-spaced singlets along +x with the first vertex at zero and equal power per wavelength."""
    from .design import prescription_data

    if not isinstance(spec, Prescription):
        raise SceneError("bench export requires an air-spaced singlet prescription")
    # Give each caller a fresh mapping. Material lookup and scene validation
    # still run against the current catalog when the bench is prepared.
    return json.loads(spec._bench_json or unpack(prescription_data(spec))[-1])
