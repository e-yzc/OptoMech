"""Native geometric tolerancing of benches and sequential prescriptions."""

from __future__ import annotations

import json
from pathlib import Path

from ._native import native, workers
from .geometric import _material, _part


class ToleranceStudy:
    """Reuse the nominal bench, launch and detector reference between studies."""

    def __init__(self, text: str):
        self._study = native.prepare_tolerance(text, _part, _material)

    def sensitivity(self, *, compensate: bool = False) -> dict:
        """Trace each axis independently at minus and plus its specified scale."""
        return json.loads(self._study.run(0, 0, 0, True, workers(), compensate))

    def monte_carlo(self, samples: int, *, seed: int = 0, first: int = 0, details: bool = False,
                    compensate: bool = False) -> dict:
        """Evaluate paired assemblies starting at index first.

        With compensate=True, keep the as-built report and add verified alignment
        outcomes. The native search uses only the actuators declared in the study.
        """
        for name, value, low, high in (("samples", samples, 1, 10_000_000), ("seed", seed, 0, 2**64-1),
                                       ("first", first, 0, 2**32-1)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}")
        return json.loads(self._study.run(samples, seed, first, details, workers(), compensate))

    def _search(self, method: str, seed: int, compensate: bool) -> dict:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        return json.loads(self._study.search(method, seed, workers(), compensate))

    def worst_case(self, *, seed: int = 0, compensate: bool = False) -> dict:
        """Search bounded errors for a limiting assembly."""
        return self._search("worst_case", seed, compensate)

    def robust_design(self, *, seed: int = 0, compensate: bool = False) -> dict:
        """Select fixed offsets on a shared population, then validate independently."""
        return self._search("robust_design", seed, compensate)

    def allocate(self, *, seed: int = 0, compensate: bool = False) -> dict:
        """Optimize tolerance costs or yield using the declared allocation objective."""
        return self._search("allocation", seed, compensate)

    def replay(self, index: int, *, seed: int = 0, compensate: bool = False) -> dict:
        """Return a single Monte Carlo trial, identical to its entry in a detailed study."""
        return self.monte_carlo(1, seed=seed, first=index, details=True, compensate=compensate)["trials"][0]


def thermal(path: str | Path) -> dict:
    """Trace the nominal assembly in each declared thermal condition."""
    return json.loads(native.thermal(Path(path).read_text(encoding="utf-8-sig"), _part, _material))


def prepare_tolerance(path: str | Path) -> ToleranceStudy:
    """Read a native bench or sequential prescription with a tolerancing block."""
    return ToleranceStudy(Path(path).read_text(encoding="utf-8-sig"))


def tolerance_report(result: dict, format: str = "html") -> str:
    """Render native study results as self-contained HTML or a CSV table."""
    return native.tolerance_report(json.dumps(result, allow_nan=False, ensure_ascii=False), format)
