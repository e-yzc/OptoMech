"""Native geometric tolerancing of a fixed installation."""

from __future__ import annotations

import json
from pathlib import Path

from ._native import native, workers
from .geometric import _material, _part


class ToleranceStudy:
    """Reuse the nominal bench, launch and detector reference between studies."""

    def __init__(self, text: str):
        self._study = native.prepare_tolerance(text, _part, _material)

    def sensitivity(self) -> dict:
        """Trace each axis independently at minus and plus its specified scale."""
        return json.loads(self._study.run(0, 0, 0, True, workers()))

    def monte_carlo(self, samples: int, *, seed: int = 0, first: int = 0, details: bool = False) -> dict:
        """Evaluate independent assemblies starting at index first, optionally retaining each measurement."""
        for name, value, low, high in (("samples", samples, 1, 10_000_000), ("seed", seed, 0, 2**64-1),
                                       ("first", first, 0, 2**32-1)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}")
        return json.loads(self._study.run(samples, seed, first, details, workers()))

    def replay(self, index: int, *, seed: int = 0) -> dict:
        """Return a single Monte Carlo trial, identical to its entry in a detailed study."""
        return self.monte_carlo(1, seed=seed, first=index, details=True)["trials"][0]


def prepare_tolerance(path: str | Path) -> ToleranceStudy:
    """Read a native geometric bench with a tolerancing block."""
    return ToleranceStudy(Path(path).read_text(encoding="utf-8-sig"))
