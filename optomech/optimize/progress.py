"""Search diagnostics from existing trials. No extra optical evaluations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Progress:
    """Keep an ordered, bounded sample of trials plus exact counters and the final check."""

    history: list[dict] = field(default_factory=list)
    accepted: int = 0
    rejected: int = 0
    stride: int = 1

    def record(self, value: float | None, rays: int, kind: str, feasible: bool | None = None) -> None:
        self.accepted += kind == "accepted"
        self.rejected += kind == "rejected"
        index = self.accepted + self.rejected
        if kind == "rejected" and index % self.stride:
            return
        if len(self.history) >= 512:
            self.history = self.history[::2]
            self.stride *= 2
        self.history.append({"trial": index, "rays": rays, "kind": kind, "feasible": feasible,
                             "value": value if value is not None and math.isfinite(value) else None})

    def report(self, strategy: str, value: float | None, rays: int, feasible: bool,
               *, valid: bool, converged: bool, model: dict | None = None) -> dict:
        self.record(value, rays, "verification", feasible)
        verification = "passed" if feasible else "limits_missed"
        return {"strategy": strategy, "accepted": self.accepted, "rejected": self.rejected,
                "sampled": self.stride > 1, "history": self.history, "model": model,
                "search_converged": converged, "verification": verification if valid else "invalid"}


def local_model(jacobian: np.ndarray, blocks, x, lo, hi) -> dict | None:
    """KKT residual for half the squared merit, in half-range coordinates."""
    if not jacobian.size:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        g = jacobian.T @ np.concatenate(blocks)
        blocked = ((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0))
        norm = float(np.max(np.abs(np.where(blocked, 0., g))))
        try:
            s = np.linalg.svd(jacobian, compute_uv=False)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(s).all() or not math.isfinite(norm):
            return None
        rank = int(np.sum(s > s[0] * max(jacobian.shape) * np.finfo(float).eps))
        columns = jacobian.shape[1]
        return {"rank": rank, "columns": columns, "condition": float(s[0] / s[-1]) if rank == columns else None,
                "projected_gradient_inf": norm}
