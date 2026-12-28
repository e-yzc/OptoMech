"""Field reporting modes shared by commands, Python, MCP and the viewer."""

from collections.abc import Callable
from copy import deepcopy

from ..scene import SceneError

FIELD_QUALITIES = ("full", "fast", "progressive")
Preview = Callable[[dict], None]


def check_field_quality(value: str) -> str:
    if value not in FIELD_QUALITIES:
        raise SceneError("field_quality must be full, fast or progressive")
    return value


class FieldReport:
    """Stage only the beam fits. The trace, power, coupling and CAD checks run once."""

    def __init__(self, quality: str, on_preview: Preview | None):
        self.quality = check_field_quality(quality)
        self.on_preview = on_preview
        self.pending: list[tuple[dict, Callable[[], dict]]] = []

    def moments(self, target: dict, fit: Callable[[], dict]) -> None:
        if self.quality == "full" or (self.quality == "progressive" and self.on_preview is None):
            target.update(fit())
            return
        target["deferred_moments"] = True
        if self.quality == "progressive":
            self.pending.append((target, fit))

    def finish(self, report: dict) -> dict:
        if self.quality == "fast":
            report.update(field_quality="fast", provisional=True)
        elif self.quality == "progressive" and self.on_preview is not None:
            # Neither filling the queued measurements nor a client editing its preview
            # should change what the other sees.
            self.on_preview(dict(deepcopy(report), field_quality="fast", provisional=True))
            for target, fit in self.pending:
                # Keep the key order of a full report, including any fibre or
                # interference entries that follow the beam fit.
                keys = list(target)
                following = {k: target.pop(k) for k in keys[keys.index("deferred_moments") + 1:]}
                del target["deferred_moments"]
                target.update(fit())
                target.update(following)
        return report
