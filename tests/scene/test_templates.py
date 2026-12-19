"""The setup templates (examples/templates/): each scene loads and traces and uses one vendor's parts."""

from pathlib import Path

import pytest
import yaml

from optomech.engine.trace import trace
from optomech.parts.catalog import is_synthetic
from optomech.scene import load_scene

TEMPLATES = Path(__file__).parents[2] / "examples" / "templates"
SCENES = sorted(TEMPLATES.glob("*.yaml"))


def _parts(node) -> set[str]:
    """Every catalog part number a scene names: elements, mounts, table and mount defaults."""
    if isinstance(node, dict):
        found = set()
        for key, value in node.items():
            if isinstance(value, str) and (key == "part" or key in ("post", "post_holder", "base", "optic_mount",
                                                                     "adapter", "fiber")):
                found.add(value)
            else:
                found |= _parts(value)
        return found
    if isinstance(node, list):
        return set().union(*map(_parts, node)) if node else set()
    return set()


@pytest.mark.parametrize("path", SCENES, ids=lambda p: p.stem)
def test_template_traces(path):
    result = trace(load_scene(path), record_segments=False)
    assert any(len(hits["ray"]) for hits in result.detector_hits.values()), f"no light reaches a detector in {path.name}"


@pytest.mark.parametrize("path", SCENES, ids=lambda p: p.stem)
def test_template_one_vendor(path):
    parts = _parts(yaml.safe_load(path.read_text(encoding="utf-8")))
    kinds = {is_synthetic(p) for p in parts}
    assert len(kinds) <= 1, f"{path.name} mixes real and generated parts: {sorted(parts)}"
