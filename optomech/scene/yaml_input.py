"""Read public YAML inputs with a single definition of a duplicate key."""

from __future__ import annotations

from collections.abc import Hashable

import yaml

_MERGE = object()


class _UniqueLoader(yaml.SafeLoader):
    """Check each explicit mapping before SafeLoader flattens its merges.

    A local key may override an inherited one. A merge sequence retains YAML's precedence,
    but two explicit keys (including two merge keys) in one mapping are an error.
    """

    def __init__(self, stream: str):
        super().__init__(stream)
        self._keys: dict[yaml.MappingNode, dict[object, str]] = {}

    def compose_node(self, parent, index):
        # An alias resolves to the original node, so take its position before composing it.
        mark = self.peek_event().start_mark
        node = super().compose_node(parent, index)
        if node.end_mark is None:
            raise yaml.YAMLError(f"recursive YAML alias at line {mark.line + 1}")
        # PyYAML passes index=None for a mapping key and the key node for its value.
        if isinstance(parent, yaml.MappingNode) and index is None and isinstance(node, yaml.ScalarNode):
            if node.tag == "tag:yaml.org,2002:merge":
                key = _MERGE
            elif node.tag == "tag:yaml.org,2002:value":
                key = node.value  # SafeLoader treats a bare '=' as text during merge expansion
            else:
                key = self.construct_object(node)  # compare resolved values, including e.g. 1 and 01
            seen = self._keys.setdefault(parent, {})
            here = f"line {mark.line + 1}, column {mark.column + 1}"
            if not isinstance(key, Hashable):
                raise yaml.YAMLError(f"unhashable mapping key at {here}")
            if key in seen:
                name = "<<" if key is _MERGE else key
                raise yaml.YAMLError(f"duplicate key {name!r} at {here} (first defined at {seen[key]})")
            seen[key] = here
        return node


def load_yaml(text: str):
    """Like safe_load, reporting duplicate keys with both source locations."""
    try:
        return yaml.load(text, Loader=_UniqueLoader)
    except (ValueError, OverflowError, RecursionError) as exc:
        # SafeLoader can raise these directly for a malformed scalar or deeply nested input.
        raise yaml.YAMLError(str(exc)) from None
