"""A malformed value anywhere in a scene (a string, a bool, NaN, infinity, a huge number, a list of the wrong shape)
is a SceneError that names the entry and the key, never a TypeError, ValueError or OverflowError from deeper in."""

import copy

import pytest
from physics_bench import CHIEF_ONLY

from optomech import SceneError, scene_from_dict

BASE = {"sources": [CHIEF_ONLY],
        "elements": [{"name": "M", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4}]}


def _set(data, path, value):
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


@pytest.mark.parametrize(("path", "value", "match"), [
    (("sources", 0, "position"), [float("nan"), 0, 0], "source 'src'.*'position'"),
    (("sources", 0, "position"), [0, True, 0], "source 'src'.*'position'"),
    (("sources", 0, "position"), [0, 0], "source 'src'.*'position'"),
    (("sources", 0, "position"), [[0], 0, 0], "source 'src'.*'position'"),
    (("sources", 0, "type"), {"a": 1}, "source 'src'.*'type'"),
    (("elements", 0, "yaw_deg"), "abc", "element 'M'.*'yaw_deg'"),
    (("elements", 0, "yaw_deg"), float("inf"), "element 'M'.*'yaw_deg'"),
    (("elements", 0, "diameter"), 1e308, "element 'M'.*'diameter'"),
    (("elements", 0, "type"), [1], "element 'M'.*'type'"),
    (("elements", 0, "name"), [1], "'name' must be text"),
    (("elements", 0, "mount"), {"post": [1], "post_holder": "PH50/M"}, "element 'M'.*'mount'.*part number"),
    (("sources",), -1, "'sources' must be a list"),
    (("table",), {"part": "MB4560/M", "corner": [None, 0]}, "table: 'corner'"),
])
def test_a_malformed_value_is_a_scene_error_naming_where(path, value, match):
    data = copy.deepcopy(BASE)
    _set(data, path, value)
    with pytest.raises(SceneError, match=match):
        scene_from_dict(data)
