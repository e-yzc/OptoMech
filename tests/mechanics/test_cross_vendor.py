"""Nominal mechanical compatibility does not certify a physical fit."""

import pytest
import yaml

from optomech import SceneError, mechanics, scene_from_dict
from optomech.mechanics.selection import installed_scene, suggest_mounts
from optomech.parts import catalog
from optomech.parts.interfaces import support_error
from optomech.view.bench.editing import change_mounts

TABLE = {"part": "MB4560/M", "corner": [-12.5, -12.5]}
STACK = {"optic_mount": "13-787", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}


def bench(part="32-477", *, table=TABLE, mount=None, z=75):
    element = {"name": "L", "position": [75, 50, z], "axis": [1, 0, 0]}
    if isinstance(part, dict):
        element.update(part)
    else:
        element["part"] = part
    if mount is not None:
        element["mount"] = mount
    data = {"sources": [{"name": "s", "type": "collimated", "position": [0, 50, z], "axis": [1, 0, 0],
                         "diameter": 2, "rays": 5, "wavelength_nm": 532}], "elements": [element]}
    if table:
        data["table"] = table
    return data


@pytest.mark.parametrize("part", ["32-477", "LA1509-A"])
def test_mixed_stack_locks_preview_and_edit(part):
    data = bench(part)
    scene = scene_from_dict(data)
    plan = suggest_mounts(scene, locks={"L": STACK})
    item, = plan["items"]
    assert item["mount"] == STACK and item["assembly"]["reachable"]
    assert any("to 22 mm" in w for w in item["warnings"])
    assert any("mixed hardware" in w for w in item["warnings"])
    assert not mechanics.primitive_collisions(installed_scene(scene, plan))["collisions"]
    text = change_mounts(yaml.safe_dump(data), {"items": [{"name": "L", "mount": STACK}]})
    assert scene_from_dict(yaml.safe_load(text)).elements[0].mount == STACK


def test_edmund_automatic_board_and_thorlabs_optic():
    scene = scene_from_dict(bench("LA1540", table=None))
    result = suggest_mounts(scene, vendor="Edmund Optics", locks={"L": {"optic_mount": "13-789"}})
    assert catalog.load_part(result["table"]["part"])["vendor"] == "Edmund Optics"
    assert result["items"][0]["mount"]["optic_mount"] == "13-789"


@pytest.mark.parametrize("diameter", [24.999, 25.0, 25.2, 25.4, 25.401])
def test_continuous_range_and_one_micrometre_rounding(diameter):
    scene_from_dict(bench({"type": "mirror", "diameter": diameter, "thickness": 4}, mount=STACK))


@pytest.mark.parametrize("diameter", [24.998, 25.402, 25.8])
def test_explicit_limits_win_over_nominal_size_tolerance(diameter):
    with pytest.raises(SceneError, match="holds"):
        scene_from_dict(bench({"type": "mirror", "diameter": diameter, "thickness": 4}, mount=STACK))


def test_minimum_contact_thickness():
    with pytest.raises(SceneError, match="at least 1.9"):
        scene_from_dict(bench("38-290-INK", mount=dict(STACK, optic_mount="34-720")))
    with pytest.raises(SceneError, match="at least 2.8"):
        scene_from_dict(bench({"type": "mirror", "diameter": 25.4, "thickness": 2.7},
                              mount=dict(STACK, optic_mount="13-590")))


def test_post_rounding_is_a_warning_not_an_installation_guarantee(monkeypatch):
    holder = catalog.load_part("PH30/M")
    post = catalog.load_part("TR30/M")
    board = catalog.load_part(TABLE["part"])
    monkeypatch.setitem(holder["mechanical"], "bore_diameter", 12.699)
    assert support_error(post, holder, None, board) is None
    result = suggest_mounts(scene_from_dict(bench()), locks={"L": STACK})
    assert any("no positive nominal" in w for w in result["items"][0]["warnings"])
    monkeypatch.setitem(holder["mechanical"], "bore_diameter", 12.698)
    assert support_error(post, holder, None, board)
    with pytest.raises(SceneError, match="bore"):
        scene_from_dict(bench(mount=STACK))


@pytest.mark.parametrize("stack", [dict(STACK, post="58-960"), dict(STACK, post_holder="58-978"),
                                   dict(STACK, base="53-355"), dict(STACK, base="53-355", post_holder="58-978")])
def test_known_thread_mismatches_fail_for_installation_and_suggestions(stack):
    with pytest.raises(SceneError, match="thread"):
        scene_from_dict(bench(mount=stack))
    assert suggest_mounts(scene_from_dict(bench()), locks={"L": stack})["items"][0]["mount"] is None


def test_imperial_table_and_pivot_with_metric_top_stud():
    stack = dict(STACK, post="58-952", post_holder="58-978", base="53-355")
    board = {"part": "56-933", "corner": [-12.7, -12.7]}
    scene = scene_from_dict(bench(mount=stack, table=board, z=100))
    item, = suggest_mounts(scene, ["L"], locks={"L": stack})["items"]
    assert item["mount"] == stack and item["assembly"]["reachable"]


def test_through_hole_and_threaded_adapter_are_distinct():
    from optomech.parts.interfaces import carrier_thread

    ks = catalog.load_part("KS1")
    assert "#8 (M4) counterbores" in ks["description"]
    assert carrier_thread(ks) is None
    with pytest.raises(SceneError, match="adapter threads"):
        scene_from_dict(bench(mount=dict(STACK, post="58-960", adapter="AE4M6M")))


def test_mixed_support_height_alternatives_keep_the_original_threads():
    scene = scene_from_dict(bench(mount=dict(STACK, post="58-950"), z=110))
    alternatives = mechanics.build(scene)["stacks"]["L"]["alternatives"]
    assert alternatives
    for pair in alternatives:
        holder, post = pair.split(" with ")
        assert holder.startswith("PH")
        assert catalog.load_part(post)["mechanical"]["stud_thread"] == "M4"


def test_unquoted_stock_numbers_in_native_trace(tmp_path):
    from optomech import geometric_trace

    stack = dict(STACK, post="58-952", post_holder="58-978", base="53-355")
    board = {"part": "56-933", "corner": [-12.7, -12.7]}
    text = yaml.safe_dump(bench(mount=stack, table=board, z=100))
    assert "part: 32-477" in text
    path = tmp_path / "edmund.yaml"
    path.write_text(text)
    assert geometric_trace(path)["mechanics"]["assemblies"]["L"]["reachable"]
