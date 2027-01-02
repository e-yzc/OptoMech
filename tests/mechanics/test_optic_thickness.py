"""An inline flat optic's `thickness`: its fit in a mount's bore, its seat in a front-loaded mount, its collision box,
its drawn body, and the note when it is not given (mechanics.optic_thickness is the one reading of it)."""

import pytest
from physics_bench import STACK, mounted_scene

from optomech import SceneError, mechanics

KM100 = {**STACK, "optic_mount": "KM100"}


def inline_mirror(**kw):
    return {"name": "M1", "type": "mirror", "diameter": 25.4, "position": [100, 0, 75], "yaw_deg": 180,
            "mount": KM100, **kw}


def _notes(scene):
    return [d for d in mechanics.build(scene)["diagnostics"] if "not checked" in d]


def test_an_inline_mirror_with_its_thickness_is_checked_and_seated():
    """KM100 holds optics up to 7 mm in a 7 mm seat, its post 16 mm behind the front face: a 4 mm mirror sits 3 mm
    deep, so the post is 13 mm behind its face; its collision box and drawn body are 4 mm deep."""
    from optomech.view.bench.payload import _span

    scene = mounted_scene([inline_mirror(thickness=4.0)])
    built = mechanics.build(scene)
    assert not [d for d in built["diagnostics"] if "not checked" in d]
    assert built["assemblies"]["M1"]["post_position_mm"] == pytest.approx([113.0, 0.0])
    el = scene.elements[0]
    assert mechanics.optic_thickness(el) == 4.0
    assert mechanics.optic_envelope(el).size[0] == pytest.approx(4.0)
    assert _span(el) == (-4.0, 0.0)
    # 6 mm, as ME1-G01 or the catalog's BB1-E02: seated 1 mm deep, the post 15 mm behind the face
    six = mechanics.build(mounted_scene([inline_mirror(thickness=6.0)]))
    assert six["assemblies"]["M1"]["post_position_mm"] == pytest.approx([115.0, 0.0])


def test_an_inline_mirror_too_thick_for_its_mount_is_refused():
    with pytest.raises(SceneError, match="'M1' does not fit KM100, which takes optics up to 7 mm thick: it is 8 mm thick"):
        mounted_scene([inline_mirror(thickness=8.0)])


def test_an_inline_mirror_without_its_thickness_is_noted_with_what_to_give():
    scene = mounted_scene([inline_mirror()])
    msg = _notes(scene)
    assert len(msg) == 1 and "KM100 takes optics up to 7 mm thick" in msg[0], msg
    assert "give 'M1' a 'thickness'" in msg[0] and "at most 7 mm" in msg[0], msg
    # without one, the defaults stand: a 6 mm box, the face at the mount's front
    el = scene.elements[0]
    assert mechanics.optic_thickness(el) is None and mechanics.optic_thickness(el, 6.0) == 6.0
    assert mechanics.optic_envelope(el).size[0] == pytest.approx(6.0)
    assert mechanics.build(scene)["assemblies"]["M1"]["post_position_mm"] == pytest.approx([116.0, 0.0])


def test_every_flat_optic_held_by_its_thickness_gets_the_note():
    """An inline filter or polarizer in LMR1/M (7.1 mm) is held by its whole thickness, as a mirror: without one its
    fit is not checked, and the note says so; with one it is checked."""
    flt = {"name": "F", "type": "filter", "diameter": 25.4, "transmittance": 0.5, "position": [50, 0, 75],
           "axis": [1, 0, 0], "mount": STACK}
    pol = {"name": "P", "type": "polarizer", "diameter": 25.4, "transmission_axis_deg": 0, "position": [50, 0, 75],
           "axis": [1, 0, 0],
           "mount": STACK}
    for spec in (flt, pol):
        msg = _notes(mounted_scene([spec]))
        assert len(msg) == 1 and "LMR1/M takes optics up to 7.1 mm thick" in msg[0], msg
        assert f"give '{spec['name']}' a 'thickness'" in msg[0], msg
        assert not _notes(mounted_scene([{**spec, "thickness": 2.0}]))
    with pytest.raises(SceneError, match="'F' does not fit LMR1/M"):
        mounted_scene([{**flt, "thickness": 9.0}])


def test_the_cad_body_of_an_inline_mirror_takes_its_thickness():
    pytest.importorskip("build123d")
    import math

    from optomech.mechanics.cad import optic_solid

    el = mounted_scene([inline_mirror(thickness=4.0)]).elements[0]
    assert optic_solid(el).volume == pytest.approx(math.pi * 12.7 ** 2 * 4.0, rel=1e-6)
