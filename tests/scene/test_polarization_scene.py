"""Polarization in the scene format: source polarization, the
polarizer, waveplate, Faraday rotator and polarizing beamsplitter, Scene.polarized, the generated parts and their
mounts, and everything that walks elements (mechanics, parts list, CAD, viewer). The tracing of these is the
engine's (kernels.py) and is tested in tests/physics/polarization/test_polarization_closed_form.py."""

import cmath
import math

import pytest

from optomech import load_scene, mechanics, scene_from_dict
from optomech.mechanics import cad
from optomech.parts import catalog, generic
from optomech.scene import POLARIZING_KINDS, SceneError, pbs_shares

H = 75.0
EXAMPLES = ("examples/polarization.yaml", "examples/isolator.yaml")


def build(elements=(), source=None, wavelength_nm=633.0, table=False):
    src = {"name": "laser", "type": "collimated", "position": [-60, 0, H], "axis": [1, 0, 0], "diameter": 2,
           "wavelength_nm": wavelength_nm, **(source or {})}
    data = {"sources": [src], "elements": list(elements)}
    if table:
        data["table"] = {"part": "GT-4560", "corner": [-150, -225]}
    return scene_from_dict(data)


_AXIS_KEY = {"polarizer": "transmission_axis_deg", "waveplate": "fast_axis_deg"}


def el(type_, **kw):
    """A bare element; a polarizer or waveplate gets its required axis (0) unless the test gives or drops it."""
    axis = {_AXIS_KEY[type_]: 0} if type_ in _AXIS_KEY else {}
    return {"name": "X", "type": type_, "position": [50, 0, H], "axis": [1, 0, 0], **axis, **kw}


def refused(match, elements=(), source=None):
    with pytest.raises(SceneError, match=match) as e:
        build(elements, source)
    return str(e.value)


# ---------------------------------------------------------------- sources


def test_a_source_without_polarization_is_unpolarized_and_turns_nothing_on():
    scene = build()
    assert scene.sources[0].polarization is None and not scene.sources[0].polarization_given
    assert not scene.polarized
    assert not load_scene("examples/beam_expander.yaml").polarized  # the scenes of today trace as they did


def test_naming_unpolarized_turns_polarization_on():
    scene = build(source={"polarization": "unpolarized"})
    assert scene.sources[0].polarization is None and scene.polarized


@pytest.mark.parametrize("deg, jones", [(0, (1, 0)), (90, (0, 1)), (-90, (0, -1)), (180, (-1, 0)),
                                        (30, (math.cos(math.pi / 6), 0.5))])
def test_linear_polarization_is_a_real_unit_vector_from_local_x_toward_y(deg, jones):
    ex, ey = build(source={"polarization": {"linear_deg": deg}}).sources[0].polarization
    assert (ex, ey) == pytest.approx(jones, abs=1e-15)
    if deg % 90 == 0:
        assert (ex, ey) == jones  # exact at quarter turns
    assert ex.imag == ey.imag == 0


def test_circular_polarization_turns_clockwise_facing_the_light_when_right():
    # E(t) = Re(J exp(-i omega t)): right circular starts along x and turns toward -y, clockwise as seen facing the
    # oncoming light (looking along -z at the x, y plane: x to the right, y up).
    r = 1 / math.sqrt(2)
    right = build(source={"polarization": {"circular": "right"}}).sources[0].polarization
    left = build(source={"polarization": {"circular": "left"}}).sources[0].polarization
    assert right == pytest.approx((r, -1j * r)) and left == pytest.approx((r, 1j * r))
    quarter = [(J * cmath.exp(-1j * math.pi / 2)).real for J in right]  # a quarter period on
    assert quarter == pytest.approx([0.0, -r])


def test_a_jones_vector_is_read_as_complex_text_or_numbers_and_normalized():
    assert build(source={"polarization": {"jones": ["0.6", "0.8j"]}}).sources[0].polarization == \
        pytest.approx((0.6, 0.8j))
    ex, ey = build(source={"polarization": {"jones": [3, "4 j"]}}).sources[0].polarization
    assert (ex, ey) == pytest.approx((0.6, 0.8j)) and abs(ex) ** 2 + abs(ey) ** 2 == pytest.approx(1, abs=1e-15)
    ex, ey = build(source={"polarization": {"jones": ["1+1j", "1-1j"]}}).sources[0].polarization
    assert (ex, ey) == pytest.approx(((1 + 1j) / 2, (1 - 1j) / 2))  # the phase is kept, only the length changes


@pytest.mark.parametrize("value, match", [
    ("polarized", "must be one of unpolarized"), ({"linear_deg": "x"}, "'linear_deg' is the angle"),
    ({"circular": "clockwise"}, "'circular' is right"), ({"jones": [0, 0]}, "not zero"),
    ({"jones": [1, 2, 3]}, "two complex numbers"), ({"jones": ["a", 1]}, "two complex numbers"),
    ({"jones": [True, 0]}, "two complex numbers"), ({"linear_deg": 0, "circular": "right"}, "must be one of"),
    ({"elliptic": 1}, "must be one of")])
def test_a_bad_source_polarization_says_what_to_write(value, match):
    msg = refused(match, source={"polarization": value})
    assert msg.startswith("source 'laser': 'polarization'")


# ---------------------------------------------------------------- elements


def test_a_polarizer_is_an_ideal_plane_with_its_defaults():
    scene = build([el("polarizer", diameter=25.4)])
    s = scene.elements[0].surfaces[0]
    assert (s.kind, s.pol_axis_deg, s.extinction_ratio, s.transmittance, s.reflectance) == \
        ("polarizer", 0.0, math.inf, 1.0, 0.0)
    assert scene.polarized and s.kind in POLARIZING_KINDS
    s = build([el("polarizer", diameter=25.4, transmission_axis_deg=30, extinction_ratio=1000, transmittance=0.8,
                  clear_aperture=20)]).elements[0].surfaces[0]
    assert (s.pol_axis_deg, s.extinction_ratio, s.transmittance, s.aperture_radius, s.stop_radius) == \
        (30.0, 1000.0, 0.8, 10.0, 12.7)
    s = build([el("polarizer", size=[20, 10], extinction_ratio=".inf",
                  transmittance={"edge_nm": 500, "below": 0.1, "above": 0.9})]).elements[0].surfaces[0]
    assert s.extinction_ratio == math.inf and s.aperture.shape == "rectangle"
    assert s.transmittance.n_eff is None  # a polarizer's curve does not move with the angle of incidence


def test_a_waveplate_takes_its_retardance_in_words_or_waves_and_the_scene_wavelength():
    s = build([el("waveplate", diameter=25.4, retardance="half")], wavelength_nm=780).elements[0].surfaces[0]
    assert (s.kind, s.retardance_waves, s.waveplate_order, s.design_wavelength_nm, s.pol_axis_deg) == \
        ("waveplate", 0.5, 0, 780.0, 0.0)
    assert (s.reflectance, s.transmittance) == (0.0, 1.0)
    s = build([el("waveplate", diameter=25.4, retardance="quarter", fast_axis_deg=45, design_wavelength_nm=633,
                  order=3)], wavelength_nm=650).elements[0].surfaces[0]
    assert (s.retardance_waves, s.waveplate_order, s.design_wavelength_nm, s.pol_axis_deg) == (0.25, 3, 633.0, 45.0)
    assert build([el("waveplate", diameter=25.4, retardance=0.125)]).elements[0].surfaces[0].retardance_waves == 0.125


def test_a_waveplate_in_a_scene_of_two_wavelengths_must_give_its_design_wavelength():
    plate = el("waveplate", diameter=25.4, retardance="half")
    second = {"name": "red", "type": "collimated", "position": [-60, 5, H], "axis": [1, 0, 0], "diameter": 2,
              "wavelength_nm": 780.0}

    def scene(*sources, **kw):
        src = {"name": "laser", "type": "collimated", "position": [-60, 0, H], "axis": [1, 0, 0], "diameter": 2,
               "wavelength_nm": 633.0}
        return scene_from_dict({"sources": [src, *sources], "elements": [{**plate, **kw}]})

    with pytest.raises(SceneError, match=r"element 'X': give 'design_wavelength_nm'.*2 wavelengths \(633, 780 nm\)"):
        scene(second)
    assert scene(second, design_wavelength_nm=700).elements[0].surfaces[0].design_wavelength_nm == 700.0
    # two sources of one wavelength leave no choice to make
    assert scene({**second, "wavelength_nm": 633.0}).elements[0].surfaces[0].design_wavelength_nm == 633.0


def test_a_faraday_rotator_turns_by_its_rotation_and_is_centred_on_its_housing():
    scene = build([el("faraday_rotator", diameter=25.4, clear_aperture=5, rotation_deg=45, transmittance=0.9)])
    s = scene.elements[0].surfaces[0]
    assert (s.kind, s.rotation_deg, s.transmittance, s.aperture_radius, s.stop_radius) == \
        ("faraday", 45.0, 0.9, 2.5, 12.7)
    assert scene.polarized
    box = mechanics.optic_envelope(scene.elements[0])
    assert box.center[0] == pytest.approx(50.0) and box.size[0] == pytest.approx(2.0)  # 2 mm without a part


def test_a_polarizing_beamsplitter_is_lossless_by_its_extinction_ratios():
    scene = build([el("beamsplitter", diameter=18, cube_side=12.7, polarizing=True, reflected_extinction_ratio=100)])
    s = scene.elements[0].surfaces[0]
    assert (s.kind, s.extinction_ratio, s.reflected_extinction_ratio) == ("pbs", 1000.0, 100.0)
    ts, tp, rs, rp = pbs_shares(1000, 100)
    assert tp / ts == pytest.approx(1000) and rs / rp == pytest.approx(100)
    assert ts + rs == pytest.approx(1) and tp + rp == pytest.approx(1)
    assert (s.reflectance, s.transmittance) == pytest.approx(((rs + rp) / 2, (ts + tp) / 2))  # unpolarized shares
    assert scene.polarized and s.aperture.shape == "rectangle"
    assert pbs_shares(math.inf, math.inf) == (0.0, 1.0, 1.0, 0.0)
    assert pbs_shares(math.inf, 50) == pytest.approx((0.0, 0.98, 1.0, 0.02))
    assert pbs_shares(1000, math.inf) == pytest.approx((0.001, 1.0, 0.999, 0.0))
    plain = build([el("beamsplitter", diameter=18, polarizing=False)])
    assert plain.elements[0].surfaces[0].kind == "split" and not plain.polarized


@pytest.mark.parametrize("spec, match", [
    (el("polarizer", diameter=25.4, extinction_ratio=1), r"'extinction_ratio' is Tmax / Tmin.*above 1"),
    (el("polarizer", diameter=25.4, extinction_ratio="big"), "'extinction_ratio'.*or .inf"),
    (el("polarizer", diameter=25.4, transmittance=0), "'transmittance' is the share of the light polarized"),
    (el("polarizer", diameter=25.4, transmittance=1.2), "'transmittance' must be between 0 and 1"),
    (el("polarizer", diameter=25.4, transmission_axis_deg=".inf"), "'transmission_axis_deg' must be a number"),
    (el("polarizer", diameter=25.4, transmission_axis_deg=math.inf), "'transmission_axis_deg' is an angle"),
    (el("polarizer", diameter=25.4, reflectance=0.1), r"unknown key\(s\) \['reflectance'\]"),
    (el("polarizer"), "give exactly one of 'diameter'"),
    (el("waveplate", diameter=25.4), r"missing required key\(s\) \['retardance'\]"),
    (el("waveplate", diameter=25.4, retardance="full"), "'retardance' is 'quarter', 'half' or"),
    (el("waveplate", diameter=25.4, retardance=-0.5), "'retardance' is 'quarter', 'half' or"),
    (el("waveplate", diameter=25.4, retardance="half", order=-1), "'order' is the waveplate's order"),
    (el("waveplate", diameter=25.4, retardance="half", order=1.5), "'order' is the waveplate's order"),
    (el("waveplate", diameter=25.4, retardance="half", design_wavelength_nm=0), "'design_wavelength_nm' must be"),
    (el("faraday_rotator", diameter=25.4), r"missing required key\(s\) \['rotation_deg'\]"),
    (el("faraday_rotator", diameter=25.4, rotation_deg=45, transmittance=0), "'transmittance' is the share of the light"),
    (el("faraday_rotator", size=[10, 10], rotation_deg=45), r"unknown key\(s\) \['size'\]"),
    (el("beamsplitter", diameter=18, polarizing="yes"), "'polarizing' is true"),
    (el("beamsplitter", diameter=18, polarizing=True, reflectance=0.5), "give its 'extinction_ratio'"),
    (el("beamsplitter", diameter=18, polarizing=True, extinction_ratio=0.5), "'extinction_ratio' is Tp / Ts"),
    (el("beamsplitter", diameter=18, polarizing=True, reflected_extinction_ratio=1), "'reflected_extinction_ratio' is Rs"),
    (el("beamsplitter", diameter=18, extinction_ratio=1000), "add 'polarizing: true'"),
])
def test_a_bad_polarization_element_names_itself_and_what_to_change(spec, match):
    assert refused(match, [spec]).startswith("element 'X': ")


def test_a_polarizer_transmittance_table_must_cover_the_source():
    msg = refused("covers 400-500 nm only", [el("polarizer", diameter=25.4,
                                                transmittance={"wavelengths_nm": [400, 500], "values": [0.8, 0.8]})])
    assert "element 'X'" in msg and "633 nm" in msg


# ---------------------------------------------------------------- generated parts


POLARIZATION_PARTS = [r for r in catalog.list_parts(vendor="Generic")
                      if r["kind"] in ("polarizer", "waveplate", "faraday_rotator")
                      or (r.get("optical") or {}).get("polarizing")]
MOUNT = {"polarizer": "GRM-25", "waveplate": "GRM-25", "faraday_rotator": "GHC-25"}
FIRST = [r for r in POLARIZATION_PARTS if r in generic.first_series()]  # the parts of the generator's first series


def stack(mount):
    from test_generic import stack as cheapest

    return cheapest(mount)


def mount_of(record):
    side, m = record["mechanical"].get("cube_side"), record["mechanical"]
    if side:
        return f"GCM-{int(side)}"
    if record["kind"] != "faraday_rotator" and m["thickness"] > 6:  # a polarizer in a long housing (Glan-Taylor)
        return "GHC-25"
    if m["diameter"] != 25.4 and record["kind"] != "faraday_rotator":  # the small rotation mount, or a 50.8 mm ring
        return "GRM-12" if m["diameter"] < 20 else "GLM-50"
    return MOUNT[record["kind"]]


def test_each_band_has_its_polarization_parts():
    for r in POLARIZATION_PARTS:
        assert r["vendor"] == "Generic" and r["source"]["synthetic"] and catalog.price_usd(r["part_number"]) > 0
    by_kind = lambda kind: [r for r in FIRST if r["kind"] == kind]  # the first series, by band
    assert len(by_kind("polarizer")) == len(by_kind("faraday_rotator")) == len(generic._BANDS)
    assert len(by_kind("waveplate")) == 2 * len(generic._BANDS)
    assert sorted(r["mechanical"]["cube_side"] for r in by_kind("beamsplitter")) == [12.7, 12.7, 25.4, 25.4]
    for r in by_kind("waveplate"):
        o = r["optical"]
        assert o["order"] == 0 and o["retardance"] in ("half", "quarter")
        assert any(b[0] <= o["design_wavelength_nm"] <= b[1] for b in generic._BANDS.values())
        assert o["wavelength_range_nm"][0] < o["design_wavelength_nm"] < o["wavelength_range_nm"][1]
    for r in by_kind("faraday_rotator"):
        assert r["optical"]["rotation_deg"] == 45.0 and r["optical"]["clear_aperture"] < r["mechanical"]["diameter"]
        lo, hi = r["optical"]["wavelength_range_nm"]
        assert lo < r["nominal"]["wavelength_nm"] < hi
    # another seed draws other design wavelengths on the same hardware
    other = [r for r in generic.records(generic.SEED + 1) if r["kind"] == "waveplate"]
    assert {r["optical"]["design_wavelength_nm"] for r in other} != \
        {r["optical"]["design_wavelength_nm"] for r in by_kind("waveplate")}


def test_every_generated_polarization_part_stands_in_its_mount_at_any_usual_height():
    for record in POLARIZATION_PARTS:
        big = record["mechanical"]["diameter"] > 40  # a 50.8 mm ring mount starts at 73 mm
        for z in (75.0 if big else 65.0, 150.0):
            _stands_in_its_mount(record, z)


def _stands_in_its_mount(record, z):
    from test_generic import stack as cheapest

    lo, hi = record["optical"]["wavelength_range_nm"]
    spec = {"name": "X", "part": record["part_number"], "position": [50, 0, z],
            "mount": cheapest(mount_of(record), z)}
    spec.update({"yaw_deg": 45} if record["kind"] == "beamsplitter" else {"axis": [1, 0, 0]})
    spec.update({_AXIS_KEY[record["kind"]]: 0} if record["kind"] in _AXIS_KEY else {})
    scene = scene_from_dict({"table": {"part": "GT-4560", "corner": [-150, -225]},
                             "sources": [{"name": "s", "type": "collimated", "position": [-60, 0, z], "axis": [1, 0, 0],
                                          "diameter": 2, "wavelength_nm": (lo + hi) / 2}],
                             "elements": [spec]})
    assert scene.polarized
    built = mechanics.build(scene)
    assert built["assemblies"]["X"]["reachable"] and not built["diagnostics"], record["part_number"]
    assert mechanics.primitive_collisions(scene)["collisions"] == [], record["part_number"]
    t = record["mechanical"].get("thickness")
    if t is not None:  # the mount holds it (refused at build otherwise)
        m = catalog.load_part(mount_of(record))["mechanical"]
        assert mechanics.held_thickness(scene.elements[0], m)[0] == t <= m["max_optic_thickness"]


def test_a_part_takes_its_angle_from_the_scene_and_nothing_else():
    s = build([{"name": "X", "part": "GPOL25-V", "position": [50, 0, H], "axis": [1, 0, 0],
                "transmission_axis_deg": 45}]).elements[0].surfaces[0]
    assert (s.pol_axis_deg, s.extinction_ratio, s.transmittance) == (45.0, 800.0, 0.78)
    w = catalog.list_parts("waveplate", "Generic")[0]
    s = build([{"name": "X", "part": w["part_number"], "position": [50, 0, H], "axis": [1, 0, 0],
                "fast_axis_deg": 22.5}], wavelength_nm=900).elements[0].surfaces[0]
    assert (s.pol_axis_deg, s.design_wavelength_nm) == (22.5, w["optical"]["design_wavelength_nm"])  # not the source's
    for extra in ({"extinction_ratio": 10}, {"fast_axis_deg": 10}):
        refused("come from part 'GPOL25-V' and cannot be overridden",
                [{"name": "X", "part": "GPOL25-V", "position": [50, 0, H], "axis": [1, 0, 0],
                  "transmission_axis_deg": 0, **extra}])
    refused("part 'GPOL25-V' is a polarizer, not a 'waveplate'",
            [{"name": "X", "part": "GPOL25-V", "type": "waveplate", "position": [50, 0, H], "axis": [1, 0, 0],
              "transmission_axis_deg": 0}])
    refused("give 'transmission_axis_deg'", [{"name": "X", "part": "GPOL25-V", "position": [50, 0, H],
                                              "axis": [1, 0, 0]}])


def test_a_rotator_does_not_fit_a_lens_ring_and_a_large_cube_not_the_small_platform():
    rotator = next(r["part_number"] for r in POLARIZATION_PARTS if r["kind"] == "faraday_rotator")
    with pytest.raises(SceneError, match="'X' does not fit GLM-25, which takes optics up to 10 mm thick: it is 34 mm"):
        build([{"name": "X", "part": rotator, "position": [50, 0, H], "axis": [1, 0, 0], "mount": stack("GLM-25")}],
              table=True)
    with pytest.raises(SceneError, match="GCM-12 holds 12.7 mm optics, but 'X' is 25.4 mm"):
        build([{"name": "X", "part": "GPBS25-V", "position": [50, 0, H], "yaw_deg": 45, "mount": stack("GCM-12")}],
              table=True)


def test_the_rotation_mount_says_it_rotates_and_reaches_every_usual_height():
    m = catalog.load_part("GRM-25")["mechanical"]
    assert m["rotates"] is True and "adjust_range_deg" not in m
    assert catalog.price_usd("GRM-25") > 3 * catalog.price_usd("GLM-25")  # a rotation stage costs
    from test_generic import stack as cheapest

    for mount in ("GRM-25", "GRM-12", "GHC-25", "GCM-12"):
        for z in (65.0, 75.0, 100.0, 125.0, 150.0):
            cheapest(mount, z)


# ---------------------------------------------------------------- the examples and what walks elements


@pytest.mark.parametrize("path", EXAMPLES)
def test_an_example_builds_mounts_and_lists_its_parts(path):
    scene = load_scene(path)
    assert scene.polarized and all(e.part for e in scene.elements if e.type != "detector")
    built = mechanics.build(scene)
    assert built["diagnostics"] == [] and all(a["reachable"] for a in built["assemblies"].values())
    assert mechanics.primitive_collisions(scene)["collisions"] == []
    parts = mechanics.parts_list(scene)
    kinds = [i["kind"] for i in parts["items"]]
    assert kinds == sorted(kinds, key=["breadboard", "lens", "mirror", "beamsplitter", "filter", "grating", "polarizer",
                                       "waveplate", "faraday_rotator", "detector", "block", "mount", "adapter", "post",
                                       "post_holder", "base"].index)
    assert parts["not_orderable"] == [i["part_number"] for i in parts["items"]] and parts["unpriced"] == []
    names = {i["part_number"]: i["quantity"] for i in parts["items"]}
    if "isolator" in path:
        assert names["GPOL25-N"] == 2 and names["GRM-25"] == 2 and names["GHC-25"] == 1
        assert {s.extinction_ratio for s in scene.surfaces if s.kind == "polarizer"} == {20000.0}
        assert [s.pol_axis_deg for s in scene.surfaces if s.kind == "polarizer"] == [0.0, 45.0]
        rotator = next(s for s in scene.surfaces if s.kind == "faraday")
        assert rotator.rotation_deg == 45.0
    else:
        hwp = next(s for s in scene.surfaces if s.kind == "waveplate")
        assert (hwp.retardance_waves, hwp.pol_axis_deg, hwp.design_wavelength_nm) == (0.5, 15.0, 537.0)
        assert scene.sources[0].polarization == (1, 0)
        assert any(s.kind == "pbs" for s in scene.surfaces)


@pytest.mark.parametrize("path", EXAMPLES)
def test_an_example_has_a_cad_body_per_part_and_no_collisions(path):
    pytest.importorskip("build123d")
    scene = load_scene(path)
    assert cad.scene_collisions(scene, use_vendor=False)["collisions"] == []
    for e in scene.elements:
        if e.type in ("polarizer", "waveplate", "faraday_rotator"):
            t = catalog.load_part(e.part)["mechanical"]["thickness"]
            volume = cad.optic_solid(e).volume
            assert volume == pytest.approx(math.pi * e.outer_radius ** 2 * t, rel=1e-6)
            assert cad.optic_solid(e).center().X == pytest.approx(e.position[0] + (0 if e.type == "faraday_rotator" else t / 2),
                                                                  abs=1e-6)


def test_the_viewer_draws_each_new_element():
    from optomech.view import server as viewer

    scene = load_scene("examples/isolator.yaml")
    for e in scene.elements:
        if e.type in ("polarizer", "faraday_rotator"):
            assert viewer._depth(e) > 0 and viewer._profile(e)


def test_a_polarization_target_is_taken_wherever_the_scene_traces_polarization():
    """An s and p coating turns polarization on with no polarized source: the optimizer's check follows the tracer."""
    import yaml

    data = yaml.safe_load(open("examples/sp_mirror.yaml", encoding="utf-8"))
    del data["sources"][0]["polarization"]
    data["optimize"] = {"variables": [{"of": "IC", "vary": "yaw_deg", "range": 2}],
                        "targets": [{"at": "transmitted", "measure": "dop", "target": 1.0}]}
    scene = scene_from_dict(data)
    assert scene.polarized and scene.optimize.targets[0].measure == "dop"
    data["elements"][0] = {"name": "IC", "type": "mirror", "position": [0, 0, 75], "yaw_deg": 136, "diameter": 25.4}
    with pytest.raises(SceneError, match="does not trace"):
        scene_from_dict(data)
