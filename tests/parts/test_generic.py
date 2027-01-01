"""The generated vendor (optomech.parts.generic, optomech/parts/catalog/generic): the committed records are the generator's, every part
can be built into a bench, the optics do what their cards say, and nothing treats a generated part as a vendor's."""

import math

import numpy as np
import pytest

from optomech import mechanics, scene_from_dict, summarize, trace
from optomech.mechanics import _height_range
from optomech.parts import catalog, generic
from optomech.parts.catalog import HOLE_KEYS

GENERIC = catalog.list_parts(vendor="Generic")
LENSES = [r for r in GENERIC if r["kind"] == "lens"]
ROUND = [r for r in LENSES if "size" not in r["optical"]]
CYLINDERS = [r for r in LENSES if "cylinder_deg" in r["optical"]]
CAMERAS = [r for r in GENERIC if r["kind"] == "detector" and "tap_offset" in r["mechanical"]]
H = 75.0


def stack(optic_mount: str, z: float = H, optic_height: float | None = None) -> dict:
    """The cheapest generic post and holder that reach beam height z under this mount (a clamp holder: under an
    optic of that height, which sets how high its arms hold the axis)."""
    base = catalog.load_part("GB-60")
    mount = catalog.load_part(optic_mount)["mechanical"]
    axis_height = mount["base_height"] + optic_height / 2 if mount.get("style") == "clamp" else mount["axis_height"]
    if mount.get("style") == "platform" and optic_height is not None:  # a prism on its table: by its own height
        axis_height = mount["height"] + optic_height / 2
    reach = [(catalog.price_usd(h["part_number"]) + catalog.price_usd(p["part_number"]), h["part_number"], p["part_number"])
             for h in catalog.list_parts("post_holder", "Generic") for p in catalog.list_parts("post", "Generic")
             if (lambda lo, hi: lo + 0.1 <= z <= hi - 0.1)(*_height_range(0.0, base["mechanical"]["thickness"], h["mechanical"],
                                                                         p["mechanical"], axis_height))]
    assert reach, f"no generic post and holder reach {z} mm under {optic_mount}"
    _, holder, post = min(reach)
    return {"optic_mount": optic_mount, "post": post, "post_holder": holder, "base": "GB-60"}


def mount_for(record: dict) -> str:
    if "cube_side" in record["mechanical"]:
        return f"GCM-{int(record['mechanical']['cube_side'])}"
    return ("GKM-" if record["kind"] in ("mirror", "grating") else "GLM-") + str(int(record["mechanical"]["diameter"]))


def faces(optical: dict) -> list[float]:
    """A lens's radii, face by face (a singlet's r1 and r2, a cemented lens's `radii`)."""
    return list(optical.get("radii") or (optical["r1"], optical["r2"]))


def bench(elements, wavelength_nm=633.0, diameter=4.0, rays=200):
    src = {"name": "laser", "type": "collimated", "position": [-60, 0, H], "axis": [1, 0, 0], "diameter": diameter,
           "wavelength_nm": wavelength_nm, "rays": rays}
    return scene_from_dict({"table": {"part": "GT-4560", "corner": [-112.5, -137.5]}, "sources": [src], "elements": elements})


# ---------------------------------------------------------------- the generator


def test_every_generated_lens_is_buildable_and_fits_its_mount():
    stacks = {d: stack(f"GLM-{int(d)}") for d in (12.7, 25.4, 50.8)}
    for lens in ROUND:
        o, m, pn = lens["optical"], lens["mechanical"], lens["part_number"]
        r = faces(o)
        assert min(abs(v) for v in r) >= generic.MIN_RADIUS_PER_DIAMETER * m["diameter"] - 1e-9, pn
        assert m["edge_thickness"] >= (1.5 if r[0] > 0 or r[-1] < 0 else 2.0) - 0.005, pn
        assert o["clear_aperture"] == pytest.approx(0.9 * m["diameter"], abs=0.006), pn
        if "radii" in o:  # each glass of a doublet buildable on its own: the crown's edge, the flint thicker at its rim
            sag = lambda c: generic._sag(abs(c), m["diameter"] / 2) * (1 if c > 0 else -1)  # noqa: B023
            assert o["thicknesses"][0] - sag(r[0]) + sag(r[1]) >= generic.EDGE[m["diameter"]] - 0.005, pn
            assert o["thicknesses"][1] - sag(r[1]) + sag(r[2]) >= o["thicknesses"][1] - 0.005, pn
        scene = bench([{"name": "L", "part": pn, "position": [50, 0, H], "axis": [1, 0, 0],
                        "mount": stacks[m["diameter"]]}], wavelength_nm=lens["nominal"]["wavelength_nm"])  # refused if it does not fit
        assert scene.elements[0].edge is not None, pn


def test_an_achromat_brings_two_colours_to_one_focus_and_focuses_tighter_than_a_singlet():
    # closed form (paraxial): the back focal length is the same at the two colours its coating names; traced, a
    # collimated beam over 0.8 of its clear aperture meets in a smaller spot than at a plano-convex lens of the same
    # focal length and glass of the crown would give.
    doublets = [r for r in LENSES if "radii" in r["optical"]]
    assert {r["mechanical"]["diameter"] for r in doublets} == {12.7, 25.4, 50.8}
    for r in doublets:
        o = r["optical"]
        short, long_ = generic.ACHROMAT_COLOURS[r["part_number"][-1]]
        bfl = [generic.focal_lengths(o["radii"], o["thicknesses"], [generic.index(g, w) for g in o["materials"]])[1]
               for w in (short, long_)]
        assert bfl[0] == pytest.approx(bfl[1], abs=2e-3 * r["nominal"]["efl"]), r["part_number"]
    record = next(r for r in doublets if r["part_number"].startswith("GAC25-") and r["part_number"].endswith("-A"))
    o, nominal = record["optical"], record["nominal"]

    def spot(optics, focus):
        src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
               "diameter": 0.8 * o["clear_aperture"], "wavelength_nm": nominal["wavelength_nm"], "rays": 400}
        det = {"name": "det", "type": "detector", "position": [focus, 0, 0], "axis": [1, 0, 0], "diameter": 20}
        scene = scene_from_dict({"sources": [src], "elements": [{"name": "L", "position": [50, 0, 0], "axis": [1, 0, 0],
                                                                **optics}, det]})
        return summarize(scene, trace(scene))["detectors"]["det"]["rms_radius_mm"]

    t = sum(o["thicknesses"])
    n = generic.index(o["materials"][0], nominal["wavelength_nm"])
    singlet = {"type": "lens", "r1": round(nominal["efl"] * (n - 1), 2), "r2": math.inf, "thickness": 4.0,
               "diameter": 25.4, "material": o["materials"][0]}
    assert spot({"part": record["part_number"]}, 50 + t / 2 + nominal["bfl"]) < 0.25 * spot(singlet, 50 + 2 + nominal["efl"] - 4.0 / n)


def test_every_generated_cylinder_is_buildable_and_stands_in_the_clamp_holder():
    """Edge, radius and outline as a round lens of that size; held by GCH-25 by its top and bottom edges, with its
    curve standing up, its axis at the height asked for, and nothing to report."""
    for lens in CYLINDERS:
        o, m, pn = lens["optical"], lens["mechanical"], lens["part_number"]
        width, height = o["size"]
        assert abs(o["r1"]) >= generic.MIN_RADIUS_PER_DIAMETER * width and m["edge_thickness"] >= generic.EDGE[width] - 0.005, pn
        scene = bench([{"name": "L", "part": pn, "position": [50, 0, H], "axis": [1, 0, 0],
                        "mount": stack("GCH-25", optic_height=width)}], wavelength_nm=lens["nominal"]["wavelength_nm"])
        built = mechanics.build(scene)
        assert built["assemblies"]["L"]["reachable"] and not built["diagnostics"], pn
        arms = [s for s in built["shapes"] if s.role == "mount"]
        assert {s.piece for s in arms} == {"bottom arm", "top arm", "rods"}
        bottom = next(s for s in arms if s.piece == "bottom arm")
        assert bottom.center[2] + bottom.size[2] / 2 == pytest.approx(H - width / 2), pn  # the lens rests on it


def test_every_asphere_has_no_spherical_aberration_at_its_design_wavelength():
    for lens in [r for r in LENSES if r["part_number"].startswith("GAS")]:
        _asphere_is_exact(lens)


def _asphere_is_exact(lens):
    # closed form: a plane wave inside glass of index n leaves a hyperboloid of conic -n^2 as a perfect spherical
    # wave centred R / (n - 1) beyond its vertex. A sphere of the same radius does not come close.
    o, nominal = lens["optical"], lens["nominal"]
    n = generic.index(o["material"], nominal["wavelength_nm"])
    assert o["conic2"] == pytest.approx(-n * n, abs=1e-6) and nominal["bfl"] == pytest.approx(-o["r2"] / (n - 1), abs=1e-3)

    def spot(optics):
        full = 0.85 * o["clear_aperture"]
        focus = 50 + o["thickness"] / 2 + nominal["bfl"]
        src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": full,
               "wavelength_nm": nominal["wavelength_nm"], "rays": 500}
        det = {"name": "det", "type": "detector", "position": [focus, 0, 0], "axis": [1, 0, 0], "diameter": 20}
        scene = scene_from_dict({"sources": [src], "elements": [{"name": "L", "position": [50, 0, 0], "axis": [1, 0, 0], **optics}, det]})
        return summarize(scene, trace(scene))["detectors"]["det"]

    exact = spot({"part": lens["part_number"]})
    coated = (1 - o["ar_reflectance"]) ** 2  # both faces coated, inside the band
    assert exact["power"] == pytest.approx(coated) and exact["rms_radius_mm"] < 2e-4, lens["part_number"]
    sphere = spot({"type": "lens", "r1": math.inf, "r2": o["r2"], "thickness": o["thickness"], "diameter": lens["mechanical"]["diameter"],
                   "material": o["material"]})
    assert sphere["rms_radius_mm"] > 100 * max(exact["rms_radius_mm"], 1e-5), lens["part_number"]


def test_every_mount_reaches_the_usual_beam_heights():
    for mount in catalog.list_parts("mount", "Generic"):
        clamp = mount["mechanical"].get("style") == "clamp"
        big = mount["mechanical"].get("optic_diameter", 0) > 40  # a 50.8 mm optic's mount starts higher (GKM-50: 72)
        for z in ((75.0,) if big else (65.0, 75.0)) + (100.0, 125.0, 150.0):
            for h in ((12.7, 25.4) if clamp else (None,)):  # a clamp holder: under the smallest and largest cylinder
                stack(mount["part_number"], z, h)
    holds = {m["mechanical"]["optic_diameter"] for m in catalog.list_parts("mount", "Generic") if "style" not in m["mechanical"]}
    assert {r["mechanical"]["diameter"] for r in GENERIC if r["kind"] in ("lens", "mirror") and "size" not in r.get("optical", {})} <= holds


def test_a_bench_of_generated_parts_traces_and_has_nothing_to_report():
    scene = bench([
        {"name": "L1", "part": "GPC25-051", "position": [50, 0, H], "axis": [1, 0, 0], "mount": stack("GLM-25")},
        {"name": "L2", "part": "GPX25-204", "position": [200, 0, H], "axis": [1, 0, 0], "flip": True, "mount": stack("GLM-25")},
        {"name": "M1", "part": "GM25-DV", "position": [300, 0, H], "yaw_deg": 135, "mount": stack("GKM-25")},
        {"name": "BS", "part": "GBC25-50V", "position": [300, 100, H], "yaw_deg": 45, "mount": stack("GCM-25")},
        {"name": "det", "type": "detector", "position": [300, 200, H], "axis": [0, 1, 0], "diameter": 20}])
    report = summarize(scene, trace(scene), collisions="primitives")
    assert report["diagnostics"] == []
    # the four bare N-BK7 faces of L1 and L2 near normal incidence (a 4 mm beam), the mirror, then the cube
    n = generic.index("N-BK7", 633.0)
    bare = (1 - ((n - 1) / (n + 1)) ** 2) ** 4
    assert report["detectors"]["det"]["power"] == pytest.approx(bare * 0.995 * 0.48, abs=1e-5)


def test_every_generated_prism_stands_on_the_prism_table_and_turns_the_beam_as_its_card_says():
    """On GPT-25 at the beam height with nothing to report about its stack; used as its note says, the beam leaves
    turned by its `nominal` deviation (an equilateral prism at minimum deviation, a wedge square to its front, an
    anamorphic prism along its axis, a right-angle prism into a leg) or, through a dove prism, mirrored across the
    axis."""
    for prism in [r for r in GENERIC if r["kind"] == "prism"]:
        _prism_turns_the_beam(prism)


def _prism_turns_the_beam(prism):
    o, nominal = prism["optical"], prism["nominal"]
    pn, nm = prism["part_number"], nominal["wavelength_nm"]
    yaw, aim, turned = 0.0, 0.0, None
    if pn.startswith("GEP"):
        yaw = math.radians(30 - nominal["incidence_deg"])
        a, b =(o["profile"][2][0] + o["profile"][0][0]) / 2, (o["profile"][2][1] + o["profile"][0][1]) / 2  # side 3
        aim, turned = a * math.sin(yaw) + b * math.cos(yaw), -nominal["min_deviation_deg"]
    elif pn.startswith(("GWD", "GRP")):
        turned = nominal["deviation_deg"]
    elif pn.startswith("GAP"):
        yaw = -math.radians(nominal["deviation_deg"])
        turned = -nominal["deviation_deg"]
    elements = [{"name": "P", "part": pn, "position": [50, 0, H], "yaw_deg": math.degrees(yaw),
                 "mount": stack("GPT-25", optic_height=o["height"])}]
    src = {"name": "laser", "type": "collimated", "position": [-60, aim, H], "axis": [1, 0, 0], "diameter": 2.0,
           "wavelength_nm": nm, "rays": 20}
    scene = scene_from_dict({"table": {"part": "GT-4560", "corner": [-112.5, -137.5]}, "sources": [src],
                             "elements": elements})
    built = mechanics.build(scene)
    assert built["assemblies"]["P"]["reachable"] and not built["diagnostics"], pn
    res = trace(scene)
    out = []
    for k in np.unique(res.seg_ray):
        last = np.nonzero(res.seg_ray == k)[0][-1]
        d = res.seg_end[last] - res.seg_start[last]
        start = res.seg_start[np.nonzero(res.seg_ray == k)[0][0]]
        out.append((start, res.seg_start[last], math.degrees(math.atan2(d[1], d[0]))))
    assert len(out) == 20, pn
    for start, end, angle in out:
        if turned is None:  # a dove prism: along the axis, mirrored across it
            assert angle == pytest.approx(0.0, abs=1e-9) and end[1] == pytest.approx(-start[1], abs=2e-3), pn
        else:
            assert angle == pytest.approx(turned, abs=1e-3), pn


def test_every_flat_optic_sits_in_its_mount():
    for part in [r for r in GENERIC if r["kind"] in ("mirror", "beamsplitter", "filter", "grating")]:
        order = {"order": 1} if part["kind"] == "grating" else {}  # a grating is used in an order the scene gives
        bench([{"name": "X", "part": part["part_number"], "position": [50, 0, H], "yaw_deg": 135, **order,
                "mount": stack(mount_for(part))}])


def test_every_axicon_sits_in_the_ring_mount_and_turns_the_light_by_its_cone():
    # beta = asin(n sin alpha) - alpha at the design wavelength, the angle its description states
    from optomech.parts import materials

    for part in [r for r in GENERIC if r["kind"] == "phase_plate" and "axicon" in r["optical"]["phase"]]:
        opt = part["optical"]
        scene = bench([{"name": "A", "part": part["part_number"], "position": [50, 0, H], "axis": [1, 0, 0],
                        "mount": stack(mount_for(part))}], wavelength_nm=opt["design_wavelength_nm"], diameter=10, rays=20)
        assert mechanics.primitive_collisions(scene)["collisions"] == []
        res = trace(scene)
        on = res.seg_bounce == 1
        d = res.seg_end[on] - res.seg_start[on]
        r = np.hypot(res.seg_start[on][:, 1], res.seg_start[on][:, 2] - H)
        alpha = math.radians(opt["phase"]["axicon"]["cone_deg"])
        n = float(materials.refractive_index("fused silica", opt["design_wavelength_nm"] / 1000))
        beta = math.asin(n * math.sin(alpha)) - alpha
        assert d[r > 0, 0] / np.linalg.norm(d[r > 0], axis=1) == pytest.approx(math.cos(beta), abs=1e-12)
        assert f"{math.degrees(beta):.3g} deg towards the axis" in part["description"]


# ---------------------------------------------------------------- prices


def test_prices_keep_the_trade_offs_of_a_real_catalog():
    price = catalog.price_usd
    assert all(price(r["part_number"]) for r in GENERIC)
    assert price("GPX25-057-B") == pytest.approx(1.45 * price("GPX25-057"), abs=0.011)  # a coating costs
    assert 7 < price("GAS25-051-B") / price("GPX25-051") < 10  # an asphere against the singlet of its focal length
    assert 2 < price("GKM-25") / price("GLM-25") < 3  # tilt adjustment costs
    assert price("GM25-AL") < price("GM25-AG") < price("GM25-DV")  # and so does reflectance
    assert price("GPX25Q-058") > 2.5 * price("GPX25-057")  # fused silica against N-BK7
    assert price("GP-100") > price("GP-25") and price("GH-80") > price("GH-25")
    assert 2 < price("GPX50-087") / price("GPX25-087") < 3  # a 50.8 mm lens against its 25.4 mm twin
    achromat = next(r for r in LENSES if r["part_number"].startswith("GAC25-") and r["part_number"].endswith("-A"))
    singlet = min((r for r in LENSES if r["part_number"].startswith("GPX25-") and r["part_number"].endswith("-A")),
                  key=lambda r: abs(r["nominal"]["efl"] - achromat["nominal"]["efl"]))
    assert 1.5 < price(achromat["part_number"]) / price(singlet["part_number"]) < 3.5  # an achromat costs more
    assert price("GM50-DV") > 2 * price("GM25-DV") and price("GPBL25-" + str(generic.laser_lines()[4])) > price("GPBS25-V")


# ---------------------------------------------------------------- never taken for a vendor's part


def test_a_generated_part_is_named_as_not_orderable_and_has_no_vendor_body(tmp_path, monkeypatch):
    from optomech.mechanics import cad
    from optomech.parts import audit, vendor

    monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path))
    scene = bench([{"name": "L", "part": "GPX25-099", "position": [50, 0, H], "axis": [1, 0, 0], "mount": stack("GLM-25")}])
    parts = mechanics.parts_list(scene)
    assert parts["not_orderable"] == [i["part_number"] for i in parts["items"]] and parts["unpriced"] == []
    assert parts["total_cost_usd"] == pytest.approx(sum(catalog.price_usd(p) for p in parts["not_orderable"]), abs=0.011)
    real = bench([{"name": "L", "part": "LA1509", "position": [50, 0, H], "axis": [1, 0, 0],
                   "mount": {"optic_mount": "LMR1/M", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}}])
    assert [i["part_number"] for i in mechanics.parts_list(real)["items"] if not i["orderable"]] == ["GT-4560"]

    checked = audit.audit(["GKM-25", "GPX25-099"])
    assert [p["status"] for p in checked["parts"]] == ["synthetic", "synthetic"] and checked["summary"]["synthetic"] == 2
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("nothing to download for a generated part"))
    assert vendor.fetch(["GKM-25"])[0]["status"].startswith("synthetic part")
    assert cad.missing_vendor_bodies(scene) == []  # its model is its body, so a vendor-body check has nothing to wait for
    assert cad.missing_vendor_bodies(real) == ["BA1S/M", "LMR1/M", "PH30/M", "TR30/M"]


def test_two_records_may_not_share_a_part_number(tmp_path, monkeypatch):
    import shutil

    target = tmp_path / "catalog"
    shutil.copytree(catalog.CATALOG_DIR / "generic", target / "generic")
    (target / "thorlabs").mkdir()
    shutil.copy(catalog.CATALOG_DIR / "thorlabs" / "TR30_M.yaml", target / "thorlabs")
    twin = (target / "generic" / "GP-40.yaml").read_text().replace("part_number: GP-40", "part_number: TR30/M")
    (target / "generic" / "GP-41.yaml").write_text(twin)
    monkeypatch.setattr(catalog, "CATALOG_DIR", target)
    catalog._records.cache_clear()
    try:
        with pytest.raises(catalog.CatalogError, match="'TR30/M' is already used by a Generic record|already used by a Thorlabs record"):
            catalog.list_parts()
    finally:
        monkeypatch.undo()
        catalog._records.cache_clear()


# ---------------------------------------------------------------- detectors and beam dumps


HOLED = [r for r in GENERIC if r["kind"] == "block" and set(HOLE_KEYS) & set(r["optical"])]


def test_every_photodiode_counts_its_sensitive_area_and_every_dump_absorbs_in_a_ring_mount():
    """A generated power sensor or beam dump stands in the ring mount of its housing on a generated stack with no
    collision; the sensor counts the light that lands inside its sensitive area (its clear aperture) and its housing
    stops the rest; the dump lets nothing past."""
    for part in [r for r in GENERIC if r["kind"] in ("detector", "block") and r not in HOLED and r not in CAMERAS]:
        pn, area = part["part_number"], part["optical"]["clear_aperture"]
        assert area < part["mechanical"]["diameter"], pn
        opening = catalog.load_part(mount_for(part))["mechanical"]["clear_aperture"]
        # a sensor: a beam wider than its area, inside the mount's opening; a dump: a beam inside its aperture
        beam = min(1.6 * area, 0.9 * opening) if part["kind"] == "detector" else 0.8 * area
        scene = bench([{"name": "D", "part": pn, "position": [50, 0, H], "axis": [1, 0, 0], "mount": stack(mount_for(part))},
                       {"name": "behind", "type": "detector", "position": [80, 0, H], "axis": [1, 0, 0], "diameter": 60}],
                      diameter=beam, rays=4000)
        assert mechanics.primitive_collisions(scene)["collisions"] == [], pn
        report = summarize(scene, trace(scene), collisions="primitives")
        assert report["detectors"]["behind"]["power"] == 0, pn  # nothing passes a detector or a dump, nor its housing
        if part["kind"] == "detector":
            assert report["detectors"]["D"]["power"] == pytest.approx((area / beam) ** 2, abs=0.01), pn
            assert report["elements"]["D"]["rays_stopped_by_housing"] > 0, pn
        else:
            assert report["elements"]["D"]["rays_hit"] == 4000 and "D" not in report["detectors"], pn


def test_every_pinhole_and_iris_stands_in_its_ring_mount_and_passes_its_hole():
    """A generated pinhole, fixed aperture or iris (open to the middle of its range) stands in its ring mount on a
    generated stack with no collision, and of a uniform beam wider than the hole passes (hole / beam)^2."""
    for part in HOLED:
        pn, opt = part["part_number"], part["optical"]
        hole = opt.get("hole_diameter") or sum(opt["hole_range"]) / 2
        beam = max(4.0, 2.0 * hole)
        el = {"name": "A", "part": pn, "position": [50, 0, H], "axis": [1, 0, 0], "mount": stack(mount_for(part))}
        if "hole_range" in opt:
            el["opening"] = hole
        scene = bench([el, {"name": "behind", "type": "detector", "position": [80, 0, H], "axis": [1, 0, 0],
                            "diameter": 60}], diameter=beam, rays=20000)
        assert mechanics.primitive_collisions(scene)["collisions"] == [], pn
        report = summarize(scene, trace(scene), collisions="primitives")
        assert report["detectors"]["behind"]["power"] == pytest.approx((hole / beam) ** 2, abs=0.004), pn
        assert report["elements"]["A"]["power_through_opening"] == pytest.approx(report["detectors"]["behind"]["power"]), pn


def test_every_camera_stands_on_a_post_without_an_optic_mount_and_counts_the_light_on_its_sensor():
    """A generated camera (a detector with its own tap) stands on a generated post and holder at the usual beam
    heights with nothing to report, and a beam inside its sensor lands on it whole."""
    assert len(CAMERAS) >= 3
    for cam in CAMERAS:
        pn, (w, h) = cam["part_number"], cam["optical"]["size"]
        for z in (65.0, H, 150.0):
            mount = {k: v for k, v in stack(pn, z).items() if k != "optic_mount"}
            scene = scene_from_dict({"table": {"part": "GT-4560", "corner": [-112.5, -137.5]}, "sources": [
                {"name": "laser", "type": "collimated", "position": [-60, 0, z], "axis": [1, 0, 0],
                 "diameter": 0.8 * min(w, h), "wavelength_nm": sum(cam["optical"]["wavelength_range_nm"]) / 2,
                 "rays": 400}], "elements": [{"name": "C", "part": pn, "position": [80, 0, z], "axis": [1, 0, 0],
                                              "mount": mount}]})
            built = mechanics.build(scene)
            assert built["assemblies"]["C"]["reachable"] and not built["diagnostics"], (pn, z)
            report = summarize(scene, trace(scene), collisions="primitives")
            assert report["diagnostics"] == [] and report["detectors"]["C"]["power"] == pytest.approx(1.0), (pn, z)


def test_every_vortex_plate_and_diffractive_lens_turns_the_light_as_its_phase_says():
    # closed form, for a ray at radius r from the axis at the design wavelength: a lens phase of focal length f turns
    # it towards the axis by sin(theta) = r / f; a vortex of charge l skews it about the axis by sin = l lambda / (2 pi r)
    plates = [r for r in GENERIC if r["kind"] == "phase_plate" and "axicon" not in r["optical"]["phase"]]
    assert {next(iter(r["optical"]["phase"])) for r in plates} == {"vortex", "lens"}
    for part in plates:
        opt, pn = part["optical"], part["part_number"]
        lam = opt["design_wavelength_nm"]
        scene = bench([{"name": "P", "part": pn, "position": [50, 0, H], "axis": [1, 0, 0],
                        "mount": stack(mount_for(part))}], wavelength_nm=lam, diameter=10, rays=20)
        assert mechanics.primitive_collisions(scene)["collisions"] == [], pn
        res = trace(scene)
        on = res.seg_bounce == 1
        d = res.seg_end[on] - res.seg_start[on]
        d /= np.linalg.norm(d, axis=1)[:, None]
        y, z = res.seg_start[on][:, 1], res.seg_start[on][:, 2] - H
        r = np.hypot(y, z)
        d, y, z, r = d[r > 1e-6], y[r > 1e-6], z[r > 1e-6], r[r > 1e-6]  # the chief ray has no direction to turn
        radial, skew = (d[:, 1] * y + d[:, 2] * z) / r, (d[:, 2] * y - d[:, 1] * z) / r
        if "lens" in opt["phase"]:
            assert radial == pytest.approx(-r / opt["phase"]["lens"]["focal_length"], abs=1e-9), pn
        else:
            charge = opt["phase"]["vortex"]["charge"]
            assert skew == pytest.approx(charge * lam * 1e-6 / (2 * math.pi * r), rel=1e-6), pn
