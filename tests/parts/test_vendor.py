"""Vendor files are optional and may be missing, moved, revised or cut short: nothing but `audit --record` and
`--vendor-bodies` may depend on them, and an audit stored in a record must outlive the file. No test here touches
the network or the real vendor cache."""

import copy
import math
import re
import shutil

import pytest
import yaml

STEP = b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from optomech.parts import vendor

    monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(vendor.time, "sleep", lambda s: None)
    return tmp_path / "cache"


@pytest.fixture
def own_catalog(tmp_path, monkeypatch):
    """A copy of the catalog that a test may write to."""
    from optomech.parts import catalog

    target = tmp_path / "catalog"
    shutil.copytree(catalog.CATALOG_DIR, target)
    monkeypatch.setattr(catalog, "CATALOG_DIR", target)
    catalog._records.cache_clear()
    yield target
    monkeypatch.undo()
    catalog._records.cache_clear()


def serve(monkeypatch, reply):
    from optomech.parts import vendor

    def urlopen(request, timeout):
        if isinstance(reply, Exception):
            raise reply

        class Reply:
            __enter__ = lambda self: self
            __exit__ = lambda self, *exc: False
            read = lambda self: reply

        return Reply()

    monkeypatch.setattr(vendor.urllib.request, "urlopen", urlopen)


def test_a_failed_download_is_reported_per_part_and_stops_nothing(cache, monkeypatch):
    from optomech.parts import catalog, vendor

    serve(monkeypatch, OSError("HTTP Error 404: Not Found"))
    rows = vendor.fetch(["TR30/M", "TR50/M"])
    assert [r["status"] for r in rows] == ["failed: HTTP Error 404: Not Found"] * 2
    assert all("optomech fetch" in r["hint"] and "--from FILE" in r["hint"] for r in rows)
    assert not vendor.has_body(catalog.load_part("TR30/M"))


def test_a_download_cut_short_is_not_kept(cache, monkeypatch):
    from optomech.parts import catalog, vendor

    serve(monkeypatch, STEP[:30])
    (row,) = vendor.fetch(["TR30/M"])
    assert row["status"] == "failed: the download was cut short"
    assert not vendor.has_step(catalog.load_part("TR30/M")) and not list(cache.rglob("*.part"))


def test_a_cached_file_that_is_not_whole_is_never_used(cache, monkeypatch):
    from optomech.parts import audit, catalog, vendor

    record = catalog.load_part("TR30/M")
    path = vendor.step_path(record)
    path.parent.mkdir(parents=True)
    path.write_bytes(STEP[:30])  # what an interrupted write used to leave behind
    assert vendor.has_step(record) and not vendor.has_body(record)  # so every body falls back to the model
    with pytest.raises(catalog.CatalogError, match="not a whole STEP file; run: optomech fetch TR30/M --force"):
        vendor.load_body(record)
    assert "--force" in audit.part_audit("TR30/M")["hint"]
    serve(monkeypatch, AssertionError("nothing may be requested without --force"))
    (row,) = vendor.fetch(["TR30/M"])
    assert row["status"] == "cached file is not a whole STEP file" and "--force" in row["hint"]

    serve(monkeypatch, STEP)
    assert vendor.fetch(["TR30/M"], force=True)[0]["status"] == "downloaded" and vendor.has_body(record)


def test_fetch_takes_a_file_saved_by_hand(cache, tmp_path, monkeypatch):
    from optomech.cli import main
    from optomech.parts import catalog, vendor

    serve(monkeypatch, AssertionError("a local file must not reach the network"))
    saved = tmp_path / "0342-E0W.step"
    saved.write_bytes(STEP)
    (row,) = vendor.fetch([], local={"tr30/m": saved})
    assert row["status"] == "imported" and row["bytes"] == len(STEP)
    assert vendor.step_path(catalog.load_part("TR30/M")).read_bytes() == STEP

    page = tmp_path / "page.html"
    page.write_bytes(b"<html>sign in to download</html>")
    (row,) = vendor.fetch([], local={"TR50/M": page})
    assert row["status"].startswith("failed:") and "not a whole STEP file" in row["status"]
    assert not vendor.has_step(catalog.load_part("TR50/M"))
    assert vendor.fetch([], local={"TR50/M": tmp_path / "absent.step"})[0]["status"].startswith("failed:")

    assert main(["fetch", "TR75/M", "--from", str(saved)]) == 0 and vendor.has_body(catalog.load_part("TR75/M"))
    assert main(["fetch", "TR30/M", "TR50/M", "--from", str(saved)]) == 2  # one file is one part


def test_audit_block_goes_into_the_record_text_and_nothing_else_changes():
    from optomech.parts.audit import _with_audit

    text = ("part_number: X\nmechanical:\n  # drawing: overall\n  length: 30.0\n  step:\n    url: https://example.invalid/x.step\n"
            "    # datum read off the file\n    origin: [0, 0, 0]\n    x: [1, 0, 0]\n    z: [0, 1, 0]\n\ncommercial:\n  price_usd: 5.76\n")
    first = _with_audit(text, {"status": "agrees", "bytes": 10, "measured": {"length": 30.0, "r1": float("inf")}})
    assert first.replace("    audit:\n      status: agrees\n      bytes: 10\n      measured:\n        length: 30.0\n        r1: .inf\n", "") == text
    again = _with_audit(first, {"status": "differs: length", "bytes": 11, "measured": {"length": 31.0}})
    assert again.count("audit:") == 1 and "# datum read off the file" in again and "# drawing: overall" in again
    loaded = yaml.safe_load(again)
    assert loaded["mechanical"]["step"]["audit"] == {"status": "differs: length", "bytes": 11, "measured": {"length": 31.0}}
    assert loaded["commercial"] == {"price_usd": 5.76} and loaded["mechanical"]["step"]["z"] == [0, 1, 0]


def test_a_recorded_audit_outlives_the_vendor_file(cache, own_catalog, monkeypatch):
    bd = pytest.importorskip("build123d")
    from optomech.mechanics import cad
    from optomech.parts import audit, catalog, vendor

    # stand-in for the vendor's file: the post's own model, written in the file coordinates the record's datum names
    record = catalog.load_part("TR30/M")
    step = record["mechanical"]["step"]
    path = vendor.step_path(record)
    path.parent.mkdir(parents=True)
    bd.export_step(bd.Plane(origin=tuple(step["origin"]), x_dir=tuple(step["x"]), z_dir=tuple(step["z"])).location
                   * cad.model_body(record), str(path))
    record_file = own_catalog / "thorlabs" / "TR30_M.yaml"
    # the records as written by hand: without the audits the real catalog stores for them
    for file in (record_file, own_catalog / "thorlabs" / "TR50_M.yaml"):
        file.write_text(re.sub(r"    audit:\n(?:      .*\n)+", "", file.read_text()))
    catalog._records.cache_clear()
    before = record_file.read_text()
    assert "audit:" not in before

    assert "audit TR30/M --record" in audit.part_audit("TR30/M")["note"]
    with pytest.raises(catalog.CatalogError, match="name the parts"):
        audit.audit(record=True)  # never the whole catalog by accident
    done = audit.audit(["TR30/M"], record=True)["parts"][0]
    assert done["status"] == "agrees" and done["step"]["matches_audited_file"] and "note" not in done
    stored = yaml.safe_load(record_file.read_text())["mechanical"]["step"]["audit"]
    assert stored["status"] == "agrees" and stored["sha256"] == vendor.file_sha256(path) and stored["bytes"] == path.stat().st_size
    assert stored["measured"] == {"length": 30.0, "diameter": 12.7}
    assert [line for line in before.splitlines() if line not in record_file.read_text().splitlines()] == []

    # a revised file: the audit names it instead of trusting it
    whole = path.read_bytes()
    path.write_bytes(whole + b"\n")
    revised = audit.part_audit("TR30/M")
    assert revised["step"]["matches_audited_file"] is False and "not the one audited" in revised["note"]
    assert vendor.fetch(["TR30/M"])[0]["matches_audited_file"] is False

    # no file at all (another machine, a dead link): the stored verdict stands
    shutil.rmtree(cache)
    gone = audit.part_audit("TR30/M")
    assert gone["status"] == f"agrees (recorded {stored['checked']})" and gone["checks"] == []
    summary = audit.audit(["TR30/M", "TR50/M"])["summary"]
    assert (summary["agree"], summary["from_record"], summary["no_vendor_body"]) == (1, 1, 1)

    # ... until the record itself changes: then it was never checked as it is now
    record_file.write_text(record_file.read_text().replace("length: 30.0", "length: 31.0", 1))
    catalog._records.cache_clear()
    changed = audit.part_audit("TR30/M")
    assert changed["status"] == "no vendor body" and changed["recorded"]["stale"] and "no longer holds" in changed["hint"]


def test_a_concave_lens_is_measured_between_its_vertices(cache):
    """A plano-concave lens is thickest at its edge: the audit's thickness is the centre one, between the vertices
    (3.5 mm for LC1715), not the body's extent along the axis (its 6.9 mm edge)."""
    bd = pytest.importorskip("build123d")
    from optomech.mechanics import cad
    from optomech.parts import catalog, vendor

    record = catalog.load_part("LC1715")
    step = record["mechanical"]["step"]
    path = vendor.step_path(record)
    path.parent.mkdir(parents=True)
    bd.export_step(bd.Plane(origin=tuple(step["origin"]), x_dir=tuple(step["x"]), z_dir=tuple(step["z"])).location
                   * cad.model_body(record), str(path))
    measured = vendor.measure(record)
    assert measured["thickness"] == pytest.approx(3.5, abs=1e-3) and measured["r1"] == pytest.approx(-25.7, abs=1e-3)
    assert measured["edge_thickness"] == pytest.approx(6.85, abs=0.06)
    convex = catalog.load_part("LA1509")  # a convex lens: the vertices are the extent
    path = vendor.step_path(convex)
    step = convex["mechanical"]["step"]
    bd.export_step(bd.Plane(origin=tuple(step["origin"]), x_dir=tuple(step["x"]), z_dir=tuple(step["z"])).location
                   * cad.model_body(convex), str(path))
    assert vendor.measure(convex)["thickness"] == pytest.approx(3.59, abs=1e-3)


def _as_vendor_file(record, body):
    """Write `body`, given in the part frame, where the record's vendor file belongs, placed as its datum says."""
    import build123d as bd

    from optomech.parts import vendor

    step, path = record["mechanical"]["step"], vendor.step_path(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    bd.export_step(bd.Plane(origin=tuple(step["origin"]), x_dir=tuple(step["x"]), z_dir=tuple(step["z"])).location * body, str(path))
    vendor._load.cache_clear()


def test_a_lens_edge_is_read_sharp_and_with_its_bevels(cache):
    """A vendor states a lens's edge thickness between the faces continued to the full diameter (the sharp edge) or
    along the round side with its bevels: the body has both, and a record holding either agrees. Engraved text cuts
    the side into several faces, and the side is all of them."""
    bd = pytest.importorskip("build123d")
    from OCP.BRepFeat import BRepFeat_SplitShape

    from optomech.parts import catalog, vendor

    # plano-convex, R 50 mm, 25.4 mm across, 4 mm thick; a bevel from 0.5 mm inside the rim to 0.3 mm up the side
    radius, rho, t = 50.0, 12.7, 4.0

    def z(r):  # the convex face, its vertex at -t/2
        return -t / 2 + radius - math.sqrt(radius * radius - r * r)

    arc = bd.ThreePointArc((0, 0, -t / 2), ((rho - 0.5) / 2, 0, z((rho - 0.5) / 2)), (rho - 0.5, 0, z(rho - 0.5)))
    rest = bd.Polyline((rho - 0.5, 0, z(rho - 0.5)), (rho, 0, z(rho) + 0.3), (rho, 0, t / 2), (0, 0, t / 2), (0, 0, -t / 2))
    lens = bd.revolve(bd.make_face([arc, rest]), bd.Axis.Z)
    score = BRepFeat_SplitShape(lens.wrapped)  # a circle scored round the side at z = 1 splits that face in two
    score.Add(bd.Wire([bd.Edge.make_circle(rho, bd.Plane.XY.offset(1.0))]).wrapped,
              next(f for f in lens.faces() if f.geom_type == bd.GeomType.CYLINDER).wrapped)
    score.Build()
    record = copy.deepcopy(catalog.load_part("LA1509"))
    _as_vendor_file(record, bd.Solid(score.Shape()))
    side = [f for f in vendor.load_body(record).faces() if f.geom_type == bd.GeomType.CYLINDER]
    assert len(side) == 2
    measured = vendor.measure(record)
    sharp, bevelled = t / 2 - z(rho), t / 2 - z(rho - 0.5)  # 2.360 and 2.489 mm; the side alone is 2.060
    assert measured["edge_thickness"] == pytest.approx(sharp, abs=1e-6)
    assert measured["edge_with_bevels"] == pytest.approx(bevelled, abs=1e-6)

    def agrees(stated):
        record["mechanical"]["edge_thickness"] = stated
        return next(c for c in vendor.compare(record) if c["field"] == "edge_thickness")["agrees"]

    assert agrees(2.36) and agrees(2.49) and not agrees(2.2) and not agrees(2.06)


def test_a_curved_mirror_is_measured_at_its_centre(cache):
    """A concave mirror is deepest at its rim: the audit's thickness is the centre one, from the vertex to the back
    (6 mm here, the rim standing 0.81 mm above the vertex), and its radius is read off the face, which a vendor file
    holds in two halves."""
    bd = pytest.importorskip("build123d")
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    from optomech.parts import catalog, vendor

    radius, rho, t = 100.0, 12.7, 6.0
    rim = radius - math.sqrt(radius * radius - rho * rho)
    arc = bd.ThreePointArc((0, rho, rim), (0, rho / 2, radius - math.sqrt(radius * radius - rho * rho / 4)), (0, 0, 0))
    rest = bd.Polyline((0, 0, 0), (0, 0, -t), (0, rho, -t), (0, rho, rim))
    half = bd.revolve(bd.make_face([arc, rest]), bd.Axis.Z, 180)
    both = BRepAlgoAPI_Fuse(half.wrapped, (bd.Rot(0, 0, 180) * half).wrapped)  # joined, its faces left in halves
    both.Build()
    record = copy.deepcopy(catalog.load_part("CM254-050-P01"))
    record["mechanical"]["step"].update(origin=[0, 0, 0], x=[1, 0, 0], z=[0, 0, 1])
    _as_vendor_file(record, bd.Compound(both.Shape()))
    body = vendor.load_body(record)
    assert sum(f.geom_type == bd.GeomType.SPHERE for f in body.faces()) == 2
    lo, hi = vendor._extent(body)
    assert hi[2] - lo[2] == pytest.approx(t + rim, abs=1e-6)
    measured = vendor.measure(record)
    assert measured["thickness"] == pytest.approx(t, abs=1e-6) and measured["radius"] == pytest.approx(radius, abs=1e-6)
    # a long sphere that a file states as a torus with its tube centred on the axis: 400 mm, its vertex at z = 0
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_ToroidalSurface
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    torus = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, 400), gp_Dir(0, 0, 1)), 5e-6, 400.0)
    cap = bd.Face(BRepBuilderAPI_MakeFace(torus, 0.0, math.pi, -math.pi / 2, -math.pi / 2 + 0.03, 1e-6).Face())
    assert cap.geom_type == bd.GeomType.TORUS and vendor._sphere(cap) == pytest.approx((400.0, 0.0), abs=1e-6)
    ring = bd.Face(BRepBuilderAPI_MakeFace(Geom_ToroidalSurface(gp_Ax3(), 12.0, 0.5), 1e-6).Face())  # a rounded edge
    assert vendor._sphere(ring) is None


def test_a_filter_is_measured_over_its_ring_and_its_glass(cache):
    """A mounted filter's diameter and thickness are its ring's, also where thick glass makes the ring by far the
    smaller solid of the file (226 against 1279 mm3 here, as in NF488-15)."""
    bd = pytest.importorskip("build123d")
    from optomech.parts import catalog, vendor

    glass = bd.Pos(0, 0, 1.7) * bd.Cylinder(23.3 / 2, 3.0)
    ring = bd.Pos(0, 0, 1.75) * (bd.Cylinder(12.5, 3.5) - bd.Cylinder(23.3 / 2, 3.5))
    assert ring.volume < 0.2 * glass.volume
    record = copy.deepcopy(catalog.load_part("NF488-15"))
    record["mechanical"]["step"].update(origin=[0, 0, 0], x=[1, 0, 0], z=[0, 0, 1])
    _as_vendor_file(record, bd.Compound(children=[glass, ring]))
    assert vendor.measure(record) == {"diameter": pytest.approx(25.0, abs=1e-6), "thickness": pytest.approx(3.5, abs=1e-6)}


def test_a_face_stored_as_a_solid_is_no_part_of_a_body(cache, monkeypatch):
    """Some vendor files hold faces as solids beside the part: an engraved letter (no volume), a surface without
    bounds (a bounding box of 1e100 mm). A loaded body has neither, so its extent is the part's."""
    bd = pytest.importorskip("build123d")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln

    from optomech.parts import catalog, vendor

    letter = bd.Solid(bd.Shell([bd.Face(bd.Wire(bd.Polyline((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), close=True)))]))
    endless = bd.Solid(bd.Shell([bd.Face(BRepBuilderAPI_MakeFace(gp_Pln()).Face())]))
    assert endless.bounding_box().max.X > 1e99
    record = copy.deepcopy(catalog.load_part("LA1509"))
    record["mechanical"]["step"].update(origin=[0, 0, 0], x=[1, 0, 0], z=[0, 0, 1])
    path = vendor.step_path(record)
    path.parent.mkdir(parents=True)
    path.write_bytes(STEP)
    monkeypatch.setattr(bd, "import_step", lambda path: bd.Compound(children=[bd.Box(2, 3, 4), letter, endless]))
    vendor._load.cache_clear()
    body = vendor.load_body(record)
    assert [s.volume for s in body.solids()] == [pytest.approx(24.0)]
    lo, hi = vendor._extent(body, main_only=False)
    assert [hi[i] - lo[i] for i in range(3)] == pytest.approx([2, 3, 4])
