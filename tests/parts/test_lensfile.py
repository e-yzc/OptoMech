"""Lens files: Zemax and CODE V prescriptions read, audited against catalog records, and turned into draft records.

No vendor file is used: the fixtures in tests/data/lensfiles and the files written here are our own numbers.
"""

import json
import math
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
import yaml

from optomech import cli
from optomech.parts import catalog, materials
from optomech.parts.lensfile import LensFileError, glass_name, lens_audit, lens_record, read_lens_file, record_yaml

FIXTURES = Path(__file__).parents[1] / "data" / "lensfiles"
LENSES = [r["part_number"] for r in catalog.list_parts("lens")]
# The singlets of revolution, which the round trip below writes as a two-face file (a cemented or cylindrical record
# is held to its vendor file by lens-audit, and its numbers by test_cemented_and_cylindrical_records_read_back).
SINGLETS = [pn for pn in LENSES if "r1" in catalog.load_part(pn)["optical"]
            and "cylinder_deg" not in catalog.load_part(pn)["optical"]]



def _shape(pn: str) -> tuple:
    """What the writers and readers branch on: each face's sign (or flat), symmetry, conics, asphere orders, units of
    the generated vendor (the inch file scales every order)."""
    record = catalog.load_part(pn)
    o = record["optical"]

    def face(r):
        return 0 if math.isinf(r) else (1 if r > 0 else -1)
    return (face(o["r1"]), face(o["r2"]), o["r1"] == -o["r2"], "conic1" in o, "conic2" in o,
            len(o.get("asphere1", [])), len(o.get("asphere2", [])), bool(record["source"].get("synthetic")),
            o["material"], record["mechanical"]["diameter"] / 2 in (abs(o["r1"]), abs(o["r2"])))


# Include each shape, material spelling and equatorial rim in the fast run.
_FIRST_OF_SHAPE = {}
for _pn in SINGLETS:
    _FIRST_OF_SHAPE.setdefault(_shape(_pn), _pn)
ROUND_TRIP = [pn if pn in _FIRST_OF_SHAPE.values() else pytest.param(pn, marks=pytest.mark.slow) for pn in SINGLETS]


def _curv(r):
    return 0.0 if math.isinf(r) else 1 / r


def zemax_text(optical: dict, diameter: float, reverse: bool = False, unit: str = "MM", scale: float = 1.0) -> str:
    """A sequential Zemax file holding one lens, as a vendor file would: object, stop, the two faces, image."""
    r1, r2 = float(optical["r1"]), float(optical["r2"])
    k1, k2 = optical.get("conic1", 0.0), optical.get("conic2", 0.0)
    a1, a2 = list(optical.get("asphere1", [])), list(optical.get("asphere2", []))
    if reverse:
        r1, r2, k1, k2, a1, a2 = -r2, -r1, k2, k1, [-a for a in a2], [-a for a in a1]
    glass = optical["material"].replace(" ", "_")
    clear = optical.get("clear_aperture", diameter)

    def face(n, r, k, a, glas, thickness):
        lines = [f"SURF {n}", f"  TYPE {'EVENASPH' if a else 'STANDARD'}", f"  CURV {_curv(r) * scale!r} 0 0 0 0 \"\""]
        lines += [f"  PARM {i + 2} {c * scale ** (3 + 2 * i)!r}" for i, c in enumerate(a)]
        lines += [f"  CONI {k!r}"] if k else []
        lines += [f"  GLAS {glas} 0 0 1.5168 64.17 0 0 0 0 0 0"] if glas else []
        return lines + [f"  DISZ {thickness / scale!r}", f"  DIAM {clear / 2 / scale!r} 1 0 0 1 \"\"",
                        f"  MEMA {diameter / 2 / scale!r}"]

    lines = ["VERS 190513 80 123457 L123457", "MODE SEQ", "NAME TEST lens", f"UNIT {unit} X W X CM MR CPMM",
             "ENPD 5", "WAVM 1 0.5876 1", "PWAV 1", "SURF 0", "  CURV 0.0 0 0 0 0 \"\"", "  DISZ INFINITY",
             "SURF 1", "  STOP", "  CURV 0.0 0 0 0 0 \"\"", "  DISZ 10"]
    lines += face(2, r1, k1, a1, glass, float(optical["thickness"]))
    lines += face(3, r2, k2, a2, None, 50.0)
    lines += ["SURF 4", "  CURV 0.0 0 0 0 0 \"\"", "  DISZ 0"]
    return "\n".join(lines) + "\n"


def codev_text(optical: dict, diameter: float) -> str:
    r1, r2 = (0.0 if math.isinf(float(optical[k])) else float(optical[k]) for k in ("r1", "r2"))
    glass = optical["material"].replace(" ", "_")
    apertures = [f"  CIR CLR {optical.get('clear_aperture', diameter) / 2!r}", f"  CIR EDG {diameter / 2!r}"]
    lines = ["RDM;LEN \"TEST\"", "DIM M", "WL 587.6", "SO 0 1e18", "S 0 10", "  STO",
             f"S {r1!r} {float(optical['thickness'])!r} '{glass}'", *apertures]
    for i, side in ((0, "1"), (1, "2")):
        if i == 1:
            lines += [f"S {r2!r} 50", *apertures]
        k, a = optical.get("conic" + side, 0.0), optical.get("asphere" + side, [])
        if k or a:
            lines += ["  ASP", f"  K {k!r}"] + [f"  {'ABCDEFGHJ'[j]} {c!r}" for j, c in enumerate(a)]
    return "\n".join(lines + ["SI 0 0", "GO"]) + "\n"


def _write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return path


@pytest.mark.parametrize("pn", ROUND_TRIP)
def test_every_catalog_lens_round_trips_through_zemax_and_code_v(tmp_path, pn):
    record = catalog.load_part(pn)
    opt, d = record["optical"], record["mechanical"]["diameter"]
    for path in (_write(tmp_path, "a.zmx", zemax_text(opt, d)), _write(tmp_path, "a.seq", codev_text(opt, d)),
                 _write(tmp_path, "b.zmx", zemax_text(opt, d, reverse=True)),
                 _write(tmp_path, "c.zmx", zemax_text(opt, d, unit="IN", scale=25.4), encoding="utf-16")):
        audit = lens_audit(pn, path)
        assert audit["status"] == "agrees", (path.name, [c for c in audit["checks"] if not c["agrees"]])
        symmetric = opt["r1"] == -opt["r2"] and not any(k in opt for k in ("conic1", "conic2", "asphere1", "asphere2"))
        if not symmetric:  # an equiconvex lens reads the same both ways round
            assert audit["file"]["orientation"].startswith("reversed") == (path.name == "b.zmx")
        draft, _ = lens_record(path, part_number=pn, reverse=path.name == "b.zmx")
        for key in ("r1", "r2", "thickness", "conic1", "conic2"):
            assert draft["optical"].get(key, 0.0) == pytest.approx(opt.get(key, 0.0), rel=1e-9, abs=1e-12), key
        for key in ("asphere1", "asphere2"):
            assert draft["optical"].get(key, []) == pytest.approx(opt.get(key, []), rel=1e-9)
        assert materials.resolve(draft["optical"]["material"]) == materials.resolve(opt["material"])
        assert draft["mechanical"]["diameter"] == pytest.approx(d)
        assert draft["optical"]["clear_aperture"] == pytest.approx(opt.get("clear_aperture", d))


GROUPS = [pn for pn in LENSES if pn not in SINGLETS and catalog.load_part(pn)["source"].get("synthetic") is not True]


def vendor_style_text(record: dict) -> str:
    """A record's lens as the vendor's OpticStudio files hold it (Thorlabs, 2026): the non-sequential settings line
    every file carries, a cylinder's faces as TOROIDAL with no radius of rotation and the normalization radius
    (XDAT 2) at 100, and a rectangular lens's half widths in SQAP (x along the cylinder, y across it)."""
    opt, mech = record["optical"], record["mechanical"]
    radii = opt.get("radii") or [opt["r1"], opt["r2"]]
    thicknesses = opt.get("thicknesses") or [opt["thickness"]]
    glasses = opt.get("materials") or [opt["material"]]
    cyl = "cylinder_deg" in opt
    lines = ["VERS 190513 80 123457 L123457", "MODE SEQ", "NAME TEST lens", "UNIT MM X W X CM MR CPMM", "ENPD 5",
             "WAVM 1 0.5876 1", "PWAV 1", "NSCD 100 500 0 1.0E-6 5 1.0E-6 0 0 0 0 0 1 1000000 0 2",
             "SURF 0", "  CURV 0.0 0 0 0 0 \"\"", "  DISZ INFINITY"]
    for i, r in enumerate(radii):
        lines += [f"SURF {i + 1}"] + (["  STOP"] if i == 0 else [])
        lines += [f"  TYPE {'TOROIDAL' if cyl else 'STANDARD'}", f"  CURV {_curv(float(r))!r} 0 0 0 0 \"\""]
        if cyl:
            lines += [f"  PARM {k} 0" for k in range(9)]
            lines += ["  XDAT 1 0.0E+000 0 0 1.0E+000 0.0E+000 0 \"\"", "  XDAT 2 1.0E+002 0 0 1.0E+000 0.0E+000 0 \"\""]
        lines += [f"  DISZ {float(thicknesses[i]) if i < len(thicknesses) else 50.0!r}"]
        lines += [f"  GLAS {glasses[i]} 0 0 1.5168 64.17 0 0 0 0 0 0"] if i < len(glasses) else []
        if "size" in opt:
            across, along = opt["size"] if cyl else opt["size"][::-1]
            lines += [f"  DIAM {math.hypot(across, along) / 2!r} 1 0 0 1 \"\"", f"  SQAP {along / 2!r} {across / 2!r} 0"]
        else:
            lines += [f"  DIAM {mech['diameter'] / 2!r} 1 0 0 1 \"\""]
    lines += [f"SURF {len(radii) + 1}", "  CURV 0.0 0 0 0 0 \"\"", "  DISZ 0"]
    return "\r\n".join(lines) + "\r\n"


@pytest.mark.parametrize("pn", GROUPS)
def test_cemented_and_cylindrical_records_read_back(tmp_path, pn):
    """A real cemented or cylindrical record, written as its vendor file is laid out, agrees in lens-audit and
    imports to the same numbers."""
    record = catalog.load_part(pn)
    opt = record["optical"]
    path = _write(tmp_path, "v.zmx", vendor_style_text(record))
    audit = lens_audit(pn, path)
    assert audit["status"] == "agrees", [c for c in audit["checks"] if not c["agrees"]]
    draft, _ = lens_record(path, part_number=pn)
    for key in ("radii", "thicknesses", "r1", "r2", "thickness", "size"):
        if key in opt:
            assert draft["optical"][key] == pytest.approx(opt[key], rel=1e-9), key
    for key in ("materials", "material", "cylinder_deg"):
        assert draft["optical"].get(key) == opt.get(key), key


def test_hand_written_fixtures_agree_with_their_records():
    al = lens_audit("AL1225-B", FIXTURES / "al1225_synthetic.zmx")
    assert al["status"] == "agrees" and al["file"]["wavelength_nm"] == 780 and al["file"]["element"] == "surfaces 2-3"
    assert {r["field"] for r in al["checks"]} >= {"optical.r1", "optical.conic1", "optical.asphere1[6] (A16)", "surface1.sag"}
    assert al["not_mapped"] == [{"surface": 2, "problem": "coating 'THORB' (the engine models no coatings)"}]
    la = lens_audit("LA1131", FIXTURES / "la1131_synthetic.seq")  # flat side first in the file
    assert la["status"] == "agrees" and la["file"]["orientation"].startswith("reversed")
    material = next(r for r in la["checks"] if r["field"] == "optical.material")
    assert material["file"] == "NBK7_SCHOTT" and material["engine_name"] == "N-BK7" and material["known_to_engine"]
    json.dumps(al, allow_nan=False)


def test_a_wrong_number_is_named_with_both_values(tmp_path):
    opt = dict(catalog.load_part("AL1225-B")["optical"])
    opt["r1"], opt["asphere1"] = 12.80, [opt["asphere1"][0] * 1.01] + opt["asphere1"][1:]
    audit = lens_audit("AL1225-B", _write(tmp_path, "x.zmx", zemax_text(opt, 12.5)))
    bad = {r["field"]: r for r in audit["checks"] if not r["agrees"]}
    assert set(bad) == {"optical.r1", "optical.asphere1[0] (A4)", "surface1.sag"}
    assert bad["optical.r1"]["record"] == 12.78 and bad["optical.r1"]["file"] == pytest.approx(12.80)
    assert bad["optical.r1"]["difference"] == pytest.approx(-0.02)
    assert audit["status"].startswith("differs: optical.r1") and audit["summary"]["differ"] == 3
    thick = dict(catalog.load_part("LA1131")["optical"], thickness=5.0)
    audit = lens_audit("LA1131", _write(tmp_path, "y.seq", codev_text(thick, 25.0)))
    assert {r["field"] for r in audit["checks"] if not r["agrees"]} == {"optical.thickness", "mechanical.diameter"}


def test_clear_aperture_and_physical_edge_are_independent(tmp_path):
    opt = catalog.load_part("65-257")["optical"]
    assert opt["r1"] == 0.5 and opt["clear_aperture"] == 0.5
    audit = lens_audit("65-257", _write(tmp_path, "x.seq", codev_text(dict(opt, clear_aperture=.6), 1)))
    assert audit["status"] == "differs: optical.clear_aperture"
    for data in (dict(opt, clear_aperture=1), dict(opt, r1=.49999)):
        with pytest.raises(LensFileError, match="larger than the surface allows"):
            lens_record(_write(tmp_path, "x.zmx", zemax_text(data, 1)))


@pytest.mark.parametrize("kind", ["HOL", "OBS"])
def test_codev_hole_or_obscuration_cannot_replace_the_clear_aperture(tmp_path, kind):
    text = "SO 0 1e18\nS 25 3 'N-BK7'\nCIR EDG 6\nCIR CLR 5\nCIR " + kind + " 1\nS 0 50\nSI 0 0\n"
    path = _write(tmp_path, "x.seq", text)
    face = read_lens_file(path).surfaces[1]
    assert face.semi_diameter == 5 and face.mech_semi_diameter == 6
    with pytest.raises(LensFileError, match="CIR " + kind):
        lens_record(path)


def test_what_the_engine_cannot_represent_is_reported_by_surface(tmp_path):
    with pytest.raises(LensFileError, match="surface 1: odd asphere.*surface 2: toroid or cylinder"):
        lens_record(FIXTURES / "odd_cylinder.zmx")
    audit = lens_audit("LA1131", FIXTURES / "odd_cylinder.zmx")
    assert audit["status"].startswith("cannot map: surface 1: odd asphere")
    assert {"surface": 2, "problem": "coating 'THORA' (the engine models no coatings)"} in audit["not_mapped"]
    doublet = ("SO 0 1e18\nS 50 4 'N-BK7'\nS -40 2 'N-SF11'\nS -200 50\n  CIR 12.7\n  XDE 0.1\nSI 0 0\n")
    with pytest.raises(LensFileError, match=r"surface 3: decentre \(XDE\)"):
        lens_record(_write(tmp_path, "d.seq", doublet))
    a2 = zemax_text({"r1": 20.0, "r2": math.inf, "thickness": 3.0, "material": "N-BK7", "asphere1": [1e-5]}, 10)
    with pytest.raises(LensFileError, match="r\\^2 polynomial term 0.001"):
        lens_record(_write(tmp_path, "a2.zmx", a2.replace("  PARM 2", "  PARM 1 0.001\n  PARM 2")))
    two = zemax_text({"r1": 20.0, "r2": math.inf, "thickness": 3.0, "material": "N-BK7"}, 10).replace(
        "SURF 4\n  CURV 0.0 0 0 0 0 \"\"\n  DISZ 0", "SURF 4\n  CURV 0.05\n  GLAS N-BK7\n  DISZ 3\n  DIAM 5\nSURF 5\n  DISZ 9\n  DIAM 5\nSURF 6\n  DISZ 0")
    with pytest.raises(LensFileError, match="holds 2 glass elements.*1: surfaces 2-3.*2: surfaces 4-5"):
        lens_record(_write(tmp_path, "two.zmx", two))
    assert lens_record(tmp_path / "two.zmx", element=2)[0]["optical"]["r1"] == pytest.approx(20.0)


def test_a_mirror_or_a_high_order_term_is_never_dropped(tmp_path):
    # a CODE V mirror given by GLA REFL is reported as one given on the S line
    for text in ("SO 0 1e18\nS 50 4 'N-BK7'\nS -50 2\n  GLA REFL\nSI 0 0\n",
                 "SO 0 1e18\nS 50 4 'N-BK7'\nS -50 2 REFL\nSI 0 0\n"):
        lf = read_lens_file(_write(tmp_path, "m.seq", text))
        assert lf.surfaces[2].glass == "MIRROR" and lf.surfaces[2].unsupported == ["mirror surface (a lens record has none)"]
    # Zemax PARM 9 (r^18) and up are read like CODE V's H and J terms, not skipped
    zmx = zemax_text({"r1": 20.0, "r2": math.inf, "thickness": 3.0, "material": "N-BK7", "asphere1": [1e-5]}, 10)
    lf = read_lens_file(_write(tmp_path, "h.zmx", zmx.replace("  PARM 2", "  PARM 10 3e-19\n  PARM 2")))
    assert lf.surfaces[2].asphere == pytest.approx([1e-5, 0, 0, 0, 0, 0, 0, 0, 3e-19], abs=0)
    # a model glass is known by its solve flag as well as by the ___BLANK name
    lf = read_lens_file(_write(tmp_path, "g.zmx", zmx.replace("GLAS N-BK7 0 0 1.5168 64.17", "GLAS MYGLASS 1 0 1.6 40")))
    assert lf.surfaces[2].glass_index == (1.6, 40.0)
    assert read_lens_file(tmp_path / "h.zmx").surfaces[2].glass_index is None


def test_code_v_stop_and_units(tmp_path):
    # "STO r t glass" is a surface of its own (as CODE V writes the stop); DIM I is inches; comments and & continue
    text = "DIM I\nSO 0 1e18\nSTO 0 0.5\nS 1.0 0.2 & ! first face\n 'N-BK7'\n  CIR 0.25\nS 0 2\n  CIR 0.25\nSI 0 0\n"
    lf = read_lens_file(_write(tmp_path, "s.seq", text))
    assert [s.kind for s in lf.surfaces] == ["object", "standard", "standard", "standard", "image"] and lf.surfaces[1].stop
    assert lf.surfaces[2].radius == pytest.approx(25.4) and lf.surfaces[2].thickness == pytest.approx(5.08)
    assert lf.surfaces[2].glass == "N-BK7" and lens_record(tmp_path / "s.seq")[0]["mechanical"]["diameter"] == pytest.approx(12.7)


def test_glass_names_map_onto_the_engines_materials():
    assert glass_name("CAF2") == ("CaF2", True)
    assert glass_name("GE") == ("Ge", True)
    assert glass_name("N-BK7") == ("N-BK7", True)
    assert glass_name("NBK7_SCHOTT") == ("N-BK7", True)
    assert glass_name("F_SILICA") == ("FUSED_SILICA", True) and glass_name("SILICA_SPECIAL") == ("FUSED_SILICA", True)
    name, known = glass_name("ZNSE_INFRARED_XYZ")
    assert known is False and name == "ZNSE_INFRARED_XYZ"


def test_an_unknown_glass_or_a_model_glass_is_a_warning_in_the_draft(tmp_path):
    base = {"r1": 30.0, "r2": -30.0, "thickness": 4.0, "diameter": 12.7}
    _, report = lens_record(_write(tmp_path, "u.zmx", zemax_text({**base, "material": "UNOBTAINIUM"}, 12.7)))
    assert "'UNOBTAINIUM'" in report["warnings"][0] and "not in materials.py" in report["warnings"][0]
    blank = zemax_text({**base, "material": "N-BK7"}, 12.7).replace("GLAS N-BK7 0 0 1.5168 64.17", "GLAS ___BLANK 1 0 1.6 40")
    draft, report = lens_record(_write(tmp_path, "m.zmx", blank))
    assert draft["optical"]["material"] == 1.6 and "model glass (nd 1.6, Vd 40)" in report["warnings"][0]
    assert "bi-convex" in draft["description"]


def test_a_zemax_archive_is_read_through_its_deflated_member(tmp_path):
    zmx = zemax_text(catalog.load_part("LA1131")["optical"], 25.4).encode("utf-16")
    junk = zlib.compress("GLASS CATALOG\nNM N-BK7 2 ...\n".encode("utf-16"))
    (tmp_path / "a.zar").write_bytes(b"ZAR\x00" + bytes(60) + junk + bytes(17) + zlib.compress(zmx) + bytes(5))
    assert lens_audit("LA1131", tmp_path / "a.zar")["status"] == "agrees"
    (tmp_path / "b.zar").write_bytes(b"ZAR\x00" + bytes(60) + junk)
    with pytest.raises(LensFileError, match="no lens file found inside this Zemax archive"):
        read_lens_file(tmp_path / "b.zar")


def test_draft_record_yaml_reads_back_and_passes_the_catalog_checks(tmp_path):
    draft, _ = lens_record(FIXTURES / "al1225_synthetic.zmx", part_number="AL1225-X", vendor="Thorlabs")
    text = record_yaml(draft)
    back = yaml.safe_load(text)
    assert back == draft and back["optical"]["r2"] == math.inf
    catalog._check(back, Path("AL1225-X.yaml"))
    assert "asphere1: [1.842989761529e-06," in text and "r2: .inf" in text


def test_lens_commands(tmp_path, capsys):
    out = tmp_path / "LA1131X.yaml"
    args = ["lens-import", str(FIXTURES / "la1131_synthetic.seq"), "--reverse", "--part-number", "LA1131X",
            "--vendor", "Thorlabs", "-o", str(out)]
    assert cli.main(args) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["saved"] == str(out.resolve()) and yaml.safe_load(out.read_text())["optical"]["r1"] == 25.75
    assert cli.main(args) == 2 and "exists; pass force" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main(["lens-audit", "LA1131", str(FIXTURES / "la1131_synthetic.seq")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "agrees"
    assert cli.main(["lens-audit", "KM100", str(FIXTURES / "la1131_synthetic.seq")]) == 2
    assert "is a mount, but a lens is needed" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main(["lens-audit", "LA1131", str(tmp_path / "missing.zmx")]) == 2
    assert "lens file not found" in json.loads(capsys.readouterr().out)["error"]
    (tmp_path / "x.txt").write_text("hello")
    assert cli.main(["lens-import", str(tmp_path / "x.txt")]) == 2
    assert "give a Zemax .zmx or .zar file or a CODE V .seq file" in json.loads(capsys.readouterr().out)["error"]


def test_mcp_lens_tools():
    from physics_bench import call

    got = call("audit_lens_file", {"part_number": "AL1225-B", "file_path": str(FIXTURES / "al1225_synthetic.zmx")})
    assert not got.is_error and got.structured_content["status"] == "agrees"
    draft = call("import_lens_file", {"file_path": str(FIXTURES / "al1225_synthetic.zmx"), "vendor": "Thorlabs"})
    assert not draft.is_error and draft.structured_content["record"]["optical"]["r2"] == "inf"
    assert "verified" not in draft.structured_content["record_yaml"]
    bad = call("import_lens_file", {"file_path": str(FIXTURES / "odd_cylinder.zmx")})
    assert bad.is_error and "surface 1: odd asphere" in bad.content[0].text


def test_the_core_does_not_load_optiland():
    code = "import sys, optomech.parts.lensfile, optomech.cli; assert 'optiland' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---- cemented groups: a doublet in a file is a lens of radii, thicknesses and materials

DOUBLET_SEQ = "SO 0 1e18\nS 62.75 4 'N-BK7'\n  CIR 12.7\nS -45.71 2.5 'SF5'\n  CIR 12.7\nS -128.23 97\n  CIR 12.7\nSI 0 0\n"


def test_a_cemented_doublet_is_imported_as_radii_thicknesses_and_materials(tmp_path):
    record, report = lens_record(_write(tmp_path, "d.seq", DOUBLET_SEQ), part_number="DOUBLET")
    assert record["optical"] == {"radii": [62.75, -45.71, -128.23], "thicknesses": [4.0, 2.5],
                                 "materials": ["N-BK7", "SF5"]}
    assert record["mechanical"] == {"diameter": 25.4}
    assert report["warnings"] == [] and "cemented lens of 2 glasses" in record["description"]
    # The record builds as a scene element with three faces, and turned round on request.
    from optomech.scene import _build_element
    place = {"name": "D", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0]}
    el = _build_element({**place, "diameter": 25.4, **record["optical"]})
    assert [s.name for s in el.surfaces] == ["D.s1", "D.s2", "D.s3"]
    turned, _ = lens_record(_write(tmp_path, "d.seq", DOUBLET_SEQ), part_number="DOUBLET", reverse=True)
    assert turned["optical"]["radii"] == [128.23, 45.71, -62.75] and turned["optical"]["materials"] == ["SF5", "N-BK7"]


def test_a_cemented_record_is_audited_face_by_face(tmp_path, monkeypatch):
    record, _ = lens_record(_write(tmp_path, "d.seq", DOUBLET_SEQ), part_number="DOUBLET")
    record["optical"]["radii"][1] = -45.0  # the cemented face off by 1.6%
    monkeypatch.setattr(catalog, "load_part", lambda pn, kind=None: record)
    audit = lens_audit("DOUBLET", _write(tmp_path, "d.seq", DOUBLET_SEQ))
    bad = [r["field"] for r in audit["checks"] if not r["agrees"]]
    assert bad == ["optical.radii[2]", "surface2.sag"] and audit["status"].startswith("differs: optical.radii[2]")
    record["optical"]["radii"][1] = -45.71
    assert lens_audit("DOUBLET", _write(tmp_path, "d.seq", DOUBLET_SEQ))["status"] == "agrees"
    # A one-glass record against the doublet file differs and says why.
    monkeypatch.undo()
    assert "differs: optical.radii" in lens_audit("LA1131", _write(tmp_path, "d.seq", DOUBLET_SEQ))["status"]


def test_an_aspheric_face_in_a_cemented_group_is_reported(tmp_path):
    text = DOUBLET_SEQ.replace("S -128.23 97\n", "S -128.23 97\n  K -0.5\n")
    with pytest.raises(LensFileError, match="surface 3: aspheric face in a cemented group"):
        lens_record(_write(tmp_path, "k.seq", text))


def _cylinder_zmx(parm1: float = 0.0, conic: float = 0.0) -> str:
    """A plano-convex cylinder in Zemax: a TOROIDAL face curved in y-z (radius of rotation PARM 1, 0 for none)."""
    face = ["SURF 2", "  TYPE TOROIDAL", "  CURV 0.0387 0 0 0 0 \"\"", f"  PARM 1 {parm1!r}", "  PARM 2 0",
            *([f"  CONI {conic!r}"] if conic else []), "  GLAS N-BK7 0 0 1.5168 64.17", "  DISZ 5", "  DIAM 6"]
    return "\n".join(["MODE SEQ", "NAME CYL test", "UNIT MM X W X CM MR CPMM", "WAVM 1 0.5876 1", "SURF 0",
                      "  DISZ INFINITY", "SURF 1", "  STOP", "  DISZ 10", *face, "SURF 3", "  DISZ 40", "  DIAM 6",
                      "SURF 4", "  DISZ 0"]) + "\n"


def test_a_plain_cylinder_is_imported_as_a_cylindrical_lens(tmp_path):
    for path in (_write(tmp_path, "c.zmx", _cylinder_zmx(conic=-1.2)),
                 _write(tmp_path, "c.seq", "SO 0 1e18\nS 0 10\n  STO\nS 25.84 5 'N-BK7'\n  CYL\n  CIR 6\n"
                                           "S 0 40\n  CIR 6\nSI 0 0\nGO\n")):
        record, _ = lens_record(path, part_number="CYL")
        opt = record["optical"]
        assert opt["cylinder_deg"] == 90 and opt["r1"] == pytest.approx(25.84, rel=1e-3) and math.isinf(opt["r2"])
        assert "cylindrical lens" in record["description"]
        assert opt.get("conic1", 0.0) == (-1.2 if path.suffix == ".zmx" else 0.0)
        # a round record against it differs in that, and says so
        audit = lens_audit("LA1131", path)
        assert {"field": "optical.cylinder_deg", "agrees": False}.items() <= next(
            r for r in audit["checks"] if r["field"] == "optical.cylinder_deg").items()


def test_a_zemax_toroid_is_imported_as_a_toroidal_lens(tmp_path):
    # TOROIDAL with a radius of rotation (PARM 1) and no terms of its own: its y-z curve is the profile (the lens's
    # local x once cylinder_deg 90 turns it up) and the radius of rotation the sweep.
    path = _write(tmp_path, "t.zmx", _cylinder_zmx(parm1=40.0, conic=-0.5))
    assert read_lens_file(path).surfaces[2].describe()["radius_x"] == 40.0
    record, _ = lens_record(path, part_number="TOR")
    opt = record["optical"]
    assert opt["r1"] == [pytest.approx(25.84, rel=1e-3), 40.0] and math.isinf(opt["r2"]) and opt["cylinder_deg"] == 90
    assert opt["conic1"] == -0.5 and "toroidal lens" in record["description"]
    assert yaml.safe_load(record_yaml(record))["optical"]["r1"] == opt["r1"]
    rev, _ = lens_record(path, part_number="TOR", reverse=True)
    assert math.isinf(rev["optical"]["r1"]) and rev["optical"]["r2"] == [-opt["r1"][0], -40.0]


def test_a_toroid_with_terms_of_its_own_is_still_reported(tmp_path):
    with pytest.raises(LensFileError, match="surface 2: toroid or cylinder"):
        lens_record(_write(tmp_path, "t.zmx", _cylinder_zmx(parm1=40.0).replace("PARM 2 0", "PARM 2 0.001")))
    with pytest.raises(LensFileError, match=r"surface 1: toroid \(two radii\) \(RDX\)"):
        lens_record(_write(tmp_path, "t.seq", "SO 0 1e18\nS 25.84 5 'N-BK7'\n  RDX 40\n  CIR 6\nS 0 40\n"
                                              "  CIR 6\nSI 0 0\nGO\n"))
