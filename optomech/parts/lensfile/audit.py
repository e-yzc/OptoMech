"""`lens_audit`: a catalog lens record held against a vendor lens file, number by number, within `TOLERANCE`."""

from __future__ import annotations

import math
from pathlib import Path

from .. import catalog
from .lenses import _coatings, _pick, _same_glass, cemented, glass_name, group_numbers, lens_numbers, read_lens_file
from .model import _plain

# Agreement limits for lens-audit. Radii are compared relative to their size; the sag check is the one that decides
# whether two surfaces are the same shape, whatever the mix of radius, conic and polynomial terms.
TOLERANCE = {
    "radius_rel": 1e-4,       # |dR| / |R|
    "thickness_mm": 1e-3,
    "conic": 1e-4,
    "asphere_rel": 1e-6,      # each coefficient, relative to the larger of the two
    "sag_mm": 1e-5,           # largest sag difference over the surface's semi-diameter (10 nm)
    "diameter_mm": 0.01,
    "index": 1e-4,            # a model glass given as a number
}


def _sag(radius: float, conic: float, asphere, r: float) -> float:
    c = 0.0 if math.isinf(radius) else 1 / radius
    z = c * r * r / (1 + math.sqrt(max(0.0, 1 - (1 + conic) * c * c * r * r)))
    return z + sum(a * r ** (4 + 2 * i) for i, a in enumerate(asphere))


def _row(field_name, record, file, difference, tolerance, agrees, **extra) -> dict:
    return {"field": field_name, "record": _plain(record), "file": _plain(file),
            "difference": None if difference is None else float(f"{difference:.6g}"),
            "tolerance": tolerance, "agrees": bool(agrees), **extra}


def _cylinder_rows(opt: dict, lens: dict) -> list[dict]:
    """Whether record and file agree that the lens is cylindrical, toroidal or round (its turn about the axis is
    placement, not compared); no row where both are round."""
    toroid = any(isinstance(opt.get(k), list) for k in ("r1", "r2"))
    rec = "toroidal" if toroid else ("cylindrical" if "cylinder_deg" in opt else "round (surfaces of revolution)")
    fil = ("toroidal" if lens.get("toroid") else
           "cylindrical" if lens.get("cylinder") else "round (surfaces of revolution)")
    if rec == fil == "round (surfaces of revolution)":
        return []
    return [_row("optical.cylinder_deg", rec, fil, None, "same shape", rec == fil)]


def _radius_rows(key: str, rr, rf, tol: float) -> list[dict]:
    """A face's radius in record and file; a toroidal face's ([radius_x, radius_y]) one row a radius."""
    if isinstance(rr, list) or isinstance(rf, list):
        a = [float(v) for v in rr] if isinstance(rr, list) else [float(rr)] * 2
        b = [float(v) for v in rf] if isinstance(rf, list) else [float(rf)] * 2
        return [row for j in range(2) for row in _radius_rows(f"{key}[{j}]", a[j], b[j], tol)]
    rr = float(rr)
    if math.isinf(rr) or math.isinf(rf):
        return [_row(key, rr, rf, None if math.isinf(rr) and math.isinf(rf) else math.inf, f"{tol:g} relative",
                     math.isinf(rr) and math.isinf(rf))]
    d = rr - rf
    return [_row(key, rr, rf, d, f"{tol:g} relative", abs(d) <= tol * abs(rf))]


def _compare(opt: dict, mech: dict, lens: dict) -> list[dict]:
    t = TOLERANCE
    rows = _cylinder_rows(opt, lens)
    for i in (1, 2):
        rows += _radius_rows(f"optical.r{i}", opt.get(f"r{i}", math.inf), lens[f"r{i}"], t["radius_rel"])
    rt = float(opt["thickness"])
    rows.append(_row("optical.thickness", rt, lens["thickness"], rt - lens["thickness"], t["thickness_mm"],
                     abs(rt - lens["thickness"]) <= t["thickness_mm"]))
    for i in (1, 2):
        kr, kf = float(opt.get(f"conic{i}", 0.0)), lens[f"conic{i}"]
        if kr or kf:
            rows.append(_row(f"optical.conic{i}", kr, kf, kr - kf, t["conic"], abs(kr - kf) <= t["conic"]))
        ar, af = list(opt.get(f"asphere{i}", []) or []), lens[f"asphere{i}"]
        for j in range(max(len(ar), len(af))):
            a = ar[j] if j < len(ar) else 0.0
            b = af[j] if j < len(af) else 0.0
            scale = max(abs(a), abs(b))
            rows.append(_row(f"optical.asphere{i}[{j}] (A{4 + 2 * j})", a, b, a - b, f"{t['asphere_rel']:g} relative",
                             scale == 0 or abs(a - b) <= t["asphere_rel"] * scale))
        # The shape itself: largest sag difference out to where light passes (the record's clear aperture, else its
        # diameter). Different coefficient sets can make the same surface; this says whether they do.
        h = float(opt.get("clear_aperture") or mech.get("diameter") or (opt.get("size") or [0])[0]) / 2
        if h > 0:
            # a toroidal face by its profile (its first radius); the radius of rotation has its own row above
            rec = (float(_first(opt.get(f"r{i}", math.inf))), float(opt.get(f"conic{i}", 0.0)), ar)
            fil = (_first(lens[f"r{i}"]), lens[f"conic{i}"], af)
            d = max((abs(_sag(*rec, h * k / 100) - _sag(*fil, h * k / 100)) for k in range(101)), default=0.0)
            rows.append(_row(f"surface{i}.sag", "record", "file", d, t["sag_mm"], d <= t["sag_mm"],
                             over_semi_diameter_mm=h, note="largest sag difference (mm) out to this radius"))
    mat, known = glass_name(lens["material"]) if not _model_glass(lens) else (lens["material"], True)
    rm = opt.get("material")
    if isinstance(rm, (int, float)) and _model_glass(lens):
        nd = _model_glass(lens)[0]
        rows.append(_row("optical.material", rm, nd, rm - nd, t["index"], abs(rm - nd) <= t["index"],
                         note="model glass: index nd in the file"))
    else:
        rows.append(_row("optical.material", rm, lens["material"], None, "same glass",
                         _same_glass(rm, mat) or _same_glass(rm, lens["material"]),
                         engine_name=mat, known_to_engine=known))
    return rows + _outline_rows(opt, mech, lens)


def _first(r):
    return r[0] if isinstance(r, list) else r


def _model_glass(lens: dict):
    return lens.get("glass_index")


def _compare_group(opt: dict, mech: dict, group: dict) -> list[dict]:
    """A cemented record (radii, thicknesses, materials) against a cemented group of a file, face by face."""
    t = TOLERANCE
    rows = _cylinder_rows(opt, group)
    rr, rt, rm = list(opt.get("radii") or []), list(opt.get("thicknesses") or []), list(opt.get("materials") or [])
    if not rr:
        return [_row("optical.radii", "one glass (r1, r2)", f"{len(group['materials'])} cemented glasses", None,
                     "same number of glasses", False)]
    rows.append(_row("optical.materials (count)", len(rm), len(group["materials"]), len(rm) - len(group["materials"]),
                     "same number of glasses", len(rm) == len(group["materials"])))
    for i, (a, b) in enumerate(zip(rr, group["radii"]), 1):
        a = float(a)
        if math.isinf(a) or math.isinf(b):
            both = math.isinf(a) and math.isinf(b)
            rows.append(_row(f"optical.radii[{i}]", a, b, None if both else math.inf, f"{t['radius_rel']:g} relative", both))
        else:
            rows.append(_row(f"optical.radii[{i}]", a, b, a - b, f"{t['radius_rel']:g} relative",
                             abs(a - b) <= t["radius_rel"] * abs(b)))
        h = float(opt.get("clear_aperture") or mech.get("diameter") or (opt.get("size") or [0])[0]) / 2
        if h > 0:
            d = max((abs(_sag(a, 0.0, (), h * k / 100) - _sag(b, 0.0, (), h * k / 100)) for k in range(101)), default=0.0)
            rows.append(_row(f"surface{i}.sag", "record", "file", d, t["sag_mm"], d <= t["sag_mm"],
                             over_semi_diameter_mm=h, note="largest sag difference (mm) out to this radius"))
    for i, (a, b) in enumerate(zip(rt, group["thicknesses"]), 1):
        rows.append(_row(f"optical.thicknesses[{i}]", float(a), b, float(a) - b, t["thickness_mm"],
                         abs(float(a) - b) <= t["thickness_mm"]))
    for i, (a, b, model) in enumerate(zip(rm, group["materials"], group["glass_indices"]), 1):
        if isinstance(a, (int, float)) and model:
            rows.append(_row(f"optical.materials[{i}]", a, model[0], a - model[0], t["index"],
                             abs(a - model[0]) <= t["index"], note="model glass: index nd in the file"))
        else:
            mat, known = (b, True) if model else glass_name(b)
            rows.append(_row(f"optical.materials[{i}]", a, b, None, "same glass", _same_glass(a, mat) or _same_glass(a, b),
                             engine_name=mat, known_to_engine=known))
    return rows + _outline_rows(opt, mech, group)


def _outline_rows(opt: dict, mech: dict, lens: dict) -> list[dict]:
    """The outline: a round record's diameter against the file's semi-diameter, a rectangular record's size against
    the file's rectangular aperture (SQAP); one of each shape against the other differs."""
    t = TOLERANCE
    if "size" in opt or lens.get("size"):
        rec, fil = opt.get("size"), lens.get("size")
        if rec is None or fil is None:
            return [_row("optical.size", rec if rec is not None else "round", fil if fil is not None else "round",
                         None, "same outline", False)]
        d = max(abs(float(a) - b) for a, b in zip(rec, fil))
        return [_row("optical.size", list(rec), fil, d, t["diameter_mm"], d <= t["diameter_mm"],
                     file_from="rectangular aperture (SQAP)")]
    if lens["diameter"] is not None and "diameter" in mech:
        d = float(mech["diameter"]) - lens["diameter"]
        rows = [_row("mechanical.diameter", mech["diameter"], lens["diameter"], d, t["diameter_mm"],
                     abs(d) <= t["diameter_mm"], file_from=lens["diameter_from"])]
        if "clear_aperture" in lens and "clear_aperture" in opt:
            d = float(opt["clear_aperture"]) - lens["clear_aperture"]
            rows.append(_row("optical.clear_aperture", opt["clear_aperture"], lens["clear_aperture"], d,
                             t["diameter_mm"], abs(d) <= t["diameter_mm"]))
        return rows
    return []


def lens_audit(part_number: str, path: str | Path, element: int | None = None) -> dict:
    """Hold a catalog lens record against a vendor lens file: each number, the record's value, the file's, and
    whether they agree within TOLERANCE. The lens may sit either way round in the file; the orientation that agrees
    best is used and named."""
    record = catalog.load_part(part_number, kind="lens")
    lf = read_lens_file(path)
    el = _pick(lf, element)
    opt, mech = record["optical"], record["mechanical"]
    best: tuple[int, bool, list[dict]] | None = None
    for reverse in (False, True):
        if cemented(el):
            rows = _compare_group(opt, mech, group_numbers(el, reverse))
        elif "radii" in opt:
            rows = [_row("optical.radii", f"{len(opt.get('materials') or [])} cemented glasses", "one glass", None,
                         "same number of glasses", False)]
        else:
            lens = lens_numbers(el, reverse)
            lens["glass_index"] = el.surfaces[0].glass_index
            rows = _compare(opt, mech, lens)
        score = sum(r["agrees"] for r in rows)
        if best is None or score > best[0]:
            best = (score, reverse, rows)
    assert best is not None  # set on the first pass
    _, reverse, rows = best
    differing = [r["field"] for r in rows if not r["agrees"]]
    status = "agrees" if not differing else f"differs: {', '.join(differing)}"
    if el.problems:
        status = ("cannot map: " + "; ".join(f"surface {p['surface']}: {p['problem']}" for p in el.problems)
                  + ("" if not differing else f"; differs: {', '.join(differing)}"))
    return {
        "part_number": record["part_number"],
        "status": status,
        "file": {"path": str(Path(lf.path).resolve()), "format": lf.format, "name": lf.name, "units": lf.units,
                 "wavelength_nm": lf.wavelength_nm, "element": el.label,
                 "orientation": "reversed: the file's last face is the record's r1" if reverse else "as in the file",
                 "surfaces": [s.describe() for s in lf.surfaces]},
        "checks": rows,
        "not_mapped": el.problems + _coatings(el),
        "tolerance": TOLERANCE,
        "summary": {"checks": len(rows), "agree": sum(r["agrees"] for r in rows), "differ": len(differing)},
    }
