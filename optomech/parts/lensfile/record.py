"""`lens_record`: a draft catalog record from a lens file, refused where the engine cannot
represent the lens; `record_yaml` writes it in the catalog's own layout and `import_lens` is the command."""

from __future__ import annotations

import datetime
import math
from pathlib import Path

from .. import catalog
from .lenses import Element, _coatings, _pick, cemented, glass_name, group_numbers, lens_numbers, read_lens_file
from .model import LensFile, LensFileError


def _shape(lens: dict) -> str:
    def kind(r, first):
        if math.isinf(r):
            return "plano"
        return "convex" if (r > 0) == first else "concave"
    a, b = kind(_profile(lens["r1"]), True), kind(_profile(lens["r2"]), False)
    aspheric = any(lens[k] for k in ("conic1", "conic2", "asphere1", "asphere2"))
    if a == "plano" and b == "plano":
        shape = "plane-parallel"
    elif "plano" in (a, b):
        shape = "plano-" + (b if a == "plano" else a)
    elif a == b:
        shape = "bi-" + a
    else:
        shape = "meniscus"
    return ("aspheric " if aspheric else "") + shape


def _profile(r):
    """A face's radius, or a toroidal face's profile radius ([radius_x, radius_y]: its first)."""
    return r[0] if isinstance(r, list) else r


def lens_record(path: str | Path, part_number: str | None = None, vendor: str | None = None,
                element: int | None = None, reverse: bool = False) -> tuple[dict, dict]:
    """A draft catalog record from a lens file, and a report of what was and was not carried
    over. Refuses when the lens surfaces use something the engine cannot represent."""
    return _draft(read_lens_file(path), part_number, vendor, element, reverse)


def _draft(lf: LensFile, part_number: str | None, vendor: str | None, element: int | None,
           reverse: bool) -> tuple[dict, dict]:
    el = _pick(lf, element)
    if el.problems:
        raise LensFileError(f"{Path(lf.path).name}, {el.label}: the engine cannot represent "
                            + "; ".join(f"surface {p['surface']}: {p['problem']}" for p in el.problems))
    if cemented(el):
        return _group_record(lf, el, part_number, vendor, reverse)
    lens = lens_numbers(el, reverse)
    if lens["diameter"] is None and lens["size"] is None:
        raise LensFileError(f"{Path(lf.path).name}: no semi-diameter on the lens surfaces (DIAM, MEMA or CIR); "
                            "the record needs mechanical.diameter")
    warnings = []
    glass = el.surfaces[0].glass
    material: float | str | None
    if el.surfaces[0].glass_index:
        material = el.surfaces[0].glass_index[0]
        warnings.append(f"model glass (nd {material:g}, Vd {el.surfaces[0].glass_index[1]:g}): written as a constant "
                        "index; name the real glass from the vendor drawing")
        known = True
    else:
        material, known = glass_name(glass)
        if not known:
            warnings.append(f"glass {glass!r} (as {material!r}) is not in materials.py; "
                            "verify its dispersion before tracing this part")
    pn = part_number or (lf.name.split()[0] if lf.name.strip() else Path(lf.path).stem)
    optical = {"r1": lens["r1"]}
    if lens["conic1"]:
        optical["conic1"] = lens["conic1"]
    if lens["asphere1"]:
        optical["asphere1"] = lens["asphere1"]
    optical["r2"] = lens["r2"]
    if lens["conic2"]:
        optical["conic2"] = lens["conic2"]
    if lens["asphere2"]:
        optical["asphere2"] = lens["asphere2"]
    optical.update(thickness=round(lens["thickness"], 9), material=material)
    if lens["cylinder"] or lens["toroid"]:  # its profile in the file's y-z plane: the lens's up, cylinder_deg 90
        optical["cylinder_deg"] = 90
    size = [round(x, 6) for x in lens["size"]] if lens["size"] else None
    diameter = None if size else round(lens["diameter"], 6)
    if size:
        optical["size"] = size
    elif "clear_aperture" in lens:
        optical["clear_aperture"] = round(lens["clear_aperture"], 6)
    name = Path(lf.path).name
    note = (f"Imported from {name} ({'Zemax' if lf.format == 'zemax' else 'CODE V'}, {el.label}"
            f"{', reversed' if reverse else ''}) by optomech lens-import. "
            f"{_outline_from(size, lens)}. Confirm every number against the vendor drawing, including "
            "clear_aperture, wavelength_range_nm, coating, nominal efl/bfl and mechanical.step, then audit it.")
    if lf.wavelength_nm:
        note += f" The file's primary wavelength is {lf.wavelength_nm:g} nm."
    record = {
        "part_number": pn, "vendor": vendor or "Unknown",
        "description": f"{material if isinstance(material, str) else 'n = ' + format(material, 'g')} "
                       f"{_shape(lens)} {_curved(lens)}lens, {_outline(diameter, size)} "
                       f"(draft from {name})",
        "kind": "lens", "optical": optical, "mechanical": {"diameter": diameter} if diameter else {},
        "source": {"checked": datetime.date.today(), "note": note},
    }
    catalog._check(record, Path(f"{pn}.yaml"))
    _check_geometry(pn, optical, diameter, known)
    not_mapped = _coatings(el)
    report = {"part_number": pn, "file": {"path": str(Path(lf.path).resolve()), "format": lf.format, "name": lf.name,
                                          "units": lf.units, "wavelength_nm": lf.wavelength_nm, "element": el.label,
                                          "glass": glass, "reversed": reverse},
              "not_mapped": not_mapped, "warnings": warnings}
    return record, report


def _group_record(lf: LensFile, el: Element, part_number, vendor, reverse: bool) -> tuple[dict, dict]:
    """The draft record of a cemented group: radii, thicknesses, materials."""
    group = group_numbers(el, reverse)
    name = Path(lf.path).name
    if group["diameter"] is None and group["size"] is None:
        raise LensFileError(f"{name}: no semi-diameter on the lens surfaces (DIAM, MEMA or CIR); "
                            "the record needs mechanical.diameter")
    warnings, mats, all_known = [], [], True
    for glass, model in zip(group["materials"], group["glass_indices"]):
        if model:
            mats.append(model[0])
            warnings.append(f"model glass (nd {model[0]:g}, Vd {model[1]:g}): written as a constant index; name the "
                            "real glass from the vendor drawing")
            continue
        material, known = glass_name(glass)
        mats.append(material)
        if not known:
            all_known = False
            warnings.append(f"glass {glass!r} (as {material!r}) is not in materials.py; "
                            "verify its dispersion before tracing this part")
    pn = part_number or (lf.name.split()[0] if lf.name.strip() else Path(lf.path).stem)
    optical = {"radii": group["radii"], "thicknesses": [round(t, 9) for t in group["thicknesses"]], "materials": mats}
    if group["cylinder"]:  # curved in the file's y-z plane: the lens's up, which cylinder_deg 90 names
        optical["cylinder_deg"] = 90
    size = [round(x, 6) for x in group["size"]] if group["size"] else None
    diameter = None if size else round(group["diameter"], 6)
    if size:
        optical["size"] = size
    elif "clear_aperture" in group:
        optical["clear_aperture"] = round(group["clear_aperture"], 6)
    note = (f"Imported from {name} ({'Zemax' if lf.format == 'zemax' else 'CODE V'}, {el.label}"
            f"{', reversed' if reverse else ''}) by optomech lens-import. "
            f"{_outline_from(size, group)}. Confirm every number against the vendor drawing, including "
            "clear_aperture, wavelength_range_nm, coating, nominal efl/bfl and mechanical.step, then audit it.")
    if lf.wavelength_nm:
        note += f" The file's primary wavelength is {lf.wavelength_nm:g} nm."
    glasses = "/".join(m if isinstance(m, str) else "n = " + format(m, "g") for m in mats)
    record = {
        "part_number": pn, "vendor": vendor or "Unknown",
        "description": f"{glasses} cemented {'cylindrical ' if group['cylinder'] else ''}lens of {len(mats)} glasses, "
                       f"{_outline(diameter, size)} (draft from {name})",
        "kind": "lens", "optical": optical, "mechanical": {"diameter": diameter} if diameter else {},
        "source": {"checked": datetime.date.today(), "note": note},
    }
    catalog._check(record, Path(f"{pn}.yaml"))
    check = dict(optical) if all_known else {**optical, "materials": [1.5 + 0.1 * i for i in range(len(mats))]}
    _check_geometry(pn, check, diameter, True)
    report = {"part_number": pn, "file": {"path": str(Path(lf.path).resolve()), "format": lf.format, "name": lf.name,
                                          "units": lf.units, "wavelength_nm": lf.wavelength_nm, "element": el.label,
                                          "glass": "/".join(group["materials"]), "reversed": reverse},
              "not_mapped": _coatings(el), "warnings": warnings}
    return record, report


def _outline_from(size, numbers: dict) -> str:
    return ("Size from the file's rectangular aperture (SQAP)" if size else
            f"Diameter from the file's {numbers['diameter_from']}")


def _curved(lens: dict) -> str:
    return "toroidal " if lens.get("toroid") else ("cylindrical " if lens["cylinder"] else "")


def _outline(diameter: float | None, size: list[float] | None) -> str:
    return f"{size[0]:g} x {size[1]:g} mm" if size else f"{diameter:g} mm diameter"


def _check_geometry(pn: str, optical: dict, diameter: float | None, known: bool) -> None:
    from ...scene import SceneError, _build_element

    spec = {"name": pn, "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0],
            **({"diameter": diameter} if diameter else {}), **{k: v for k, v in optical.items()}}
    if not known:
        spec["material"] = 1.5  # the glass is reported separately; check the shape
    try:
        _build_element(spec)
    except SceneError as e:
        raise LensFileError(f"the imported lens does not build: {e}") from None


def _yaml_number(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if math.isinf(v):
        return ".inf" if v > 0 else "-.inf"
    s = repr(float(v))
    if "e" in s and "." not in s.split("e")[0]:  # YAML 1.1 reads 1e-06 as text; 1.0e-06 is a number
        m, e = s.split("e")
        s = f"{m}.0e{e}"
    return s


def record_yaml(record: dict) -> str:
    """The record as YAML in the catalog's own layout."""
    import yaml

    def value(v):
        if isinstance(v, (int, float)):
            return _yaml_number(v)
        if isinstance(v, list):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, datetime.date):
            return v.isoformat()
        return yaml.safe_dump(v, default_style=None, width=10_000).strip().removesuffix("\n...").removesuffix("...").strip()

    lines = []
    for key, v in record.items():
        if isinstance(v, dict) and not v:
            lines.append(f"{key}: {{}}")
        elif isinstance(v, dict):
            lines.append(f"{key}:")
            lines += [f"  {k}: {value(x)}" for k, x in v.items()]
        else:
            lines.append(f"{key}: {value(v)}")
    text = "\n".join(lines) + "\n"
    back = yaml.safe_load(text)
    if back != record:  # never write a file that reads back as something else
        raise LensFileError("internal error: the draft record does not read back as written")
    return text


def import_lens(path: str | Path, output: str | Path | None = None, part_number: str | None = None,
                vendor: str | None = None, element: int | None = None, reverse: bool = False,
                force: bool = False) -> dict:
    """`lens_record` as the command line and the MCP tool give it: the report, and the YAML written to `output`
    (or returned as `record_yaml` when there is no output path)."""
    record, report = lens_record(path, part_number=part_number, vendor=vendor, element=element, reverse=reverse)
    text = record_yaml(record)
    report["record"] = json_safe(record)
    if output is None:
        report["record_yaml"] = text
        return report
    target = Path(output).expanduser()
    if target.suffix not in (".yaml", ".yml"):
        raise LensFileError(f"the output path must end in .yaml or .yml, got {str(output)!r}")
    if target.exists() and not force:
        raise LensFileError(f"{target} exists; pass force (--force) to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    report["saved"] = str(target.resolve())
    return report


def json_safe(v):
    if isinstance(v, datetime.date):
        return v.isoformat()
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v
