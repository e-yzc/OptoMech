# /// script
# requires-python = ">=3.12"
# dependencies = ["openpyxl>=3.1", "PyYAML>=6"]
# ///
"""Stage spherical singlets from product metadata. No STEP, drawing or design files are fetched.

For Edmund pass one or more unmodified family export spreadsheets named FAMILYID.xlsx
next to the corresponding FAMILYID-grid.html snapshots. Pass --fetch-edmund and the
grid HTML paths instead to fetch missing XLSX exports. Thorlabs inputs are CSV snapshots
from discover_thorlabs.py. Only matching, independently audited A/B variants may supply
geometry. With --mounted, match a threaded cell to its exact bare lens instead.
Existing catalog parts and more complete drafts are preserved.
Run ingest_catalog.py separately to verify drafts.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import math
import re
import sys
import time
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import yaml

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optomech.parts import audit, vendor

EO = "https://www.edmundoptics.eu"
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
CATALOG = Path(__file__).resolve().parents[1] / "optomech/parts/catalog"


def export_url(family: str) -> str:
    return f"{EO}/Catalog/productfamily/exportproductgridtoexcel?productFamilyID={family}&filterSelections="


def fetch_table(grid: Path) -> Path:
    """Cache the vendor export beside a discovered grid. Existing files are reused."""
    match = re.fullmatch(r"(\d+)-grid\.html", grid.name)
    if not match or not grid.is_file():
        raise ValueError(f"Expected FAMILYID-grid.html, got {grid}")
    path = grid.with_name(match[1]+".xlsx")
    if path.exists():
        return path
    time.sleep(.7)
    req = urllib.request.Request(export_url(match[1]), headers={"User-Agent": "OptoMech lens catalog discovery"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024 or not zipfile.is_zipfile(BytesIO(data)):
        raise ValueError(f"{grid}: invalid or oversized Edmund export")
    with zipfile.ZipFile(BytesIO(data)) as workbook:
        if "xl/workbook.xml" not in workbook.namelist():
            raise ValueError(f"{grid}: expected an XLSX workbook")
    tmp = path.with_suffix(".xlsx.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def number(value: str) -> float:
    """Read a metric nominal only, rejecting ranges, unknown units and placeholders."""
    m = re.fullmatch(fr"({NUMBER})(?:\s*(?:±\s*{NUMBER}|\+{NUMBER}/-{NUMBER}|@\s*{NUMBER}\s*(?:nm|µm)))?", value)
    if not m or not math.isfinite(result := float(m[1])):
        raise ValueError(f"invalid dimension {value!r}")
    return result


def edmund_record(row: dict[str, str], *, product: str, family: str, digest: str, checked: str) -> dict:
    """Map vendor radius conventions into the tracer, with the first curved face forward."""
    sku, shape = row["Stock Number"], row["Type"]
    if not re.fullmatch(r"\d{2,3}-\d{3}", sku) or not family.isdigit():
        raise ValueError("invalid stock number or family ID")
    if not re.fullmatch(r"/p/[a-zA-Z0-9_-]+/[0-9]+/", product):
        raise ValueError("missing product link")
    if shape in ("Double-Convex Lens", "Double-Concave Lens"):
        r1 = number(row["Radius R1=-R2 (mm)"])
        r2 = -r1
    elif shape in ("Plano-Convex Lens", "Plano-Concave Lens"):
        r1, r2 = number(row["Radius R1 (mm)"]), math.inf
    elif shape == "Meniscus Lens":
        r1, r2 = number(row["Radius R1 (mm)"]), number(row["Radius R2 (mm)"])
        if r1*r2 <= 0:
            raise ValueError("invalid meniscus radii")
    else:
        raise ValueError("unsupported lens type")
    if shape != "Meniscus Lens" and (r1 == 0 or ("Convex" in shape) != (r1 > 0)):
        raise ValueError("inconsistent surface sign")
    glass = row["Substrate"]
    if glass in ("Fused Silica (Corning 7980)", "Fused Silica"):
        glass = "FUSED_SILICA"
    glass = {"Calcium Fluoride (CaF2)": "CaF2", "Germanium (Ge)": "Ge"}.get(glass, glass)
    coating = row["Coating"]
    band = re.fullmatch(fr"({NUMBER})\s*-\s*({NUMBER})", row["Wavelength Range (nm)"])
    if not band or not (0 < float(band[1]) < float(band[2])) or not coating or not glass:
        raise ValueError("incomplete glass, coating or wavelength band")
    d, t, et, ca = (number(row[k+" (mm)"]) for k in ("Dia.", "CT", "ET", "CA"))
    if min(t, et, ca) <= 0 or ca > d or min(abs(r1), abs(r2)) < d/2:
        raise ValueError("invalid lens dimensions")
    reference = row.get("Focal Length Specification Wavelength (nm)") or row.get("DWL (nm)")
    wavelengths = {number(reference)} if reference else set()
    efl, bfl = (number(row[k+" (mm)"]) for k in ("EFL", "BFL"))
    for k in ("EFL (mm)", "BFL (mm)"):
        if "@" in row[k]:
            annotation = row[k].split("@")[1].strip()
            wavelengths.add(number(annotation[:-2].strip()) * (1000 if annotation.endswith("µm") else 1))
    if len(wavelengths) != 1:
        raise ValueError("missing or conflicting reference wavelength")
    wl = wavelengths.pop()
    if wl <= 0 or not efl:
        raise ValueError("missing reference wavelength or focal length")
    table = export_url(family)
    note = f"Edmund family {family}, stock {sku}. Radii, apertures, thicknesses and reference focal lengths from export."
    if coating.casefold() != "uncoated":
        note += " Coating is identified by band only. Per-surface AR losses are not specified in this model."
    return dict(part_number=sku, vendor="Edmund Optics", description=row["Title"], kind="lens",
                optical=dict(wavelength_range_nm=list(map(float, band.groups())), coating=coating,
                             r1=r1, r2=r2, thickness=t, material=glass, clear_aperture=ca),
                mechanical=dict(diameter=d, edge_thickness=et),
                nominal=dict(wavelength_nm=wl, efl=efl, bfl=bfl),
                commercial=dict(url=EO+product, checked=checked),
                source=dict(url=EO+product, checked=checked, table_url=table, table_sha256=digest, note=note))


def edmund_rows(path: Path):
    from openpyxl import load_workbook

    html = path.with_name(path.stem+"-grid.html").read_text(encoding="utf-8")
    links = {pn: url for url, pn in re.findall(r'<a href="(/p/[^"]+)"[^>]*>#([\d-]+)</a>', html)}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        header = next(rows)
        for cells in rows:
            row = {str(k).strip(): str(v).strip() for k, v in zip(header, cells) if v is not None}
            sku = row.get("Stock Number", "")
            yield sku, row, links.get(sku, ""), digest
    finally:
        book.close()


# The same mechanical envelope is not proof of a coating variant's prescription.
# Require two independent measured SKUs with identical optical prescriptions.
FAMILIES = {"LA": ("plano_convex", "Plano-Convex"), "LB": ("double_convex", "Bi-Convex"),
            "LC": ("plano_concave", "Plano-Concave"), "LD": ("double_concave", "Bi-Concave")}
LINES = {"633": (633,), "780": (780,), "YAG": (532, 1064)}
BANDS = {"AB": (400, 1100), "C": (1050, 1700), "D": (1650, 3000)}


def thorlabs_record(row: dict[str, str], donors: list[dict]) -> dict:
    """Stage inferred bare lens geometry. Never transfer SKU-specific CAD or audit data."""
    sku, description = row["part_number"], row["description"]
    base, _, coat = sku.partition("-")
    if (not re.fullmatch(r"L[ABCD]\d{4}", base) or coat not in (*BANDS, *LINES)
            or row["vendor"] != "Thorlabs" or row["mounted"].lower() != "false"
            or row["product_url"] != "https://www.thorlabs.com/item/"+sku):
        raise ValueError("unsupported variant")
    family, shape = FAMILIES[base[:2]]
    if (row["family"] != family or f"N-BK7 {shape} Lens" not in description
            or re.search("mount|thread", description, re.I)):
        raise ValueError("inconsistent lens family or housing")
    match = re.search(r'Ø(1/2|1|2)"', description)
    focal = re.search(fr"\bf\s*=\s*({NUMBER})\s*mm", description)
    band = re.search(fr"AR(?:C| Coating| Coated):\s*({NUMBER})\s*-\s*({NUMBER})\s*(nm|µm)", description)
    line = re.search(r"(\d+(?:/\d+)?) nm V-Coat$", description)
    if not (match and focal):
        raise ValueError("missing variant diameter, focal length or band")
    diameter = {"1/2": 12.7, "1": 25.4, "2": 50.8}[match[1]]
    if coat in LINES:
        if band or not line or tuple(map(int, line[1].split("/"))) != LINES[coat]:
            raise ValueError("laser line mismatch")
    else:
        if not band or line:
            raise ValueError("missing coating band")
        scale = 1000 if band[3] == "µm" else 1
        if (scale*float(band[1]), scale*float(band[2])) != BANDS[coat]:
            raise ValueError("coating band mismatch")
    skus = [base+"-A", base+"-B"]
    if [d["part_number"] for d in donors] != skus:
        raise ValueError("need both original A and B variants")
    optical = {}
    references = []
    for d in donors:
        o, m = d["optical"], d["mechanical"]
        if (d["vendor"] != "Thorlabs" or d["kind"] != "lens" or o["material"] != "N-BK7"
                or m["diameter"] != diameter or d["source"].get("geometry_from")
                or m["step"]["audit"]["status"] != "agrees"
                or m["step"]["audit"]["record"] != vendor.record_digest(d)):
            raise ValueError("unsupported or unverified donor")
        geom = {key: o[key] for key in ("material", "r1", "r2", "thickness", "clear_aperture")}
        if optical and optical != geom:
            raise ValueError("disagreeing optical prescriptions")
        optical = geom
        references.append(m["step"]["audit"]["sha256"])
    nominal = donors[0]["nominal"]
    if (references[0] == references[1] or nominal != donors[1]["nominal"]
            or not math.isclose(nominal["efl"], float(focal[1]), rel_tol=.01)
            or not nominal["bfl"] or not nominal["wavelength_nm"]):
        raise ValueError("inconsistent focal or CAD evidence")
    if coat in LINES:
        optical.update(coating=f"{coat} V-Coat", coating_lines_nm=list(LINES[coat]))
    else:
        optical.update(coating=f"{coat} broadband AR", wavelength_range_nm=list(BANDS[coat]))
    checked = datetime.date.fromisoformat(row["checked"]).isoformat()
    url = row["product_url"]
    specification = "coating lines" if coat in LINES else "coating band"
    note = (f"Geometry and nominal EFL/BFL inferred from matching {skus[0]} and {skus[1]} prescriptions. "
            f"The target listing confirms shape, substrate, diameter, nominal focal length and {specification}. "
            "Check the target drawing before assembly. Per-surface coating losses are omitted.")
    return dict(part_number=sku, vendor="Thorlabs", description=description, kind="lens",
                optical=optical, mechanical=dict(diameter=diameter), nominal=nominal,
                commercial=dict(url=url, checked=checked),
                source=dict(url=url, checked=checked, geometry_from=skus, note=note))


def thorlabs_mounted_record(row: dict[str, str], donor: dict) -> dict:
    """Map a threaded singlet to the exact bare optic. The cell is not modeled."""
    sku, description = row["part_number"], row["description"]
    bare = sku.removesuffix("-ML")
    if (not re.fullmatch(r"L[AC]\d{4}(?:-(?:A|B|AB|C))?-ML", sku)
            or row["mounted"].lower() != "true" or row["vendor"] != "Thorlabs"
            or row["product_url"] != "https://www.thorlabs.com/item/"+sku):
        raise ValueError("unsupported mounted variant")
    spec = re.fullmatch(fr'Ø(1/2|1|2)" N-BK7 (Plano-Convex|Plano-Concave) Lens, '
                        fr'(SM05|SM1|SM2)-Threaded Mount, f = ({NUMBER}) mm, '
                        r'(?:Uncoated|ARC: (\d+)\s*-\s*(\d+) nm)', description)
    if not spec or (row["family"], spec[2]) != FAMILIES[bare[:2]]:
        raise ValueError("missing or inconsistent glass, shape or thread")
    d, thread = {"1/2": (12.7, "SM05"), "1": (25.4, "SM1"), "2": (50.8, "SM2")}[spec[1]]
    o, m, nominal = donor["optical"], donor["mechanical"], donor["nominal"]
    if (donor["vendor"] != "Thorlabs" or donor["part_number"] != bare or donor["kind"] != "lens"
            or m.get("cell_thread") or m["diameter"] != d or spec[3] != thread
            or o["material"] != "N-BK7" or o["r2"] != math.inf
            or (o["r1"] > 0) != (spec[2] == "Plano-Convex")
            or not math.isclose(nominal["efl"], float(spec[4]), rel_tol=.01)
            or not nominal["bfl"] or not nominal["wavelength_nm"]
            or audit.lens_tier(donor) not in {"prescription", "drawing", "step"}):
        raise ValueError("unverified or incompatible bare lens")
    if spec[5]:
        band = [int(spec[5]), int(spec[6])]
        if "-" not in bare or o["coating"].casefold() == "uncoated" or o["wavelength_range_nm"] != band:
            raise ValueError("coating band mismatch")
    elif "-" in bare or o["coating"].casefold() != "uncoated":
        raise ValueError("expected uncoated lens")
    checked = datetime.date.fromisoformat(row["checked"]).isoformat()
    url = row["product_url"]
    note = (f"Prescription, glass diameter, clear aperture and nominal focal data inferred from {bare}. "
            f"The listing specifies a {thread} threaded cell. Its shape, seating position and clipping "
            "are not modeled. Per-surface coating losses are omitted.")
    optical = {k: o[k] for k in ("material", "r1", "r2", "thickness", "clear_aperture", "coating", "wavelength_range_nm")}
    return dict(part_number=sku, vendor="Thorlabs", description=description, kind="lens",
                optical=optical, mechanical=dict(diameter=d, cell_thread=thread), nominal=nominal,
                commercial=dict(url=url, checked=checked),
                source=dict(url=url, checked=checked, geometry_from=[bare], note=note))


def thorlabs_drafts(path: Path, out: Path, mounted: bool):
    pattern = r"L[AC]\d{4}(?:-(?:A|B|AB|C))?-ML" if mounted else r"L[ABCD]\d{4}-(AB|C|D|633|780|YAG)"
    folder = CATALOG / "thorlabs"
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sku = row["part_number"]
            if not re.fullmatch(pattern, sku):
                continue
            dest = out / (sku+".yaml")
            if (folder / dest.name).exists() or dest.exists():
                continue
            try:
                if mounted:
                    donor = yaml.safe_load((folder / (sku.removesuffix("-ML")+".yaml")).read_text())
                    record = thorlabs_mounted_record(row, donor)
                else:
                    donors = [yaml.safe_load((folder / (sku.split("-")[0]+suffix+".yaml")).read_text())
                              for suffix in ("-A", "-B")]
                    record = thorlabs_record(row, donors)
            except (KeyError, ValueError, FileNotFoundError) as exc:
                print(f"{path.name} {sku}: review {exc}")
                continue
            dest.write_text(yaml.safe_dump(record, sort_keys=False, width=110, allow_unicode=True), encoding="utf-8")
            count += 1
    print(f"{path.name}: {count} new drafts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checked", type=datetime.date.fromisoformat,
                        help="Edmund verification date (YYYY-MM-DD), defaults to the workbook date")
    parser.add_argument("--fetch-edmund", action="store_true", help="Fetch missing XLSX metadata for input grids")
    parser.add_argument("--mounted", action="store_true", help="Stage threaded Thorlabs singlets from verified bare lenses")
    args = parser.parse_args()
    if args.mounted and (args.fetch_edmund or any(path.suffix.lower() != ".csv" for path in args.tables)):
        parser.error("--mounted requires a Thorlabs CSV")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.tables:
        if path.suffix.lower() == ".csv":
            thorlabs_drafts(path, args.out, args.mounted)
            continue
        if args.fetch_edmund:
            path = fetch_table(path)
        checked = args.checked or datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.UTC).date()
        count = 0
        for sku, row, product, digest in edmund_rows(path):
            try:
                record = edmund_record(row, product=product, family=path.stem,
                                       digest=digest, checked=checked.isoformat())
            except (KeyError, ValueError) as exc:
                print(f"{path.name} {sku}: review {exc}")
                continue
            dest = args.out / (sku + ".yaml")
            if (CATALOG / "edmund" / dest.name).exists() or dest.exists():
                continue
            dest.write_text(yaml.safe_dump(record, sort_keys=False, width=110), encoding="utf-8")
            count += 1
        print(f"{path.name}: {count} new drafts")


if __name__ == "__main__":
    main()
