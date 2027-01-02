"""Stage local vendor CSV and YAML batches. Never download assets or overwrite an installed part."""

import argparse
import csv
import datetime
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from optomech import scene_from_dict, summarize, trace
from optomech.parts import audit, catalog, vendor
from optomech.scene import _build_element

if __package__:
    from .specialized_parts import SPECIAL_KINDS, SPECIAL_STYLES, validate_specialized
    from .vendor_tables import read_table
else:
    from specialized_parts import SPECIAL_KINDS, SPECIAL_STYLES, validate_specialized
    from vendor_tables import read_table

FOLDERS = {"Thorlabs": "thorlabs", "Edmund Optics": "edmund"}
HOSTS = {"Thorlabs": ("thorlabs.com",), "Edmund Optics": ("edmundoptics.com", "edmundoptics.eu")}
KINDS = {"lens", "objective", "objective_adapter", "cell_adapter", "mirror", "post", "post_holder", "mount", "base", "breadboard", "adapter", "fiber_mount", "fiber_cable"}
PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9_-]+)?")


class UniqueLoader(yaml.SafeLoader):
    """Preserve conflicting fields as import errors instead of silently picking the last value."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return mapping


def filename(number):
    if not isinstance(number, str) or not PART.fullmatch(number) or ".." in number or len(number) > 240:
        raise ValueError("Invalid part number")
    return number.replace("/", "_") + ".yaml"


def check_url(url, supplier):
    parsed = urlsplit(str(url))
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or parsed.port not in (None, 443)
            or re.search(r"[\s\\]", str(url)) or
            not any(host == h or host.endswith("." + h) for h in HOSTS[supplier])):
        raise ValueError(f"Expected an HTTPS {supplier} source URL, got {url!r}")


def check_frame(step):
    for field in ("origin", "x", "z"):
        vec = step[field]
        if not isinstance(vec, list) or len(vec) != 3 or not all(math.isfinite(x) for x in vec):
            raise ValueError(f"Invalid STEP {field}")
    x, z = step["x"], step["z"]
    if max(abs(math.hypot(*v)-1) for v in (x, z)) > 1e-5 or abs(sum(a*b for a, b in zip(x, z))) > 1e-5:
        raise ValueError("STEP axes must be orthogonal unit vectors")


def validate(record, supplier):
    if record["vendor"] != supplier:
        raise ValueError("Wrong vendor")
    if not isinstance(record["description"], str) or not record["description"].strip():
        raise ValueError("Missing description")
    name = filename(record["part_number"])
    # A cell draft has no verification until its glass has passed the optical check.
    candidate = record
    if record["kind"] == "lens" and "cell_thread" in record["mechanical"] and "lens_check" not in record:
        if record["mechanical"].get("step"):
            raise ValueError("Glass-only cell drafts cannot carry an assembly STEP")
        candidate = dict(record, mechanical={k: v for k, v in record["mechanical"].items() if k != "cell_thread"})
    catalog._check(candidate, Path(name))
    source = record["source"]
    if source.get("synthetic"):
        raise ValueError("Generated hardware cannot be imported as vendor data")
    check_url(source.get("url"), supplier)
    datetime.date.fromisoformat(str(source["checked"]))
    if "table_url" in source:
        check_url(source["table_url"], supplier)
    commercial = record.get("commercial", {})
    if "url" in commercial:
        check_url(commercial["url"], supplier)
    kind, m = record["kind"], record["mechanical"]
    if not isinstance(m, dict):
        raise ValueError("Missing mechanical mapping")
    if kind in KINDS and kind in catalog.OPTIC_KINDS:
        optical = record["optical"]
        if kind != "objective" and not {"wavelength_range_nm", "coating_lines_nm"}.intersection(optical):
            raise ValueError("Missing wavelength band")
        if kind == "lens" and not ({"r1", "r2", "thickness", "material"} <= optical.keys()
                                   or {"radii", "thicknesses", "materials"} <= optical.keys()):
            raise ValueError("Missing lens prescription")
        _build_element(dict(catalog.optic_params(record), name="candidate", position=[0, 0, 0], axis=[1, 0, 0]))

    for key in ("screw_tip_diameter", "screw_from_shoulder", "seat_depth",
                "axis_height", "width", "thickness", "length", "diameter", "optic_diameter", "height",
                "bore_depth", "post_diameter", "bore_diameter", "clear_aperture", "pitch", "edge_thickness",
                "min_optic_thickness", "max_optic_thickness", "ring_thickness", "ring_aperture", "shoulder_aperture"):
        if key in m and not catalog._positive_number(m[key]):
            raise ValueError(f"Invalid mechanical.{key}")
    if kind == "breadboard" and (len(m["size"]) != 2 or not all(catalog._positive_number(x) for x in m["size"])
                                or not 0 <= m["hole_inset"] < min(m["size"])/2):
        raise ValueError("Invalid breadboard size or hole inset")
    if kind == "base" and not 0 <= m["reach_min"] <= m["reach_max"] <= m["length"]:
        raise ValueError("Invalid base slot reach")
    if kind == "post_holder" and m["bore_depth"] > m["height"]:
        raise ValueError("Bore exceeds holder height")
    if kind == "mount":
        if not math.isfinite(m.get("post_offset", 0)):
            raise ValueError("Invalid mount post offset")
        if m.get("min_optic_thickness", 0) > m.get("max_optic_thickness", math.inf):
            raise ValueError("Inverted thickness limits")
        if ("ring_thickness" in m or "ring_aperture" in m) and not {
                "ring_thickness", "ring_aperture", "shoulder_x", "shoulder_aperture"} <= m.keys():
            raise ValueError("Incomplete retaining ring geometry")
        if "shoulder_x" in m and ("shoulder_aperture" not in m or not math.isfinite(m["shoulder_x"])
                                  or abs(m["shoulder_x"]) > m["thickness"]/2):
            raise ValueError("Invalid shoulder position or missing aperture")
        if any(not 0 < m[k] < m["optic_diameter"] for k in ("shoulder_aperture", "ring_aperture") if k in m):
            raise ValueError("Contact opening must be smaller than optic diameter")
        if ("screw_tip_diameter" in m) != ("screw_from_shoulder" in m):
            raise ValueError("Incomplete screw contact geometry")
    step = m.get("step")
    if step:
        check_url(step["url"], supplier)
        if all(k in step for k in ("origin", "x", "z")):
            check_frame(step)


def focal_check(record, row):
    """Reproduce the catalog paraxial BFL regression on the candidate before installation."""
    nominal = record.get("nominal", {})
    if not nominal:
        return
    if not {"wavelength_nm", "bfl"} <= nominal.keys():
        row["issues"].append("Incomplete nominal back focal length or reference wavelength")
        return
    tolerance = audit.bfl_tolerance_mm(nominal["bfl"])
    if not catalog._positive_number(nominal["wavelength_nm"]):
        raise ValueError("Invalid reference wavelength")
    optic = catalog.optic_params(record)
    thickness = optic.get("thickness") or sum(optic["thicknesses"])
    scene = scene_from_dict(dict(
        sources=[dict(name="s", type="collimated", position=[0, 0, 0], axis=[1, 0, 0],
                      diameter=.02, wavelength_nm=nominal["wavelength_nm"], rays=50)],
        elements=[dict(optic, name="L", position=[20, 0, 0], axis=[1, 0, 0]),
                  dict(type="detector", name="D", diameter=20, position=[60, 0, 0], axis=[1, 0, 0])]))
    shift = summarize(scene, trace(scene))["detectors"]["D"]["best_focus_shift_mm"]
    error = 40 + shift - thickness/2 - nominal["bfl"]
    if not math.isfinite(error):
        raise ValueError("Invalid back focal length")
    row["bfl_error_mm"] = round(error, 6)
    row["bfl_tolerance_mm"] = tolerance
    if abs(error) > tolerance + 1e-9:
        row["issues"].append(f"Back focal length differs by more than {tolerance:g} mm")
    elif nominal["bfl"] * (nominal["bfl"] + error) < 0:
        row["issues"].append("Back focal length has opposite sign")


def candidates(paths, supplier):
    for path in paths:
        try:
            digest = vendor.file_sha256(path)
            if path.suffix.lower() == ".csv":
                for line, record, issues in read_table(path, supplier):
                    yield path, digest, line, record, issues
            else:
                yield path, digest, 1, yaml.load(path.read_bytes(), Loader=UniqueLoader), []
        except (OSError, UnicodeError, ValueError, csv.Error, yaml.YAMLError) as exc:
            yield path, None, 1, None, [str(exc)]


def without_audit(record):
    m = dict(record["mechanical"])
    if "step" in m:
        m["step"] = {k: v for k, v in m["step"].items() if k != "audit"}
    return dict(record, mechanical=m)


def inspect_exclusion(record, old, measure, row):
    """Recognize only reviewed, unchanged exceptions. Never install them or expose a CAD frame."""
    step = record["mechanical"].get("step", {})
    pn = record["part_number"]
    if record["vendor"] == "Thorlabs" and old and record == old and not row["issues"]:
        with Path(__file__).with_name("thorlabs-exclusions.csv").open(encoding="utf-8") as stream:
            decision = next((r for r in csv.DictReader(stream) if r["part_number"] == pn), None)
        digest = hashlib.sha256(yaml.safe_dump(record, sort_keys=True).encode()).hexdigest()
        if decision and digest == decision["record_sha256"]:
            result = audit._dimensions(record, .05)
            row.update(dimensions=result["status"], unchecked=result["unchecked_fields"],
                       compared=[c["field"] for c in result["checks"]], reason=decision["reason"])
            if not step and result["status"] == "not_recorded":
                return "prescription_only"
            if step and result["status"] in {"differs", "not_measured"}:
                block = step["audit"]
                if "measurement_frame" in block:
                    check_frame(block["measurement_frame"])
                row["step_sha256"] = block["sha256"]
                if measure:
                    if not vendor.step_usable(record) or vendor.file_sha256(vendor.step_path(record)) != block["sha256"]:
                        row["issues"].append("Missing or changed excluded STEP")
                        return "review"
                    row["verification"] = "file hash only"
                return "quarantined"
    row["issues"].append("Missing STEP datum" if step else "Missing STEP source")
    return "review"


def screen_rim(record, row):
    """A rounded or contradictory edge must not drive selection of a holder."""
    m = record["mechanical"]
    if "edge_thickness" not in m or "diameter" not in m:
        return
    el = _build_element(dict(catalog.optic_params(record), name="rim", position=[0, 0, 0], axis=[1, 0, 0]))
    start, end = el.edge.edge_span
    difference = end - start - m["edge_thickness"]
    if abs(difference) > .05 + 1e-9:
        record["nominal"]["edge_thickness"] = m.pop("edge_thickness")
        row["edge_error_mm"] = round(difference, 6)
        record["source"]["note"] = (record["source"].get("note", "") +
            f" Published edge differs from the prescription by {abs(difference):.3f} mm. Verify retention.").strip()


def screen_prescription(record, row, drawings):
    """Trace independently of CAD. Never inherit a submitted verification claim."""
    record.pop("lens_check", None)
    if not record.get("nominal"):
        row["issues"].append("A published BFL and reference wavelength are required")
        return
    focal_check(record, row)
    if row["issues"]:
        return
    if record.get("commercial", {}).get("price_usd") is not None:
        row["issues"].append("Review quote separately before adding priced hardware")
        return
    screen_rim(record, row)
    tier = "prescription"
    source = record["source"]
    if drawings and "drawing_sha256" in source:
        path = drawings / (filename(record["part_number"])[:-5] + ".pdf")
        if path.exists():
            with path.open("rb") as stream:
                if stream.read(5) != b"%PDF-" or vendor.file_sha256(path) != source["drawing_sha256"]:
                    row["issues"].append("Drawing does not match the reviewed PDF")
                    return
            if "edge_thickness" not in record["nominal"]:
                tier = "drawing"
    row["tier"] = tier
    record["lens_check"] = dict(tier=tier, digest=audit.prescription_digest(record),
                                bfl_error_mm=row["bfl_error_mm"], bfl_tolerance_mm=row["bfl_tolerance_mm"])


def inspect(record, supplier, existing, measure, row, *, minimum_tier="step", drawings=None):
    validate(record, supplier)
    pn = record["part_number"]
    old = existing.get(pn.casefold())
    if old and old["vendor"] != supplier:
        raise ValueError(f"Part number belongs to {old['vendor']}")
    step = record["mechanical"].get("step")
    kind = record["kind"]
    style = record["mechanical"].get("style", "ring")
    if kind in SPECIAL_KINDS or (kind == "mount" and style in SPECIAL_STYLES):
        row["issues"].extend(validate_specialized(record))
    elif kind not in KINDS or style != "ring":
        row["issues"].append("Unsupported part or mount style")
        return "review"
    if kind == "objective" and not step:
        row["dimensions"] = "not_recorded"
        if old and record == old and not row["issues"]:
            return "unchanged"
        row["issues"].append("Objective barrel needs independent mechanical review")
        return "changed" if old else "review"
    if kind == "fiber":
        row["dimensions"] = "no_body"
        if old and record != old:
            row["changed_fields"] = sorted(k for k in old.keys() | record.keys() if old.get(k) != record.get(k))
            return "changed"
        if not old:
            row["issues"].append("New fibre needs independent specification review")
        return "review" if row["issues"] else "unchanged"
    if kind == "lens" and not step and (not old or old.get("lens_check")):
        row["dimensions"] = "not_recorded"
        if old and old == record and not drawings and audit.lens_tier(record) in ("prescription", "drawing", "cell"):
            return "unchanged"
        if "cell" in record["mechanical"]:
            row["issues"].append("Mounted assembly requires independent seating verification")
            return "review"
        screen_prescription(record, row, drawings)
        if old:
            return "unchanged" if old == record and not row["issues"] else "changed"
        if row["issues"]:
            return "review"
        if minimum_tier == "step" or (minimum_tier == "drawing" and row["tier"] != "drawing"):
            row["issues"].append(f"Requires {minimum_tier} evidence")
            return "review"
        return "ready"
    if not step or not all(k in step for k in ("origin", "x", "z")):
        if old and without_audit(old) != without_audit(record):
            before, after = without_audit(old), without_audit(record)
            row["changed_fields"] = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
            row["issues"].append("Changed record has no usable STEP frame")
            return "changed"
        return inspect_exclusion(record, old, measure, row)
    if measure and not vendor.has_body(record):
        row["issues"].append("Missing or incomplete cached STEP")
        return "review"
    if step and measure:
        row["verification"] = "fresh measurement"
        prior = step.pop("audit", None)
        try:
            block = audit.measure_record(record)
        finally:
            # A scan uses each part once. Bound memory across a long series of CAD imports.
            vendor._load.cache_clear()
        step["audit"] = block
        row["step_sha256"] = block["sha256"]
        if prior and prior.get("sha256") != block["sha256"]:
            row["issues"].append("STEP revision changed")
    result = audit._dimensions(record, .05)
    row.update(dimensions=result["status"], unchecked=result["unchecked_fields"],
               compared=[c["field"] for c in result["checks"]])
    if result["recorded"]:
        row["step_sha256"] = result["recorded"].get("sha256")
    if old and measure:
        previous = audit.recorded(old)
        if previous and previous.get("sha256") != row.get("step_sha256"):
            row["issues"].append("Cached STEP differs from installed revision")
    if old:
        before, after = without_audit(old), without_audit(record)
        row["changed_fields"] = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        if row["changed_fields"]:
            return "changed"
        if result["status"] != "agrees":
            row["issues"].append(f"STEP dimensions: {result['status']}")
        if row["issues"]:
            return "review"
        return "unchanged"
    if record["kind"] == "lens":
        focal_check(record, row)
    m = record["mechanical"]
    interfaces = {"post": ["stud_thread"], "post_holder": ["base_thread"], "base": ["holder_thread", "table_thread"],
                  "breadboard": ["table_thread"]}
    for key in interfaces.get(record["kind"], []):
        if not m.get(key):
            row["issues"].append(f"Missing {key}")
    if record["kind"] == "mount" and style == "ring" and "shoulder_x" not in m:
        row["issues"].append("Verify the mount shoulder datum and opening")
    if record["kind"] == "post_holder" and not (m.get("bore_diameter") or m.get("post_diameter")):
        row["issues"].append("Missing bore or supported post diameter")
    if "price_usd" in record.get("commercial", {}):
        row["issues"].append("Review quote separately before adding priced hardware")
    if not measure or result["status"] != "agrees":
        row["issues"].append("Needs a fresh passing STEP measurement")
    return "review" if row["issues"] else "ready"


def run(paths, supplier, output, *, measure=False, install=False, minimum_tier="step", drawings=None):
    """Validate every row independently. Lower tiers apply only to new lenses without a STEP."""
    if minimum_tier not in ("prescription", "drawing", "step"):
        raise ValueError("Invalid minimum tier")
    if install and not measure and minimum_tier == "step":
        raise ValueError("--install requires --measure")
    root = catalog.CATALOG_DIR.resolve()
    if output.resolve().is_relative_to(root):
        raise ValueError("Keep the staging directory outside the live catalog")
    if supplier not in FOLDERS:
        raise ValueError("Invalid supplier")
    output.mkdir(parents=True, exist_ok=False)
    installed = {r["part_number"].casefold(): r for r in catalog.list_parts()}
    rows = []
    batch = list(candidates(paths, supplier))
    names = Counter()
    for _, _, _, record, _ in batch:
        if isinstance(record, dict) and isinstance(record.get("part_number"), str):
            names[record["part_number"].replace("/", "_").casefold()] += 1
    folder = root / FOLDERS[supplier]
    occupied = {p.name.casefold() for p in folder.glob("*.yaml")}
    for path, digest, line, record, errors in batch:
        row = dict(input=str(path), sha256=digest, line=line, status="rejected", issues=list(errors))
        rows.append(row)
        if not isinstance(record, dict):
            if not errors:
                row["issues"].append("Expected one YAML part mapping")
            continue
        try:
            pn = record["part_number"]
            name = filename(pn)
            row["part_number"] = pn
            if names[name[:-5].casefold()] != 1:
                raise ValueError("Duplicate batch identifier or target filename")
            if name.casefold() in occupied and pn.casefold() not in installed:
                raise ValueError("Installed filename collision")
            if not errors:
                row["status"] = inspect(record, supplier, installed, measure, row,
                                        minimum_tier=minimum_tier, drawings=drawings)
                if record["kind"] == "lens":
                    row.setdefault("tier", audit.lens_tier(record) if row["status"] in ("ready", "unchanged") else "review")
            else:
                row["status"] = "review"
        except (ValueError, KeyError, TypeError, OSError, AttributeError, ArithmeticError, RuntimeError,
                IndexError, ImportError) as exc:
            row["issues"].append(f"{type(exc).__name__}: {exc}")
        if row["status"] == "ready":
            try:
                catalog._check(record, Path(name))
            except catalog.CatalogError as exc:
                row["status"] = "rejected"
                row["issues"].append(str(exc))
        if row["status"] == "rejected":
            continue
        dest = output / row["status"] / name
        dest.parent.mkdir(exist_ok=True)
        data = yaml.safe_dump(record, sort_keys=False, allow_unicode=True, width=110).encode()
        dest.write_bytes(data)
        row.update(candidate=str(dest.relative_to(output)), candidate_sha256=hashlib.sha256(data).hexdigest())
        if install and row["status"] == "ready":
            folder.mkdir(parents=True, exist_ok=True)
            if folder.resolve().parent != root:
                raise ValueError("Unexpected vendor directory")
            # Same-directory hard link publishes a whole file, never replacing a concurrent addition.
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
                tmp.write(data)
            scratch = Path(tmp.name)
            try:
                (folder / name).hardlink_to(scratch)
                row["status"] = "installed"
            except OSError as exc:
                row["issues"].append(str(exc))
                row["status"] = "rejected"
            finally:
                scratch.unlink()
    if install:
        catalog._records.cache_clear()
    report = dict(vendor=supplier, counts=dict(Counter(r["status"] for r in rows)), rows=rows)
    (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--vendor", choices=FOLDERS, required=True)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--measure", action="store_true", help="recheck against cached STEP geometry")
    parser.add_argument("--minimum-tier", choices=("prescription", "drawing", "step"), default="step",
                        help="allow non-STEP lenses at this evidence level or above")
    parser.add_argument("--drawings", type=Path, help="reviewed drawing PDFs named by part number")
    parser.add_argument("--install", action="store_true", help="add only ready new records to the working tree")
    args = parser.parse_args()
    paths = []
    for src in args.inputs:
        if src.is_dir():
            paths.extend(sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".yaml", ".yml")))
        elif src.suffix.lower() in (".csv", ".yaml", ".yml"):
            paths.append(src)
        else:
            parser.error(f"Expected a CSV, YAML or directory: {src}")
    if not paths:
        parser.error("No source files")
    try:
        result = run(paths, args.vendor, args.output, measure=args.measure, install=args.install,
                     minimum_tier=args.minimum_tier, drawings=args.drawings)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["counts"], sort_keys=True))
    return 1 if not result["rows"] or "rejected" in result["counts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
