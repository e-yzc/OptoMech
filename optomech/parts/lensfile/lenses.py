"""A lens file as lenses: `read_lens_file` (either format, by extension), the engine's names for the file's
glasses, the glass elements of the file (single and cemented) with what the engine cannot represent in them, and
their numbers in the engine's lens terms."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import materials
from .codev import read_codev
from .model import _FLAT, LensFile, LensFileError, Surface
from .zemax import read_zemax

_CATALOG_SUFFIXES = {"SCHOTT", "OHARA", "HOYA", "CDGM", "SUMITA", "HIKARI", "CORNING", "SPECIAL", "INFRARED",
                     "MISC", "NHG", "LZOS", "ARCHER", "HERAEUS", "CORN"}
_SILICA = {"F_SILICA", "SILICA", "FUSEDSILICA", "FUSED_SILICA", "SIO2", "UVFS", "UV_FUSED_SILICA", "HPFS", "CORNING7980",
           "SUPRASIL", "INFRASIL"}


def read_lens_file(path: str | Path) -> LensFile:
    p = Path(path).expanduser()
    if not p.is_file():
        raise LensFileError(f"lens file not found: {path}")
    suffix = p.suffix.lower()
    if suffix in (".zmx", ".zar"):
        return read_zemax(p)
    if suffix in (".seq", ".len"):
        return read_codev(p)
    raise LensFileError(f"{p.name}: give a Zemax .zmx or .zar file or a CODE V .seq file (by its extension)")


# ---------------------------------------------------------------- glass names


def glass_name(name: str | None) -> tuple[str | None, bool]:
    """The engine's name for a file's glass, and whether materials.py knows it. An unknown glass comes back in the
    engine's spelling (N-BK7 for NBK7_SCHOTT), to be added to materials.py or replaced by hand."""
    if name is None:
        return None, True
    raw = name.strip("'\"").strip()
    upper = raw.upper()
    # A catalog-qualified record takes precedence over stripping the
    # suffix, e.g. SF4_HIKARI and SF4_SCHOTT have different dispersions.
    if "_" in upper and materials.is_known(raw) and upper.rsplit("_", 1)[1] in _CATALOG_SUFFIXES:
        return materials.resolve(raw), True
    base = upper
    if "_" in upper and upper.rsplit("_", 1)[1] in _CATALOG_SUFFIXES:
        base = upper.rsplit("_", 1)[0]
    candidates = [raw, upper, base]
    if re.fullmatch(r"[NSLPH][A-Z]{1,4}\d+[A-Z]?", base):  # NBK7 -> N-BK7, SBSL7 -> S-BSL7
        hyphened = base[0] + "-" + base[1:]
        # Not where the glass is known under the plain name: SF5 is SF5, not S-F5 (names match without hyphens).
        if not materials.is_known(hyphened) or materials.resolve(hyphened).upper() == hyphened:
            candidates.append(hyphened)
    if base.replace("-", "_").replace(" ", "_") in _SILICA or base in _SILICA:
        return "FUSED_SILICA", True
    for c in candidates[::-1]:  # the most normalised spelling first
        if materials.is_known(c):
            return materials.resolve(c), True
    return candidates[-1], False


def _same_glass(a, b) -> bool:
    def key(x):
        return str(x).upper().replace("-", "").replace("_", "").replace(" ", "")
    return key(a) == key(b)


# ---------------------------------------------------------------- lens elements in a file


@dataclass
class Element:
    surfaces: list[Surface]          # the two faces (or more for a cemented group)
    problems: list[dict]             # what the engine cannot represent, by surface

    @property
    def label(self) -> str:
        return f"surfaces {self.surfaces[0].index}-{self.surfaces[-1].index}"


def elements(lf: LensFile) -> list[Element]:
    """The glass elements of a file: runs of surfaces from where glass starts to where air resumes."""
    out, inner = [], [s for s in lf.surfaces if s.kind not in ("object", "image")]
    i = 0
    while i < len(inner):
        s = inner[i]
        if not s.glass or s.glass == "MIRROR":
            i += 1
            continue
        run = [s]
        j = i + 1
        while j < len(inner) and inner[j].glass and inner[j].glass != "MIRROR":
            run.append(inner[j])
            j += 1
        if j < len(inner):
            run.append(inner[j])
        elif j < len(lf.surfaces) and lf.surfaces[-1] is not inner[-1]:
            run.append(lf.surfaces[-1])  # glass up to the image surface
        problems = [{"surface": t.index, "problem": p} for t in run for p in t.unsupported]
        problems += [{"surface": t.index, "problem": f"r^2 polynomial term {t.a2:g} (the engine's even asphere starts at r^4)"}
                     for t in run if t.a2]
        if len(run) > 2:  # a cemented group: the engine takes spheres and planes there
            problems += [{"surface": t.index, "problem": "aspheric face in a cemented group (the engine's cemented "
                          "lens has spheres and planes)"} for t in run if t.conic or any(t.asphere)]
            problems += [{"surface": t.index, "problem": "toroidal face in a cemented group (the engine's cemented "
                          "lens has spheres and planes)"} for t in run if t.radius_x is not None]
        if any(t.cylinder for t in run):  # a cylindrical lens: every curved face a cylinder, curved the same way
            problems += [{"surface": t.index, "problem": "a face curved both ways next to a cylinder (the engine's "
                          "cylindrical lens has every curved face a cylinder)"}
                         for t in run if not t.cylinder and t.radius_x is None and not math.isinf(t.radius)
                         and abs(t.radius) <= _FLAT and not any(u.radius_x is not None for u in run)]
        if len(run) < 2:
            problems.append({"surface": s.index, "problem": "glass with no exit surface"})
        out.append(Element(run, problems))
        i = j
    return out


def _pick(lf: LensFile, element: int | None) -> Element:
    found = elements(lf)
    name = Path(lf.path).name
    if not found:
        raise LensFileError(f"{name}: no lens in this file (no surface is followed by glass)")
    if element is None:
        if len(found) > 1:
            listing = "; ".join(f"{i}: {e.label} ({e.surfaces[0].glass})" for i, e in enumerate(found, 1))
            raise LensFileError(f"{name} holds {len(found)} glass elements; choose one with 'element': {listing}")
        return found[0]
    if not 1 <= element <= len(found):
        raise LensFileError(f"{name}: 'element' must be 1 to {len(found)}, got {element}")
    return found[element - 1]


def cemented(el: Element) -> bool:
    return len(el.surfaces) > 2


def _size(faces) -> list[float] | None:
    """A rectangular lens's outline (Zemax SQAP on every face) as the record's optical.size [width, height]: the
    largest half widths, doubled. A cylinder or a toroid has its profile in the file's y-z plane, the lens's local x
    (cylinder_deg 90 turns it up), so its width lies along y; a plain rectangle keeps the file's x first."""
    if not faces or any(s.rect_half is None for s in faces):
        return None
    hx, hy = max(s.rect_half[0] for s in faces), max(s.rect_half[1] for s in faces)
    return [2 * hy, 2 * hx] if any(s.cylinder or s.radius_x is not None for s in faces) else [2 * hx, 2 * hy]


def _diameters(faces: list[Surface]) -> dict:
    """Keep the optical opening separate when the file also gives a physical edge."""
    mech = [s.mech_semi_diameter for s in faces if s.mech_semi_diameter]
    clear = [s.semi_diameter for s in faces if s.semi_diameter]
    if not mech:
        return dict(diameter=2 * max(clear) if clear else None,
                    diameter_from="semi-diameter (DIAM or CIR; may be the clear aperture)" if clear else None)
    result = dict(diameter=2 * max(mech), diameter_from="mechanical semi-diameter (MEMA or CIR EDG)")
    # A catalog lens has one common circular aperture. Per-face ray footprints
    # cannot be used to infer it when they differ.
    if len(clear) == len(faces) and len(set(clear)) == 1 and not _size(faces):
        result["clear_aperture"] = 2 * clear[0]
    return result


def group_numbers(el: Element, reverse: bool = False) -> dict:
    """A cemented group in the engine's terms: radii (every face), thicknesses and materials (every glass), diameter."""
    faces = el.surfaces
    radii = [math.inf if abs(s.radius) > _FLAT else s.radius for s in faces]
    ts, glasses = [s.thickness for s in faces[:-1]], [s.glass for s in faces[:-1]]
    indices = [s.glass_index for s in faces[:-1]]
    if reverse:
        radii, ts, glasses, indices = [-r for r in reversed(radii)], ts[::-1], glasses[::-1], indices[::-1]
    return {"radii": radii, "thicknesses": ts, "materials": glasses, "glass_indices": indices,
            "cylinder": any(s.cylinder for s in faces), "size": _size(faces),
            **_diameters(faces)}


def lens_numbers(el: Element, reverse: bool = False) -> dict:
    """The element in the engine's lens terms: r1, r2, thickness, material, conics, aspheres, diameter. A lens with
    a toroidal face has it as [radius, radius_x] (its profile's in the file's y-z, the lens's local x once turned by
    cylinder_deg 90, and its radius of rotation), and its other curved face, unless a cylinder, as [r, r]."""
    s1, s2 = el.surfaces[0], el.surfaces[-1]
    toroid = any(s.radius_x is not None for s in (s1, s2))

    def radius(s):
        r = math.inf if abs(s.radius) > _FLAT else s.radius
        if not toroid or s.cylinder or (s.radius_x is None and math.isinf(r)):
            return r
        return [r, r if s.radius_x is None else s.radius_x]

    out: dict[str, Any] = {"r1": radius(s1), "r2": radius(s2), "thickness": sum(s.thickness for s in el.surfaces[:-1]),
           "material": s1.glass, "conic1": s1.conic, "conic2": s2.conic,
           "asphere1": list(s1.asphere), "asphere2": list(s2.asphere),
           "cylinder": any(s.cylinder for s in el.surfaces), "toroid": toroid, "size": _size(el.surfaces),
           **_diameters(el.surfaces)}
    if reverse:  # the lens turned around, as scene.py's flip does
        def turned(r):  # a flat face stays .inf
            if isinstance(r, list):
                return [v if math.isinf(v) else -v for v in r]
            return r if math.isinf(r) else -r
        out.update(r1=turned(out["r2"]), r2=turned(out["r1"]), conic1=out["conic2"], conic2=out["conic1"],
                   asphere1=[-a for a in out["asphere2"]], asphere2=[-a for a in out["asphere1"]])
    return out


def _coatings(el: Element) -> list[dict]:
    return [{"surface": s.index, "problem": f"coating {s.coating!r} (the engine models no coatings)"}
            for s in el.surfaces if s.coating and s.coating.strip('"')]
