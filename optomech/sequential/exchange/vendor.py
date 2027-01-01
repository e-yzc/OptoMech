"""Sequential text files. Reuse the catalog readers for surface units and shape conventions."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

from ...parts import materials
from ...parts.lensfile.codev import _CODEV_ASPH, _codev_tokens
from ...parts.lensfile.lenses import glass_name, read_lens_file
from ...parts.lensfile.model import MIRROR_PROBLEM, _decode
from ...parts.lensfile.zemax import _UNIT_MM, _ZEMAX_TYPES, _zemax_text
from ...scene.values import SceneError
from .materials import _LEGACY, qualified_glass, vendor_glass, zemax_glass
from .model import Face, System

_ZMX = set(
    """VERS MODE NAME NOTE UNIT ENPD GCAT FTYP XFLN YFLN FWGN WAVM WAVL WAVN PWAV SURF TYPE STOP
SCBD CURV DISZ DIAM CLAP CONI PARM GLAS COAT COMM HIDE MIRR SLAB PFIL MEMA NSCD""".split()
)
_SEQ = set(
    """LEN RDM CUM TITLE TIT DIM EPD WL REF WTW XAN YAN WTF SO SI STO S CIR RDY CUY THI GLA
ASP CON K GO END XDE YDE ADE BDE CDE""".split()
) | set(_CODEV_ASPH)


def read_vendor(path: Path, warnings: list[str]) -> System:
    lens = read_lens_file(path)
    zemax = lens.format == "zemax"
    raw = _zemax_text(path) if zemax else _decode(path.read_bytes())
    rows = [line.split() for line in raw.splitlines() if line.strip()] if zemax else _codev_tokens(raw)
    settings: dict[str, list[str]] = {}
    waves: dict[int, tuple[float, float]] = {}
    apertures = {}
    current = -1
    scale = _UNIT_MM[lens.units]
    params: dict[int, dict[int, float]] = {}
    shifts: dict[int, dict[str, float]] = {}
    breaks: dict[tuple[int, int], Face] = {}
    skipped = set()
    for op, *args in rows:
        op = op.upper()
        if op == "GO" and not zemax:
            break
        if op in (
            "FNUM",
            "OBNA",
            "FNO",
            "NA",
            "NAO",
            "XOB",
            "YOB",
            "XIM",
            "YIM",
            "COA",
            "OBSC",
            "MCON",
            "CONF",
            "PICK",
            "MULT",
            "XDAT",
            "OBDC",
            "APER",
            "ZOOM",
            "ZOO",
            "PRV",
            "TEL",
            "XRI",
            "YRI",
        ):
            raise SceneError(f"unsupported sequential command {op}")
        if op in ("VDXN", "VDYN", "VCXN", "VCYN", "VANN", "VUX", "VUY", "VLX", "VLY"):
            if any(map(float, args)):
                raise SceneError(f"unsupported field vignetting {op}")
            continue
        if zemax and op == "GCAT" and (not args or op in settings):
            raise SceneError("expected one nonempty Zemax catalog list")
        if zemax and op == "SURF":
            current = int(args[0])
        if zemax and op == "PARM":
            params.setdefault(current, {})[int(args[0])] = float(args[1])
        if zemax and op == "SCBD":
            # Explicit before/after coordinate breaks. Reject pickups and reverse-order returns.
            if len(args) != 8 or args[0] not in ("1", "2") or any(map(float, args[1:3])) or current <= 0:
                raise SceneError(f"surface {current}: unsupported SCBD order, pickup or parameters")
            key = current, int(args[0])
            if key in breaks:
                raise SceneError(f"surface {current}: repeated SCBD")
            t = list(map(float, args[3:]))
            breaks[key] = Face(coordinate_break=True, decenter_mm=[t[0] * scale, t[1] * scale], tilt_deg=t[2:])
        if not zemax:
            if op in ("SO", "S", "SI") or re.fullmatch(r"S\d+", op) or op == "STO" and args:
                current += 1
            if op in ("XDE", "YDE", "ADE", "BDE", "CDE"):
                if current < 0 or len(args) != 1:
                    raise SceneError(f"surface {current}: expected one {op} value on a surface")
                shifts.setdefault(current, {})[op] = float(args[0])
        if zemax and op == "CLAP":
            if float(args[0]) or float(args[1]) <= 0 or current < 0:
                raise SceneError("unsupported annular or invalid aperture")
            apertures[current] = float(args[1]) * _UNIT_MM[lens.units]
        if op == "CIR" and len(args) > 1 and args[0].upper() != "CLR":
            raise SceneError("only centered clear circular apertures are supported")
        if op == "STO" and args and re.fullmatch(r"S\d+", args[0], re.I):
            raise SceneError("use STO on the stop surface")
        if op == "WAVM":
            waves[int(args[0])] = (float(args[1]) * 1000, float(args[2]) if len(args) > 2 else 1.0)
        if op not in (_ZMX if zemax else _SEQ) and not re.fullmatch(r"S\d+", op):
            skipped.add(op)
        settings[op] = args
    messages = ["unmapped commands: " + ", ".join(sorted(skipped))] if skipped else []
    warnings.extend(messages)
    if "FTYP" in settings and int(settings["FTYP"][0]) != 0:
        raise SceneError("only angular fields are supported")

    if len(settings.get("FTYP", [])) > 1 and int(settings["FTYP"][1]):
        raise SceneError("telecentric object space is unsupported")

    def vector(key):
        return list(map(float, settings.get(key, [])))

    if zemax and waves:
        count = int(settings["FTYP"][3]) if len(settings.get("FTYP", [])) >= 4 else max(waves)
        if count < 1 or count > len(waves):
            raise SceneError("incomplete Zemax wavelength table")
        wavelengths, weights = map(list, zip(*(waves[i] for i in range(1, count + 1))))
    else:
        wavelengths = [1000 * v for v in vector("WAVL")] if zemax else vector("WL")
        weights = vector("WAVN" if zemax else "WTW")
    xs, ys = (vector("XFLN"), vector("YFLN")) if zemax else (vector("XAN"), vector("YAN"))
    n = max(len(xs), len(ys), 1)
    if len(settings.get("FTYP", [])) >= 3 and int(settings["FTYP"][2]) != n:
        raise SceneError("incomplete Zemax field table")
    fields = [[x, y] for x, y in zip(xs or [0.0] * n, ys or [0.0] * n, strict=True)]
    pupil = vector("ENPD" if zemax else "EPD")
    catalogs = [key.upper() for key in settings.get("GCAT", [])]
    faces = []
    if lens.surfaces[0].kind != "object" or lens.surfaces[-1].kind != "image":
        raise SceneError("expected explicit object and image surfaces")
    for i, s in enumerate(lens.surfaces):
        problems = list(s.unsupported)
        is_break = s.kind == "COORDBRK"
        mirror = s.glass == "MIRROR"
        shift = shifts.get(i, {})
        for shift_key in shift:
            problems = [p for p in problems if not p.endswith(f"({shift_key})")]
        if mirror:
            problems = [p for p in problems if p != MIRROR_PROBLEM]
        if (i, 1) in breaks or (i, 2) in breaks:
            problems = [p for p in problems if p != "tilt or decentre (SCBD)"]
        xy = [shift.get(k, 0.0) * scale for k in ("XDE", "YDE")]
        angles = [shift.get(k, 0.0) for k in ("ADE", "BDE", "CDE")]
        if is_break:
            problems = [p for p in problems if p != _ZEMAX_TYPES["COORDBRK"]]
            parms = params.get(i, {})
            if any(value for n, value in parms.items() if n not in range(1, 6)):
                raise SceneError(f"surface {i}: unsupported coordinate break order or parameters")
            xy = [parms.get(j, 0.0) * scale for j in (1, 2)]
            angles = [parms.get(j, 0.0) for j in (3, 4, 5)]
        if s.index != i or problems or s.cylinder or s.radius_x or s.rect_half or (s.toroid_terms and not is_break):
            raise SceneError(f"surface {s.index}: {', '.join(problems) or 'unsupported shape, aperture or numbering'}")
        glass: str | float | None = None
        abbe = None
        if s.glass_index is not None:
            glass, vd = s.glass_index
            abbe = vd or None
        elif s.glass and not mirror:
            raw_name = s.glass.strip("'\"")
            qualified = qualified_glass(raw_name)
            if qualified is not None:
                if zemax and catalogs and raw_name.upper().rsplit("_", 1)[1] not in catalogs:
                    raise SceneError(f"glass {raw_name} conflicts with Zemax catalogs {catalogs}")
                glass = qualified
            elif zemax:
                token = raw_name if materials.is_known(raw_name) else glass_name(raw_name)[0]
                if token:
                    glass = zemax_glass(token, catalogs)
            else:
                glass = glass_name(raw_name)[0]
                if glass and glass.upper() in _LEGACY:
                    raise SceneError(f"ambiguous CODE V glass {raw_name}, supply a catalog suffix")
        if (i, 1) in breaks:
            faces.append(breaks[i, 1])
        distance = math.inf if not zemax and i == 0 and s.thickness >= 1e17 else s.thickness
        faces.append(
            Face(
                s.radius,
                distance,
                glass,
                apertures.get(i, s.semi_diameter or None),
                s.stop,
                s.conic,
                s.asphere,
                s.comment,
                s.coating or "",
                s.a2,
                mirror=mirror,
                abbe=abbe,
                coordinate_break=is_break,
                decenter_mm=xy,
                tilt_deg=angles,
            )
        )
        if (i, 2) in breaks:
            faces[-1].thickness = 0.0
            faces.append(replace(breaks[i, 2], thickness=distance))
    primary = int(settings.get("PWAV" if zemax else "REF", ["1"])[0])
    if not zemax:
        # CODE V orders wavelengths longest first. Restore the original source
        # order only for our own exports, keeping weights and REF attached.
        order_note = re.search(r"(?m)^! OptoMech wavelength order: ([0-9 ]+)\r?$", raw)
        if order_note:
            order = list(map(int, order_note[1].split()))
            if sorted(order) != list(range(len(wavelengths))) or not 1 <= primary <= len(order):
                raise SceneError("invalid CODE V wavelength order or reference")
            wavelengths = [v for _, v in sorted(zip(order, wavelengths))]
            weights = [w for _, w in sorted(zip(order, weights))]
            primary = order[primary - 1] + 1
        for index, text in re.findall(r"(?m)^ *! OptoMech surface (\d+): (.*)$", raw):
            faces[int(index)].comment = text.rstrip()
    return System(
        lens.name or path.stem,
        pupil[0] * _UNIT_MM[lens.units] if pupil else None,
        wavelengths,
        faces,
        primary,
        weights,
        fields,
        vector("FWGN" if zemax else "WTF"),
        import_warnings=messages,
    )


def _zemax_faces(system: System) -> list[Face]:
    """Bracket individual placements with explicit persistent frame changes."""
    out = []
    for i, s in enumerate(system.surfaces):
        if s.coordinate_break or not s.transformed:
            out.append(s)
            continue
        out.append(Face(coordinate_break=True, decenter_mm=s.decenter_mm, tilt_deg=s.tilt_deg))
        out.append(replace(s, decenter_mm=[0.0, 0.0], tilt_deg=[0.0, 0.0, 0.0], thickness=0.0))
        if i == len(system.surfaces) - 1:
            out[-1].thickness = s.thickness
            break
        # Undo rotations in reverse order, then undo the translation.
        for k in (0, 1, 2):
            if s.tilt_deg[k]:
                undo = Face(coordinate_break=True)
                undo.tilt_deg[k] = -s.tilt_deg[k]
                out.append(undo)
        if any(s.decenter_mm):
            out.append(Face(coordinate_break=True, decenter_mm=[-v for v in s.decenter_mm]))
        out[-1].thickness = s.thickness
    return out


def write_vendor(system: System, zemax: bool) -> str:
    system.require_basic_faces("vendor export")
    if not zemax and any(s.coordinate_break and s.comment for s in system.surfaces):
        raise SceneError("CODE V cannot preserve coordinate break comments")

    def values(nums):
        return " ".join(format(v, ".17g") for v in nums)

    x, y = zip(*system.fields_deg)
    if zemax:
        lines = [
            "VERS 240000 3 0",
            "MODE SEQ",
            f"NAME {system.name}",
            "UNIT MM X W X CM MR CPMM",
            f"FTYP 0 0 {len(x)} {len(system.wavelengths_nm)} 0 0 0",
            "XFLN " + values(x),
            "YFLN " + values(y),
            "FWGN " + values(system.field_weights),
        ]
        catalogs = sorted({s.catalog.upper() for s in system.surfaces if s.catalog})
        if catalogs:
            lines.append("GCAT " + " ".join(catalogs))
        for i, (wave, weight) in enumerate(zip(system.wavelengths_nm, system.wavelength_weights), 1):
            lines.append(f"WAVM {i} {wave / 1000:.17g} {weight}")
        lines.append(f"PWAV {system.primary}")
    else:
        if any(c in system.name for c in "'!;&\""):
            raise SceneError("unsafe CODE V title punctuation")
        order = sorted(range(len(system.wavelengths_nm)), key=lambda i: -system.wavelengths_nm[i])
        lines = [
            "LEN NEW",
            "DIM M",
            "RDM Y",
            f"TITLE '{system.name}'",
            "! OptoMech wavelength order: " + " ".join(map(str, order)),
            "WL " + values(system.wavelengths_nm[i] for i in order),
            "WTW " + values(system.wavelength_weights[i] for i in order),
            f"REF {order.index(system.primary - 1) + 1}",
            "XAN " + values(x),
            "YAN " + values(y),
            "WTF " + values(system.field_weights),
        ]
    if system.entrance_pupil_mm:
        lines.append(("ENPD " if zemax else "EPD ") + str(system.entrance_pupil_mm))
    else:
        raise SceneError("export needs entrance_pupil_mm")
    if not any(s.stop for s in system.surfaces):
        raise SceneError("export needs an explicit aperture stop")
    faces = _zemax_faces(system) if zemax else system.absolute_faces()
    for i, s in enumerate(faces):
        if s.transmittance is not None:
            raise SceneError(f"surface {i}: constant coating data require Optiland JSON or surface YAML")
        if zemax:
            if s.coordinate_break:
                lines.extend([f"SURF {i}", "  TYPE COORDBRK"])
                if s.comment:
                    lines.append(f'  COMM "{s.comment}"')
                lines.extend(f"  PARM {n} {v}" for n, v in enumerate([*s.decenter_mm, *s.tilt_deg], 1))
                lines.append(f"  DISZ {s.thickness}")
                continue
            lines.extend([f"SURF {i}", "  TYPE " + ("EVENASPH" if s.asphere or s.a2 else "STANDARD")])
            if s.comment:
                lines.append(f'  COMM "{s.comment}"')
            if s.stop:
                lines.append("  STOP")
            lines.extend(
                [
                    f"  CURV {1 / s.radius:.17g}",
                    "  DISZ " + ("INFINITY" if math.isinf(s.thickness) else str(s.thickness)),
                ]
            )
            if s.mirror:
                lines.append("  GLAS MIRROR")
            elif isinstance(s.material, str):
                base = vendor_glass(s.material)
                zemax_glass(base, catalogs)
                lines.append(f"  GLAS {base} 0 0 0 0 0 0 0 0 0 0")
            elif s.material is not None:
                lines.append(f"  GLAS ___BLANK 1 0 {s.material} {s.abbe or 0} 0 0 0 0 0 0")
            if s.coating:
                lines.append(f"  COAT {s.coating}")
            if s.semi_diameter:
                lines.append(f'  DIAM {s.semi_diameter} 1 0 0 1 ""')
                lines.append(f"  CLAP 0 {s.semi_diameter}")
            if s.conic:
                lines.append(f"  CONI {s.conic}")
            if s.a2:
                lines.append(f"  PARM 1 {s.a2}")
            lines.extend(f"  PARM {j} {v}" for j, v in enumerate(s.asphere, 2))
        else:
            if s.a2:
                raise SceneError(f"surface {i}: CODE V export cannot represent an A2 term")
            if s.coating or len(s.asphere) > len(_CODEV_ASPH):
                raise SceneError(f"surface {i}: CODE V export cannot map coating or terms above A20")
            tag = "SO" if not i else "SI" if i == len(faces) - 1 else "S"
            radius = 0 if math.isinf(s.radius) else s.radius
            thickness = "1e18" if math.isinf(s.thickness) else str(s.thickness)
            if s.mirror:
                glass = "REFL"
            elif isinstance(s.material, str):
                base = vendor_glass(s.material)
                glass = base.replace("-", "").upper() + "_" + s.catalog.upper() if s.catalog else base
            elif s.material is None:
                glass = ""
            elif s.abbe:
                glass = f"{float(s.material)}:{s.abbe}"
            else:
                raise SceneError(f"surface {i}: CODE V export needs a named glass or Nd and Vd")
            lines.append(f"{tag} {radius} {thickness}" + (f" {glass}" if glass else ""))
            if s.comment:
                lines.append(f"  ! OptoMech surface {i}: {s.comment}")
            if s.stop:
                lines.append("  STO")
            for key, value in zip(("XDE", "YDE", "ADE", "BDE", "CDE"), [*s.decenter_mm, *s.tilt_deg], strict=True):
                if value:
                    lines.append(f"  {key} {value}")
            if s.semi_diameter:
                lines.append(f"  CIR CLR {s.semi_diameter}")
            if s.asphere or s.conic:
                lines.extend(["  ASP" if s.asphere else "  CON", f"  K {s.conic}"])
            lines.extend(f"  {key} {v}" for key, v in zip(_CODEV_ASPH, s.asphere))
    if not zemax:
        lines.append("GO")
    return "\n".join(lines) + "\n"
