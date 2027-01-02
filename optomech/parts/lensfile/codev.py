"""The CODE V reader: .seq sequence files."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .model import MIRROR_PROBLEM, LensFile, LensFileError, Surface, _decode, _float, _scale, _trim

_CODEV_DIM = {"M": ("MM", 1.0), "C": ("CM", 10.0), "I": ("IN", 25.4)}  # CODE V DIM: M is millimetres

_CODEV_ASPH = "ABCDEFGHJ"  # r^4 ... r^20
_CODEV_SKIP = {"TITLE", "TIT", "INI", "EPD", "FNO", "NA", "NAO", "XAN", "YAN", "XOB", "YOB", "XIM", "YIM", "WTF", "WTW",
               "VUX", "VLX", "VUY", "VLY", "TEM", "PRE", "SLB", "THC", "CCY", "PIM", "SPH", "CON", "REX", "REY", "CWL", "RDM", "CUM", "LEN", "GO", "ASP", "TYP", "PRV", "END", "SO", "SI", "S", "STO", "CIR",
               "EDG", "HOL", "OBS", "DIM", "WL", "REF", "K", "SCO", "SCC", "CCO", "INT", "ZOO", "POL", "PWL", "COA",
               "APE", "CLA", "COD"} | set(_CODEV_ASPH)
_CODEV_FLAG = {"CYL": "cylinder", "RDX": "toroid (two radii)", "CUX": "toroid (two radii)", "SPS": "special surface",
               "DOE": "diffractive surface", "HOE": "holographic surface", "HCO": "diffractive surface",
               "HWL": "diffractive surface", "GRT": "diffraction grating", "GRO": "diffraction grating",
               "GRS": "diffraction grating", "XDE": "decentre", "YDE": "decentre", "ZDE": "decentre",
               "ADE": "tilt", "BDE": "tilt", "CDE": "tilt", "DEC": "decentre", "REV": "reverse decentre",
               "RET": "return to surface", "BEN": "bend", "DAR": "decentre and return", "MIR": "mirror",
               "REFL": "mirror", "UDS": "user-defined surface", "ZRN": "Zernike surface"}


def _codev_glass(token: str) -> tuple[str | None, tuple[float, float] | None]:
    g = token.strip("'\"")
    if not g or g.upper() == "AIR":
        return None, None
    if g.upper() in ("REFL", "MIRROR"):
        return "MIRROR", None
    m = re.fullmatch(r"(\d\.\d+):(\d+(?:\.\d*)?)", g)  # nd:vd
    if m:
        return g, (float(m[1]), float(m[2]))
    return g, None


def _codev_tokens(text: str) -> list[list[str]]:
    out = []
    joined = []
    for line in text.splitlines():
        line = line.split("!", 1)[0].rstrip()
        if line.endswith("&"):
            joined.append(line[:-1])
            continue
        joined.append(line)
        logical, joined = " ".join(joined), []
        logical = re.sub(r'"[^"]*"', "", logical)
        for segment in logical.split(";"):
            tok = segment.split()
            if tok:
                out.append(tok)
    return out


def read_codev(path: str | Path) -> LensFile:
    path = Path(path)
    out = LensFile(str(path), "codev")
    mm, radius_mode, waves, ref = 1.0, True, [], None
    cur: Surface | None = None

    def start(tok: list[str], kind: str) -> Surface:
        s = Surface(index=len(out.surfaces), kind=kind)
        if len(tok) > 1:
            v = _float(tok[1], "a radius", str(path))
            s.radius = math.inf if v == 0 else (v if radius_mode else 1 / v)
        if len(tok) > 2:
            s.thickness = _float(tok[2], "a thickness", str(path))
        if len(tok) > 3:
            s.glass, s.glass_index = _codev_glass(tok[3])
            if s.glass == "MIRROR":
                s.unsupported.append(MIRROR_PROBLEM)
        out.surfaces.append(s)
        return s

    for tok in _codev_tokens(_decode(path.read_bytes())):
        cmd = tok[0].upper()
        if cmd == "GO":
            break
        if cmd in ("TITLE", "TIT"):
            out.name = " ".join(tok[1:]).strip("'\"")
        elif cmd == "DIM" and len(tok) > 1:
            if tok[1].upper() not in _CODEV_DIM:
                raise LensFileError(f"{path.name}: DIM {tok[1]} is not M (mm), C (cm) or I (inches)")
            out.units, mm = _CODEV_DIM[tok[1].upper()]
        elif cmd == "RDM":
            radius_mode = not (len(tok) > 1 and tok[1].upper() == "N")
        elif cmd == "CUM":
            radius_mode = len(tok) > 1 and tok[1].upper() == "N"
        elif cmd == "WL":
            waves = [_float(t, "a wavelength", str(path)) for t in tok[1:]]
        elif cmd == "REF" and len(tok) > 1:
            ref = int(tok[1])
        elif cmd == "SO":
            cur = start(tok, "object")
        elif cmd == "SI":
            cur = start(tok, "image")
        elif cmd == "S" or re.fullmatch(r"S\d+", cmd):
            cur = start(tok, "standard")
        elif cmd == "STO":
            if cur is None or len(tok) > 1:  # "STO r t glass" is a surface of its own
                cur = start(tok, "standard")
            cur.stop = True
        elif cur is None:
            continue
        elif cmd == "ASP":
            cur.kind = "even_asphere"
        elif cmd == "K" and len(tok) > 1:
            cur.conic = _float(tok[1], "a conic", str(path))
        elif cmd in _CODEV_ASPH and len(tok) > 1:
            pairs = list(zip(tok[0::2], tok[1::2]))  # "A 1e-6 B 2e-9" on one line
            for key, value in pairs:
                if key.upper() in _CODEV_ASPH:
                    i = _CODEV_ASPH.index(key.upper())
                    cur.asphere += [0.0] * (i + 1 - len(cur.asphere))
                    cur.asphere[i] = _float(value, f"asphere coefficient {key}", str(path))
            cur.asphere = _trim(cur.asphere)
        elif cmd in ("RDY", "CUY") and len(tok) > 1:
            v = _float(tok[1], "a radius", str(path))
            cur.radius = math.inf if v == 0 else (v if cmd == "RDY" else 1 / v)
        elif cmd == "THI" and len(tok) > 1:
            cur.thickness = _float(tok[1], "a thickness", str(path))
        elif cmd == "GLA" and len(tok) > 1:
            cur.glass, cur.glass_index = _codev_glass(tok[-1])
            if cur.glass == "MIRROR" and MIRROR_PROBLEM not in cur.unsupported:
                cur.unsupported.append(MIRROR_PROBLEM)
        elif cmd == "CIR" and len(tok) > 1:
            numbers = [t for t in tok[1:] if re.fullmatch(r"[-+0-9.eE]+", t)]
            if numbers:
                if tok[1].upper() == "EDG":
                    cur.mech_semi_diameter = float(numbers[0])
                elif tok[1].upper() in ("OBS", "HOL"):
                    cur.unsupported.append(f"circular obscuration or hole (CIR {tok[1]})")
                else:
                    cur.semi_diameter = float(numbers[0])
        elif cmd == "CYL":  # a cylinder: RDY (or CUY) is its radius in y-z, and x is flat
            cur.cylinder = True
        elif cmd in _CODEV_FLAG:
            values = [t for t in tok[1:] if re.fullmatch(r"[-+0-9.eE]+", t)]
            if cmd[1:] == "DE" and values and all(float(v) == 0 for v in values):
                continue  # a zero tilt or decentre changes nothing
            what = _CODEV_FLAG[cmd] + (f" ({' '.join(tok[1:2])})" if cmd == "SPS" and len(tok) > 1 else "")
            cur.unsupported.append(f"{what} ({cmd})")
        elif cmd not in _CODEV_SKIP:
            cur.unsupported.append(f"CODE V command {cmd} not read")
    if not out.surfaces:
        raise LensFileError(f"{path.name}: no surfaces (no SO, S or SI commands); is this a CODE V .seq file?")
    for s in out.surfaces:
        if s.kind == "even_asphere" and not s.asphere and not s.conic:
            s.kind = "standard"
        if s.cylinder and s.asphere:
            s.unsupported.append("aspheric terms on a cylinder (CYL with ASP)")
        _scale(s, mm)
    if waves:
        out.wavelength_nm = waves[(ref or 1) - 1] if 0 < (ref or 1) <= len(waves) else waves[0]
    return out
