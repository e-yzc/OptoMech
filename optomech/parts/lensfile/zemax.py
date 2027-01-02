"""The Zemax reader: sequential .zmx files, and .zar archives by their deflated lens member."""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path

from .model import _FLAT, MIRROR_PROBLEM, LensFile, LensFileError, Surface, _decode, _float, _scale, _trim

_ZEMAX_TYPES = {
    "ODDASPHE": "odd asphere (odd powers of r)",
    "TOROIDAL": "toroid or cylinder (two radii)",
    "BICONICX": "biconic (two radii and conics)",
    "BICONIC": "biconic (two radii and conics)",
    "CYLINDER": "cylinder",
    "COORDBRK": "coordinate break (tilt or decentre)",
    "TILTSURF": "tilted surface",
    "GRATING": "diffraction grating",
    "DGRATING": "diffraction grating",
    "ELGRATING": "diffraction grating",
    "BINARY_1": "diffractive (binary) surface",
    "BINARY_2": "diffractive (binary) surface",
    "PARAXIAL": "paraxial (ideal) surface",
    "PARAXIAL_XY": "paraxial (ideal) surface",
    "SZERNSAG": "Zernike sag",
    "FZERNSAG": "Zernike sag",
    "IRREGULA": "irregular surface (decentre, tilt, Zernike terms)",
    "XPOLYNOM": "XY polynomial",
    "EXTPOLY": "extended polynomial",
    "EXTASPH": "extended asphere (normalised)",
    "QTYPEASPH": "Q-type asphere",
    "GRADIENT": "gradient index",
}
_UNIT_MM = {"MM": 1.0, "CM": 10.0, "IN": 25.4, "METER": 1000.0}  # Zemax UNIT


def _zemax_text(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() != ".zar":
        return _decode(data)
    # A Zemax archive packs the lens file with its glass catalogs, coatings and so on, each member deflated. The
    # members are found by their zlib headers and the one that reads as a sequential lens file is used.
    candidates = []
    for m in re.finditer(rb"\x78[\x01\x5e\x9c\xda]", data):
        try:
            member = zlib.decompressobj().decompress(data[m.start():])
        except zlib.error:
            continue
        text = _decode(member)
        if re.search(r"^\s*SURF\s+0\b", text, re.M):
            candidates.append(text)
    if not candidates:
        raise LensFileError(f"{path.name}: no lens file found inside this Zemax archive; open it in OpticStudio and "
                            "save the lens as .zmx, then pass that file")
    return max(candidates, key=len)


def read_zemax(path: str | Path) -> LensFile:
    path = Path(path)
    text = _zemax_text(path)
    out = LensFile(str(path), "zemax")
    mm, waves, primary = 1.0, {}, 1
    curvatures: list[float] = []
    cur: Surface | None = None
    for raw in text.splitlines():
        tok = raw.split()
        if not tok:
            continue
        op, args = tok[0].upper(), tok[1:]
        if op == "MODE" and args and args[0].upper() != "SEQ":
            raise LensFileError(f"{path.name}: a non-sequential Zemax file (MODE {args[0]}); only sequential lens files can be read")
        if op == "NSOB":  # an object; NSCD is only the non-sequential ray settings every OpticStudio file carries
            raise LensFileError(f"{path.name}: holds non-sequential objects; only sequential lens files can be read")
        if op == "NAME":
            out.name = " ".join(args)
        elif op == "UNIT" and args:
            if args[0].upper() not in _UNIT_MM:
                raise LensFileError(f"{path.name}: lens unit {args[0]!r} is not one of {sorted(_UNIT_MM)}")
            out.units, mm = args[0].upper(), _UNIT_MM[args[0].upper()]
        elif op == "WAVM" and len(args) >= 2:
            waves[int(args[0])] = _float(args[1], "a wavelength", str(path))
        elif op == "WAVL" and args:
            for i, w in enumerate(args, 1):
                waves.setdefault(i, _float(w, "a wavelength", str(path)))
        elif op == "PWAV" and args:
            primary = int(args[0])
        elif op == "SURF":
            cur = Surface(index=int(args[0]) if args else len(out.surfaces))
            out.surfaces.append(cur)
            curvatures.append(0.0)
        elif cur is None:
            continue
        elif op == "TYPE" and args:
            t = args[0].upper()
            if t == "STANDARD":
                cur.kind = "standard"
            elif t == "EVENASPH":
                cur.kind = "even_asphere"
            else:
                cur.kind = t
                cur.unsupported.append(_ZEMAX_TYPES.get(t, f"Zemax surface type {t}"))
        elif op == "CURV" and args:
            curvatures[-1] = _float(args[0], "a curvature", str(path))
        elif op == "DISZ" and args:
            cur.thickness = _float(args[0], "a thickness", str(path))
        elif op == "CONI" and args:
            cur.conic = _float(args[0], "a conic", str(path))
        elif op == "PARM" and len(args) >= 2:
            n, v = int(args[0]), _float(args[1], "a parameter", str(path))
            if cur.kind == "even_asphere" and n >= 1:  # PARM n is the r^(2n) term
                coeffs = [cur.a2] + cur.asphere
                coeffs += [0.0] * (n - len(coeffs))
                coeffs[n - 1] = v
                cur.a2, cur.asphere = coeffs[0], _trim(coeffs[1:])
            elif cur.kind == "TOROIDAL" and n == 1:  # its radius of rotation, in x-z (0: none, a cylinder)
                cur.radius_x = None if v == 0 else v
            elif v != 0:  # on a TOROIDAL, PARM 2 and on are its own terms
                cur.toroid_terms.append(f"PARM {n} {v:g}")
        elif op == "XDAT" and cur.kind == "TOROIDAL" and len(args) >= 2 and args[0] != "2" and \
                _float(args[1], "an extra data value", str(path)) != 0:
            # XDAT 1 is the number of terms and 3 on their coefficients; XDAT 2 is only the radius they are
            # normalised to, which every OpticStudio file carries (100) and which means nothing without terms
            cur.toroid_terms.append(f"XDAT {args[0]} {args[1]}")
        elif op == "GLAS" and args:
            name = args[0]
            if name.upper() == "MIRROR":
                cur.glass = "MIRROR"
                cur.unsupported.append(MIRROR_PROBLEM)
            else:
                cur.glass = name
                model = name.upper().startswith("___BLANK") or (len(args) >= 2 and args[1] == "1")  # solve: model
                if model and len(args) >= 5:
                    cur.glass_index = (_float(args[3], "a model glass index", str(path)),
                                       _float(args[4], "a model glass Abbe number", str(path)))
        elif op == "DIAM" and args:
            cur.semi_diameter = _float(args[0], "a semi-diameter", str(path))
        elif op == "SQAP" and len(args) >= 2:  # rectangular aperture: half widths in x and y
            cur.rect_half = (_float(args[0], "a rectangular aperture", str(path)),
                             _float(args[1], "a rectangular aperture", str(path)))
        elif op == "MEMA" and args:
            cur.mech_semi_diameter = _float(args[0], "a mechanical semi-diameter", str(path))
        elif op == "COAT" and args:
            cur.coating = " ".join(args)
        elif op == "STOP":
            cur.stop = True
        elif op == "COMM":
            cur.comment = " ".join(args).strip('"')
        elif op == "SCBD" and len(args) >= 3 and _float(args[-1], "a tilt or decentre", str(path)) != 0:
            cur.unsupported.append("tilt or decentre (SCBD)")
    if not out.surfaces:
        raise LensFileError(f"{path.name}: no surfaces (no SURF lines); is this a Zemax .zmx lens file?")
    for s, curvature in zip(out.surfaces, curvatures, strict=True):
        _scale(s, mm)
        # Convert in one division. Rounding the reciprocal before scaling
        # can put an exact hemispherical edge outside the real surface.
        s.radius = math.inf if curvature == 0 else mm / curvature
        if s.kind != "even_asphere":
            s.a2, s.asphere = 0.0, []
        # A TOROIDAL surface with no terms of its own is a toroid the engine traces: its y-z curve swept on a circle
        # of its radius of rotation (radius_x), or with none (0, read as infinite) a cylinder curved in y-z. One with
        # terms (a polynomial in y, extended terms) is left reported.
        if s.kind == "TOROIDAL" and not s.toroid_terms:
            if s.radius_x is not None and abs(s.radius_x) > _FLAT:
                s.radius_x = None
            if s.radius_x is None:
                s.cylinder = not math.isinf(s.radius) and abs(s.radius) <= _FLAT  # a flat one is a plane both ways
            s.unsupported.remove(_ZEMAX_TYPES["TOROIDAL"])
    out.surfaces[0].kind = "object"
    out.surfaces[-1].kind = "image"
    if primary in waves:
        out.wavelength_nm = round(waves[primary] * 1000, 6)
    return out
