"""What a lens file reads into: `LensFile` and its `Surface`s (mm, radii signed as in the file), the error every
reader raises, and the small helpers both readers share (text decoding, numbers, unit scaling)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from ..catalog import CatalogError

_FLAT = 1e9  # a radius beyond this (mm) is flat
MIRROR_PROBLEM = "mirror surface (a lens record has none)"


class LensFileError(CatalogError):
    """A lens file that cannot be read, or holds no lens the engine can represent. The message says why."""


@dataclass
class Surface:
    index: int                       # surface number in the file (object = 0)
    kind: str = "standard"           # object, image, standard, even_asphere, or the file's own type name
    radius: float = math.inf         # mm, signed as in the file
    thickness: float = 0.0           # mm to the next surface
    conic: float = 0.0
    a2: float = 0.0                  # r^2 polynomial term (the engine has none)
    asphere: list[float] = field(default_factory=list)  # A4, A6, ... in mm units
    glass: str | None = None         # glass after this surface, None for air
    glass_index: tuple[float, float] | None = None  # nd, Vd of a model glass
    semi_diameter: float | None = None
    rect_half: tuple[float, float] | None = None  # a rectangular aperture (Zemax SQAP): half widths in x and y
    mech_semi_diameter: float | None = None
    coating: str | None = None
    stop: bool = False
    comment: str = ""
    unsupported: list[str] = field(default_factory=list)  # what the engine cannot represent, in words
    # A cylinder curved in the file's y-z plane only (Zemax TOROIDAL with no radius of rotation and no terms of its
    # own, CODE V CYL): the radius, conic and thickness are its profile's.
    cylinder: bool = False
    # A toroid (Zemax TOROIDAL with a radius of rotation and no terms of its own): that radius, in the file's x-z. The
    # radius, conic and thickness are then its y-z profile's, swept about an axis parallel to y at this distance.
    radius_x: float | None = None
    toroid_terms: list[str] = field(default_factory=list)  # nonzero PARM and XDAT values of a Zemax TOROIDAL

    def describe(self) -> dict:
        out = {"surface": self.index, "type": self.kind, "radius": _plain(self.radius), "thickness": _plain(self.thickness)}
        for key, value in (("conic", self.conic), ("a2", self.a2)):
            if value:
                out[key] = value
        if self.asphere:
            out["asphere"] = self.asphere
        if self.glass:
            out["glass"] = self.glass
        for key in ("semi_diameter", "mech_semi_diameter", "coating", "comment"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.stop:
            out["stop"] = True
        if self.cylinder:
            out["cylinder"] = "curved in y-z only"
        if self.radius_x is not None:
            out["radius_x"] = _plain(self.radius_x)
        return out


@dataclass
class LensFile:
    path: str
    format: str                      # zemax or codev
    name: str = ""
    units: str = "MM"
    wavelength_nm: float | None = None
    surfaces: list[Surface] = field(default_factory=list)


def _plain(v):
    return "inf" if isinstance(v, float) and math.isinf(v) else v


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:200]:
        return data.decode("utf-16-le", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _float(tok: str, what: str, path: str) -> float:
    try:
        return float(tok.replace(",", ".")) if tok.upper() not in ("INFINITY", "INF") else math.inf
    except ValueError:
        raise LensFileError(f"{Path(path).name}: cannot read {what} from {tok!r}") from None


def _scale(s: Surface, mm: float) -> None:
    if mm == 1.0:
        return
    s.radius *= mm
    s.thickness *= mm
    if s.radius_x is not None:
        s.radius_x *= mm
    s.a2 *= mm ** -1
    s.asphere = [a * mm ** (1 - (4 + 2 * i)) for i, a in enumerate(s.asphere)]
    for key in ("semi_diameter", "mech_semi_diameter"):
        if getattr(s, key) is not None:
            setattr(s, key, getattr(s, key) * mm)
    if s.rect_half is not None:
        s.rect_half = (s.rect_half[0] * mm, s.rect_half[1] * mm)


def _trim(coefficients: list[float]) -> list[float]:
    out = list(coefficients)
    while out and out[-1] == 0:
        out.pop()
    return out
