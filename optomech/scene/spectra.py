"""Power fractions by wavelength and fibre modes: Spectrum (a reflectance, transmittance or efficiency as a table,
an edge or a band, moved with the angle of incidence by its n_eff and aoi_deg), ModeField (a detector's single-mode
fibre: a constant, a table or a catalog fibre), and the scene's forms of both, checked (_spectrum, _mode_field,
_check_sum)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..parts import catalog
from ..parts import fiber as fibermodel
from .values import SceneError, _is_number, _positive


def _ramp(wl: np.ndarray, edge: float, width: float) -> np.ndarray:
    """0 short of an edge, 1 beyond it, linear over `width` centred on it (a step without one: 0.5 at the edge)."""
    if width > 0:
        return np.clip((wl - edge) / width + 0.5, 0.0, 1.0)
    return np.where(wl > edge, 1.0, np.where(wl < edge, 0.0, 0.5))


@dataclass(frozen=True)
class Spectrum:
    """A power fraction (a reflectance or a transmittance) as a function of wavelength, piecewise linear in it.

    form 'table': `values` at `nodes` (wavelengths, nm), interpolated linearly and refused outside the table (never
    extrapolated). 'edge': values (below, above) short of and beyond the edge at nodes[0], ramped linearly over
    `width_nm` centred on it (a step without a width: the mean of the two at the edge). 'band': values (inside,
    outside) within and beyond nodes (lo, hi), each side ramped as an edge. `complement`: one minus all that (the
    reflectance of a filter that reflects what it does not pass).

    The angle of incidence: an interference coating (`n_eff`, its effective index) holds this curve at its design
    angle `aoi_deg` (in air); light meeting it at theta sees the curve at lambda / s(theta), with
    s(theta) = sqrt(1 - sin^2(theta) / n_eff^2) / sqrt(1 - sin^2(aoi) / n_eff^2) (its edges move to shorter
    wavelengths as the light meets it more steeply). The tracer evaluates that per ray (kernels.pack_spectra).
    n_eff None: the curve is the same at every angle (a metal coating, a grating's efficiency)."""
    form: str
    nodes: tuple[float, ...]
    values: tuple[float, ...]
    width_nm: float = 0.0
    complement: bool = False
    n_eff: float | None = None
    aoi_deg: float = 0.0

    def shift(self, theta_deg, n_medium: float = 1.0) -> np.ndarray:
        """s(theta): the curve at angle theta (deg, in a medium of index n_medium) is the design curve at
        lambda / s. 1 where n_eff is None."""
        th = np.radians(np.asarray(theta_deg, dtype=float))
        if self.n_eff is None:
            return np.ones_like(th)
        n2 = self.n_eff ** 2
        return (np.sqrt(1 - (n_medium * np.sin(th)) ** 2 / n2)
                / math.sqrt(1 - math.sin(math.radians(self.aoi_deg)) ** 2 / n2))

    def at_angle(self, wavelength_nm, theta_deg, n_medium: float = 1.0) -> np.ndarray:
        """The fraction at these wavelengths met at angle theta (deg): the design curve at lambda / s(theta), held at
        its end values beyond a table (as the tracer does: only a source's own wavelength must lie in a table)."""
        wl = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)) / self.shift(theta_deg, n_medium)
        nodes, values = self.samples()
        return np.interp(wl, nodes, values)

    def samples(self) -> tuple[np.ndarray, np.ndarray]:
        """The curve as wavelengths (nm, increasing) and values, linear between them and held at the end values
        beyond them: exactly the curve for an edge or a band (a step is a ramp over 1e-9 of its wavelength), the
        table itself for a table. What the tracer interpolates where the light meets it off its design angle."""
        if self.form == "table":
            nodes, vals = list(self.nodes), list(self.values)
        else:
            h = self.width_nm / 2
            nodes, vals = [], []
            pairs = [(self.nodes[0], self.values)] if self.form == "edge" else \
                [(self.nodes[0], (self.values[1], self.values[0])), (self.nodes[1], self.values)]
            for e, (lo, hi) in pairs:
                if h > 0:
                    nodes += [e - h, e + h]
                    vals += [lo, hi]
                else:
                    d = e * 1e-9
                    nodes += [e - d, e, e + d]
                    vals += [lo, 0.5 * (lo + hi), hi]
        v = np.array(vals, dtype=float)
        return np.array(nodes, dtype=float), (1.0 - v if self.complement else v)

    @property
    def band_nm(self) -> tuple[float, float] | None:
        """Where it is defined: the table's span, None for an edge or band (they hold at every wavelength)."""
        return (self.nodes[0], self.nodes[-1]) if self.form == "table" else None

    def at(self, wavelength_nm) -> np.ndarray:
        """The fraction at these wavelengths (nm). ValueError at one outside a table."""
        wl = np.atleast_1d(np.asarray(wavelength_nm, dtype=float))
        if self.form == "table":
            band = self.band_nm
            assert band is not None  # a table has its span
            lo, hi = band
            out = wl[(wl < lo) | (wl > hi)]
            if out.size:
                raise ValueError(f"its table covers {lo:g}-{hi:g} nm only, and light at {out[0]:g} nm meets it; "
                                 "extend the table to that wavelength (it is never extrapolated), or use an edge or "
                                 "band form, which hold at every wavelength")
            v = np.interp(wl, self.nodes, self.values)
        elif self.form == "edge":
            below, above = self.values
            v = below + (above - below) * _ramp(wl, self.nodes[0], self.width_nm)
        else:
            inside, outside = self.values
            lo, hi = self.nodes
            v = outside + (inside - outside) * np.minimum(_ramp(wl, lo, self.width_nm),
                                                          1.0 - _ramp(wl, hi, self.width_nm))
        return 1.0 - v if self.complement else v

    def breakpoints(self) -> list[float]:
        """The wavelengths where it may bend or step, with points just either side of each step: between them it is
        linear, so a bound that holds at these holds everywhere it is defined."""
        if self.form == "table":
            return list(self.nodes)
        h = self.width_nm / 2
        pts = [p + d for p in self.nodes for d in ((-h, h) if h > 0 else (-1e-6, 0.0, 1e-6))]
        return [p for p in pts if p > 0]


@dataclass(frozen=True)
class ModeField:
    """The mode of a detector's single-mode fibre: its mode field diameter (1/e^2 of intensity, mm) at each
    wavelength. One of: `constant` (a number: the same at every wavelength), `table` (`nodes` in nm, `values` in
    mm, linear between them and never extrapolated) or `fiber` (a catalog fibre: fiber.py's model fitted to the
    vendor's MFD, inside the fibre's single-mode band)."""
    constant: float | None = None
    nodes: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    fiber: str | None = None

    @property
    def band_nm(self) -> tuple[float, float] | None:
        """Where it is defined; None for a constant, which holds at every wavelength."""
        if self.fiber is not None:
            return fibermodel.mode(self.fiber).band_nm
        return (self.nodes[0], self.nodes[-1]) if self.nodes else None

    def diameter_mm(self, wavelength_nm) -> np.ndarray:
        """The MFD (mm) at these wavelengths (nm). ValueError at one outside band_nm."""
        wl = np.atleast_1d(np.asarray(wavelength_nm, dtype=float))
        if self.constant is not None:
            return np.full(wl.shape, self.constant)
        band = self.band_nm
        assert band is not None  # not a constant: a fibre or a table, which have a band
        lo, hi = band
        out = wl[(wl < lo) | (wl > hi)]
        if out.size:
            raise ValueError(f"the mode field diameter is known from {lo:g} to {hi:g} nm only, not at {out[0]:g} nm")
        if self.fiber is not None:
            mode = fibermodel.mode(self.fiber)
            at = {w: mode.mfd_mm(w) for w in np.unique(wl).tolist()}
            return np.array([at[w] for w in wl.tolist()])
        return np.interp(wl, self.nodes, self.values)


def _mode_field(spec: dict, who: str) -> ModeField:
    """A detector's `fiber` or `mode_field_diameter` (a number or a table), checked."""
    if "fiber" in spec:
        if "mode_field_diameter" in spec:
            raise SceneError(f"{who}: give 'fiber' (a catalog fibre, whose mode field diameter follows the "
                             "wavelength) or 'mode_field_diameter', not both")
        try:
            record = catalog.load_part(str(spec["fiber"]), catalog.FIBER_KIND)
        except catalog.CatalogError as e:
            known = sorted(r["part_number"] for r in catalog.list_parts(catalog.FIBER_KIND))
            raise SceneError(f"{who}: 'fiber': {e}. Catalog fibres: {', '.join(known)}") from None
        return ModeField(fiber=record["part_number"])
    v = spec["mode_field_diameter"]
    if isinstance(v, dict):
        form = ("a table {wavelengths_nm: [w1, w2, ...], values: [d1, d2, ...]} of mode field diameters in mm at "
                "wavelengths in nm, at least two, wavelengths increasing")
        wls, vals = v.get("wavelengths_nm"), v.get("values")
        if not (set(v) == {"wavelengths_nm", "values"} and isinstance(wls, list) and isinstance(vals, list)
                and len(wls) == len(vals) >= 2 and all(_is_number(w) and w > 0 for w in wls)
                and all(_is_number(x) and x > 0 for x in vals)):
            raise SceneError(f"{who}: 'mode_field_diameter' is a number (mm) or {form}; got {v!r}")
        if any(b <= a for a, b in zip(wls, wls[1:])):
            raise SceneError(f"{who}: 'mode_field_diameter': 'wavelengths_nm' must increase strictly, got {wls!r}")
        if max(vals) > 1:
            raise SceneError(f"{who}: 'mode_field_diameter' values are in mm (a 780HP fibre is about 0.005); "
                             f"{max(vals):g} mm is not a single-mode fibre")
        return ModeField(nodes=tuple(float(w) for w in wls), values=tuple(float(x) for x in vals))
    d = _positive(spec, "mode_field_diameter", who)
    if d > 1:
        raise SceneError(f"{who}: 'mode_field_diameter' is in mm (a 780HP fibre is 0.005); "
                         f"{d:g} mm is not a single-mode fibre")
    return ModeField(constant=d)


def _value_at(x, wl: np.ndarray) -> np.ndarray:
    """A reflectance or transmittance (a number or a Spectrum) at these wavelengths."""
    return np.full(len(wl), float(x)) if isinstance(x, (int, float)) else x.at(wl)


_SPECTRUM_FORMS = ("a number from 0 to 1, a table {wavelengths_nm: [w1, w2, ...], values: [v1, v2, ...]}, an edge "
                   "{edge_nm: 650, below: 0.95, above: 0.03, width_nm: 10} (a long-pass dichroic's reflectance, "
                   "say), or a band {band_nm: [510, 550], inside: 0.9, outside: 0.0, width_nm: 4}")


# The effective index of an interference coating where the scene does not give one (its `n_eff`): that of a hard
# dielectric stack of a high-index oxide (Ta2O5, Nb2O5, TiO2: n 2.1 to 2.4) and SiO2 (1.46), whose edges move as an
# index of about 1.6 to 2.1 gives; a filter's maker quotes it per part and polarization (Semrock's RazorEdge long-pass
# filters: 2.08 for s and 1.62 for p light, as cited in US patent 7,859,754; their mean, for unpolarized light, 1.85).
N_EFF_DEFAULT = 2.0
# The angle of incidence a coating's curve is given at, by element type, where the spectrum does not say (`aoi_deg`):
# a filter at normal incidence, a dichroic (a beamsplitter) and a mirror at 45 deg.
AOI_DEFAULT = {"filter": 0.0, "beamsplitter": 45.0, "mirror": 45.0}


def _spectrum(v, key: str, who: str, aoi: float | None = None):
    """A reflectance or transmittance from the scene: a plain number (0 to 1) or a Spectrum. `aoi`: the design angle
    of incidence (deg) of a coating whose curve moves with the angle (a mirror's, beamsplitter's or filter's), where
    the spectrum gives none; None where the curve cannot take an angle (a grating's efficiency)."""
    bad = f"{who}: '{key}' must be {_SPECTRUM_FORMS}; got {v!r}"
    if _is_number(v):
        if not 0 <= v <= 1:
            raise SceneError(f"{who}: '{key}' must be between 0 and 1, got {v!r}")
        return v
    if not isinstance(v, dict):
        raise SceneError(bad)
    angular = {k: v[k] for k in ("n_eff", "aoi_deg") if k in v}
    if angular and aoi is None:
        raise SceneError(f"{who}: '{key}' does not take 'n_eff' or 'aoi_deg' (only the coating of a mirror, "
                         f"beamsplitter or filter moves with the angle of incidence); got {v!r}")
    n_eff, design = N_EFF_DEFAULT, aoi
    if "n_eff" in angular:
        n_eff = angular["n_eff"]
        if n_eff is not None and not (_is_number(n_eff) and n_eff >= 1):
            raise SceneError(f"{who}: '{key}': 'n_eff' is the coating's effective index (1 or more; about 2 for a "
                             f"hard dielectric coating), or null for a curve that does not move with the angle of "
                             f"incidence (a metal coating); got {n_eff!r}")
    if "aoi_deg" in angular:
        design = angular["aoi_deg"]
        if not (_is_number(design) and 0 <= design < 90):
            raise SceneError(f"{who}: '{key}': 'aoi_deg' is the angle of incidence the curve is given at, 0 to 90 "
                             f"deg (0 for a filter, 45 for a dichroic); got {design!r}")
    spec = _spectrum_curve({k: x for k, x in v.items() if k not in angular}, key, who, bad)
    if aoi is None:
        return spec
    assert design is not None  # aoi, or a number checked above
    return replace(spec, n_eff=None if n_eff is None else float(n_eff), aoi_deg=float(design))


def _spectrum_curve(v: dict, key: str, who: str, bad: str) -> Spectrum:
    """The curve of a spectrum (table, edge or band), without its angle."""

    def fraction(name):
        x = v[name]
        if not (_is_number(x) and 0 <= x <= 1):
            raise SceneError(f"{who}: '{key}': '{name}' is a power fraction from 0 to 1, got {x!r}")
        return float(x)

    def width():
        w = v.get("width_nm", 0.0)
        if not (_is_number(w) and w >= 0):
            raise SceneError(f"{who}: '{key}': 'width_nm' is the width of the transition in nm (0 or more: 0 is a "
                             f"step), got {w!r}")
        return float(w)

    keys = set(v)
    if keys == {"wavelengths_nm", "values"}:
        wls, vals = v["wavelengths_nm"], v["values"]
        if not (isinstance(wls, list) and isinstance(vals, list) and len(wls) == len(vals) >= 2
                and all(_is_number(w) and w > 0 for w in wls)):
            raise SceneError(f"{who}: '{key}': 'wavelengths_nm' and 'values' must be lists of the same length, at "
                             f"least two, wavelengths in nm; got {v!r}")
        if any(b <= a for a, b in zip(wls, wls[1:])):
            raise SceneError(f"{who}: '{key}': 'wavelengths_nm' must increase strictly, got {wls!r}")
        for i, x in enumerate(vals):
            if not (_is_number(x) and 0 <= x <= 1):
                raise SceneError(f"{who}: '{key}': value {i + 1} ({x!r} at {wls[i]:g} nm) must be a power fraction "
                                 "from 0 to 1")
        return Spectrum("table", tuple(float(w) for w in wls), tuple(float(x) for x in vals))
    if keys in ({"edge_nm", "below", "above"}, {"edge_nm", "below", "above", "width_nm"}):
        e = v["edge_nm"]
        if not (_is_number(e) and e > 0):
            raise SceneError(f"{who}: '{key}': 'edge_nm' is the wavelength of the edge (50% point), in nm; got {e!r}")
        w = width()
        if w >= 2 * e:
            raise SceneError(f"{who}: '{key}': 'width_nm' ({w:g}) must be less than twice 'edge_nm' ({e:g})")
        return Spectrum("edge", (float(e),), (fraction("below"), fraction("above")), w)
    if keys in ({"band_nm", "inside", "outside"}, {"band_nm", "inside", "outside", "width_nm"}):
        b = v["band_nm"]
        if not (isinstance(b, list) and len(b) == 2 and all(_is_number(x) for x in b) and 0 < b[0] < b[1]):
            raise SceneError(f"{who}: '{key}': 'band_nm' must be [min_nm, max_nm] with 0 < min < max (the 50% "
                             f"points), got {b!r}")
        w = width()
        if w > b[1] - b[0] or w >= 2 * b[0]:
            raise SceneError(f"{who}: '{key}': 'width_nm' ({w:g}) must not exceed the band's width "
                             f"({b[1] - b[0]:g} nm)")
        return Spectrum("band", (float(b[0]), float(b[1])), (fraction("inside"), fraction("outside")), w)
    raise SceneError(bad)


def _held_at(x, wl: np.ndarray) -> np.ndarray:
    """A reflectance or transmittance at these wavelengths of its design curve as the tracer reads it off the design
    angle (Spectrum.samples: linear between its samples, held at its end values beyond a table)."""
    if not isinstance(x, Spectrum):
        return np.full(len(wl), float(x))
    nodes, values = x.samples()
    return np.interp(wl, nodes, values)


def _check_sum(refl, trans, who: str, names: tuple[str, str] = ("reflectance", "transmittance")) -> None:
    """reflectance + transmittance <= 1 wherever the tracer can read both (exact for piecewise linear spectra:
    checked at every breakpoint of either). `names`: what the two fractions are called in the scene.

    A curve that moves with the angle of incidence (an n_eff) is read at lambda / s(theta), which reaches any
    wavelength from a source's own one as the angle changes, and beyond a table's ends at its end values
    (kernels._spectral): there the sum is checked on both curves so extended, at the union of their samples (linear
    between them and constant beyond, so a bound that holds there holds at every wavelength and angle). A curve that
    does not move is read only at a source's wavelength, which must lie in its table: checked where both are
    defined."""
    if trans is None:
        return
    a, b = names
    if _is_number(refl) and _is_number(trans):
        if not refl + trans <= 1 + 1e-9:
            raise SceneError(f"{who}: '{b}' must be >= 0 and {a} + {b} <= 1")
        return
    spectra = [x for x in (refl, trans) if isinstance(x, Spectrum)]
    pts = sorted({p for x in spectra for p in x.breakpoints()})
    for x in spectra:
        if x.band_nm is not None:
            pts = [p for p in pts if x.band_nm[0] <= p <= x.band_nm[1]]
    if not pts:
        raise SceneError(f"{who}: the tables of '{a}' and '{b}' do not overlap in wavelength")
    wl = np.array(pts)
    total = _value_at(refl, wl) + _value_at(trans, wl)
    i = int(np.argmax(total))
    if total[i] > 1 + 1e-9:
        raise SceneError(f"{who}: {a} + {b} is {total[i]:.4g} at {wl[i]:g} nm ({a} "
                         f"{total[i] - _value_at(trans, wl[i:i + 1])[0]:.4g}, {b} "
                         f"{_value_at(trans, wl[i:i + 1])[0]:.4g}); it must be at most 1 at every wavelength")
    if not any(x.n_eff is not None for x in spectra):
        return
    wl = np.array(sorted({float(p) for x in spectra for p in x.samples()[0]}))
    r, t = _held_at(refl, wl), _held_at(trans, wl)
    i = int(np.argmax(r + t))
    if r[i] + t[i] > 1 + 1e-9:
        beyond = [n for n, x in ((a, refl), (b, trans)) if isinstance(x, Spectrum) and x.band_nm is not None
                  and not x.band_nm[0] <= wl[i] <= x.band_nm[1]]
        held = f", beyond the end of the '{beyond[0]}' table, which holds its end value there" if beyond else ""
        raise SceneError(f"{who}: {a} + {b} is {r[i] + t[i]:.4g} on the design curve at {wl[i]:g} nm{held} ({a} "
                         f"{r[i]:.4g}, {b} {t[i]:.4g}); the coating moves with the angle of incidence ('n_eff'), so "
                         f"light met off its design angle reads the curve at that wavelength from a source at another "
                         f"one. The sum must be at most 1 at every wavelength of both curves: extend the shorter table to "
                         f"the other's ends")
