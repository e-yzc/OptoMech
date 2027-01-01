"""The generated vendor: an open, synthetic parts catalog ("Generic") written as ordinary records.

The Generic vendor is a collection of synthetic parts generated against sensible specifications. No such parts are
sold: they are a set for free exploration. The lenses are ground on a seeded list of tooling radii, so their focal
lengths fall where they fall, as a real catalog's do.

`records(seed)` is the whole catalog as data; `write()` puts it in `catalog/generic/` and `stale()` names the files
that differ from what the generator gives. The committed files are `records(SEED)`: change the corresponding generic_* module, then run
`optomech generic --write`. Never edit a generated record by hand.

Rules (all lengths mm):
- Lenses are singlets, 25.4 and 12.7 mm across: plano-convex, plano-concave and biconvex spheres in N-BK7, some in
  fused silica and N-SF11, and a plano-hyperbolic asphere. A radius is used only at or above 0.6 x the diameter.
  Centre thickness follows from the edge thickness (positive lenses) or is fixed (negative ones); the clear
  aperture is 90% of the diameter. `nominal` is the thick-lens paraxial focal length at the design wavelength.
- The asphere is flat towards the collimated beam and a hyperboloid of conic -n^2 towards the focus, which is
  free of spherical aberration on axis at its design wavelength (closed form), with its back focal length equal
  to its focal length, measured from the curved vertex.
- Coatings set the band a part is specified for (`wavelength_range_nm`) and, on a lens, a residual reflectance per
  face inside it (`ar_reflectance`, AR_RESIDUAL); an uncoated lens reflects as bare glass (Fresnel).
- Cylindrical lenses are plano-convex N-BK7, coated A, square (25.4 and 12.7 mm), on every third rung of the same
  tooling from 1.5 x their size, curved along their width (`cylinder_deg` 90); they stand in a clamp holder.
- Flat optics come by band (400-700 and 700-1100 nm): mirrors, beamsplitters, and per band a long-pass dichroic
  plate and a long-pass filter whose reflectance and transmittance are edges in wavelength; and per band two ruled
  reflection gratings, 25.4 mm round, whose first-order efficiency is a band in wavelength.
- Laser-combining dichroic plates: a long-pass (GDL25) and a short-pass (GDS25) at each of ten seeded edges
  across 400-700 nm, 8 nm transitions, and a thin kinematic mount (GKM-25T) a beam can pass through at 45 degrees.
- Polarization optics by band: a linear polarizer, a zero-order half- and quarter-wave plate at a seeded design
  wavelength, polarizing beamsplitter cubes (25.4 and 12.7 mm, lossless, by their extinction ratios) and a 45 degree
  Faraday rotator at a seeded design wavelength; a rotation mount turns the polarizers and waveplates.
- Coatings that treat s and p light apart, by band: partially reflecting plates for a cavity's input (GIC25), with
  their s and p transmittance at a seeded angle near 45 degrees, and a thin-film polarizer plate at 56 degrees (GTFP25).
- Silicon photodiode power sensors (25.4 and 12.7 mm housings) and a beam dump, held in the ring mounts: the housing
  is the part's diameter, the sensitive (absorbing) area its clear aperture; the face around it stops light.
- On-axis concave parabolic mirrors (GPM, conic -1), 25.4 and 50.8 mm, at three seeded focal lengths per size, in
  the flat mirrors' coatings; the 50.8 mm ones sit in their own kinematic mount (GKM-50, from 72 mm beam height).
- Prisms (`_prisms`): equilateral dispersing prisms in N-BK7 and N-SF11, N-BK7 wedge plates at four seeded small
  angles, a dove prism whose length maps its axis onto itself, and two N-SF11 anamorphic prisms at seeded apex
  angles (sold singly, used in pairs), all standing on a prism table (GPT-25, a platform mount).
- Axicons (GAX25) by band: fused silica cones of six seeded base angles from about 0.5 to 20 degrees, each the
  phase plate of its cone (`phase: {axicon: {cone_deg, material}}`), in the ring mount.
- Acousto-optic cells: three AOMs (TeO2 per band, fused silica in the near infrared) and a TeO2 slow-shear AOD
  with a seeded centre frequency (80-200 MHz), aperture and peak efficiency, in round housings for the housing clamp.
- Gaussian soft apertures (GSA25) by band: graded neutral density filters whose transmission falls as a Gaussian of
  four seeded 1/e^2 radii from about 0.8 to 5 mm (`transmission_profile: {gaussian: {radius}}`), in the ring mount.
- Hardware is one family on 12.7 mm posts. Its dimensions are the engine's own model, so there is no vendor body.
- Prices are a formula (kind, glass, size, shape, coating), set so that the trade-offs of a real catalog remain:
  a coating costs, an asphere costs about nine singlets, a kinematic mount about two and a half fixed ones.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from . import catalog

# Keep existing imports of design constants and optical helpers working.
from .generic_base import (  # noqa: F401
    AR_RESIDUAL,
    COATINGS,
    DIRECTORY,
    EDGE,
    FIRST,
    GENERATOR,
    GLASSES,
    HEADER,
    LONGEST_RADIUS,
    MIN_RADIUS_PER_DIAMETER,
    NEGATIVE_CENTRE,
    SEED,
    VENDOR,
    VERSION,
    _sag,
    index,
    paraxial,
    tooling,
)
from .generic_coatings import (  # noqa: F401
    GLAN,
    MULTI_ORDER,
    MULTI_ORDER_AT,
    ROTATOR_LENGTH,
    WAVEPLATE2_RANGES,
    WAVEPLATE12_AT,
    _polarization,
    _polarization2,
    _sp_coated,
)
from .generic_devices import (  # noqa: F401
    _FIBERS,
    _FIBERS2,
    AOM_HOUSING,
    AOM_Q,
    CAMERA_FRONT,
    FIBER_NA,
    _acousto_optics,
    _acousto_optics2,
    _apertures,
    _apertures2,
    _fibers,
    _fibers2,
    _sensors,
    _sensors2,
)
from .generic_filters import (  # noqa: F401
    FLUORESCENCE_LADDER_NM,
    LONGPASS2_LADDER_NM,
    ND_DENSITIES,
    REFLECTIVE_ND_DENSITIES,
    SHORTPASS_LADDER_NM,
    SOFT_JITTER,
    SOFT_LADDER_MM,
    SOFT_PEAK,
    VORTEX_CHARGES,
    _filters2,
    _gratings2,
    _phase_plates2,
    _soft_apertures,
    soft_aperture_radii,
)
from .generic_flats import (  # noqa: F401
    _BANDS,
    COMBINER_BAND,
    COMBINER_JITTER_NM,
    COMBINER_LADDER_NM,
    COMBINER_PRICE,
    COMBINER_SHARES,
    COMBINER_WIDTH_NM,
    _combiners,
    _flats,
    _gratings,
    combiner_edges,
)
from .generic_hardware import (  # noqa: F401
    HOLDER_HEIGHTS,
    POST_LENGTHS,
    _clamps,
    _hardware,
    _hardware2,
)
from .generic_lenses import (  # noqa: F401
    ACHROMAT_COLOURS,
    ACHROMAT_GLASSES,
    FLINT_CENTRE,
    SIZE_PRICE,
    _achromats,
    _aspheres2,
    _cylinders,
    _cylinders2,
    _lenses,
    _lenses2,
    focal_lengths,
)
from .generic_prisms import (  # noqa: F401
    ANAMORPHIC2_APEX_DEG,
    ANAMORPHIC_APEX_DEG,
    ANAMORPHIC_FACE,
    ANAMORPHIC_HEIGHT,
    ANAMORPHIC_NM,
    AXICON_DESIGN,
    AXICON_EDGE,
    AXICON_EFFICIENCY,
    AXICON_JITTER,
    AXICON_LADDER_DEG,
    DOVE2_APERTURE,
    DOVE_APERTURE,
    EQUILATERAL2_SIDE,
    EQUILATERAL_SIDE,
    PRISM2_GLASSES,
    PRISM_GLASSES,
    RIGHT_ANGLE_LEGS,
    WEDGE2_DEG,
    WEDGE_CENTRE,
    WEDGE_DEG,
    WEDGE_SIZE,
    _axicons,
    _prisms,
    _prisms2,
    axicon_cones,
)
from .generic_reflectors import (  # noqa: F401
    DICHROIC2_LADDER_NM,
    LASER_LINE_JITTER_NM,
    LASER_LINE_LADDER_NM,
    MIRROR_SIZE_PRICE,
    MIRROR_THICKNESS,
    NIR_COMBINER_BAND,
    NIR_COMBINER_LADDER_NM,
    _mirrors2,
    _parabolas,
    _splitters2,
    laser_lines,
)

# The second series uses generator version 2 and its own seeded streams. first_series() still lists
# the original 275 records. Only their generator metadata changed when the module was renamed.


def first_series(kind: str | None = None) -> list[dict]:
    """The generated parts of the first series (generator version FIRST, 275 records), of one kind or all, in catalog
    order. Parts added by a later version are not among them, so a selection drawn from this list stays what it was
    when the catalog grows."""
    first = f"{GENERATOR} {FIRST}"
    return [r for r in catalog.list_parts(kind, VENDOR) if r["source"]["generator"] == first]


def _series2(seed: int) -> list[dict]:
    """The second series (generator version 2), in a fixed order."""
    return (_lenses2(seed) + _aspheres2(seed) + _cylinders2(seed) + _achromats(seed) + _mirrors2(seed)
            + _splitters2(seed) + _filters2(seed) + _polarization2(seed) + _prisms2(seed) + _gratings2(seed)
            + _phase_plates2(seed) + _apertures2(seed) + _sensors2(seed) + _fibers2(seed) + _acousto_optics2(seed)
            + _hardware2(seed))


def records(seed: int = SEED) -> list[dict]:
    """Every generated record, in a fixed order. Part numbers are unique (checked)."""
    out = (_lenses(seed) + _cylinders(seed) + _flats(seed) + _gratings(seed) + _polarization(seed) + _fibers(seed)
           + _sensors(seed) + _apertures(seed) + _hardware(seed) + _clamps(seed) + _combiners(seed) + _parabolas(seed)
           + _prisms(seed) + _axicons(seed)
           + _acousto_optics(seed) + _sp_coated(seed) + _soft_apertures(seed)
           + _series2(seed))
    names = [r["part_number"] for r in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise catalog.CatalogError(f"the generator gives these part numbers twice with seed {seed}: {', '.join(twice)}")
    return out


class _Dumper(yaml.SafeDumper):
    """Mappings as blocks, lists on one line: the layout of the hand-written records."""


_Dumper.add_representer(list, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True))


def render(record: dict, seed: int = SEED) -> str:
    version = record["source"]["generator"].rsplit(" ", 1)[1]  # the series that added the part
    return HEADER.format(version=version, seed=seed) + yaml.dump(record, Dumper=_Dumper, sort_keys=False,
                                                                 default_flow_style=False, width=110)


def _files(seed: int) -> dict[str, str]:
    return {r["part_number"].replace("/", "_") + ".yaml": render(r, seed) for r in records(seed)}


def stale(directory: Path | None = None, seed: int = SEED) -> list[str]:
    """Files in the directory that are not what the generator gives: changed, missing or left over."""
    directory = Path(directory or DIRECTORY)
    want = _files(seed)
    have = {p.name: p.read_text(encoding="utf-8").replace("\r\n", "\n") for p in directory.glob("*.yaml")} if directory.is_dir() else {}
    return sorted(name for name in set(want) | set(have) if want.get(name) != have.get(name))


def write(directory: Path | None = None, seed: int = SEED) -> dict:
    """Replace the directory's records by the generator's. Returns what changed."""
    directory = Path(directory or DIRECTORY)
    changed = stale(directory, seed)
    want = _files(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for name in changed:
        if name in want:
            (directory / name).write_text(want[name], encoding="utf-8", newline="\n")
        else:
            (directory / name).unlink()
    catalog._records.cache_clear()
    return {"directory": str(directory), "seed": seed, "parts": len(want), "written": changed}
