"""Lens prescriptions from Zemax (.zmx, .zar) and CODE V (.seq) files.

`read_lens_file` reads a file into its surfaces (in mm, radii signed as in the file: positive when the centre of
curvature lies further along the light, which is the engine's convention with the element axis along the light).
`lens_audit` holds a catalog lens record against such a file, number by number; `lens_record` turns a file into a
draft record for a part not in the catalog yet.

The readers are small and our own: they keep each surface's raw numbers and glass name, and report by surface what
the engine cannot represent (odd aspheres, toroids with terms of their own, CODE V toroids, gratings, tilts, an r^2
term, cemented groups, coatings) instead of dropping it. A plain cylinder (Zemax TOROIDAL without a radius of rotation
or terms of its own, CODE V CYL) is read as one: a cylindrical lens, curved in the file's y-z plane
(`cylinder_deg: 90`); a Zemax TOROIDAL with a radius of rotation and no terms of its own is a toroidal face,
`[y-z radius, radius of rotation]` with `cylinder_deg: 90`. Vendor files are never bundled: every function takes a local path.

The package is split by responsibility; this module is its entry point and re-exports every name of the parts:
`model` (LensFile, Surface, LensFileError, shared reading helpers), `zemax` and `codev` (one reader each), `lenses`
(read_lens_file, glass names, the glass elements of a file and their numbers), `audit` (lens_audit, TOLERANCE) and
`record` (lens_record, record_yaml, import_lens).
"""

from __future__ import annotations

from .audit import TOLERANCE as TOLERANCE
from .audit import _compare as _compare
from .audit import _compare_group as _compare_group
from .audit import _cylinder_rows as _cylinder_rows
from .audit import _model_glass as _model_glass
from .audit import _outline_rows as _outline_rows
from .audit import _row as _row
from .audit import _sag as _sag
from .audit import lens_audit as lens_audit
from .codev import _CODEV_ASPH as _CODEV_ASPH
from .codev import _CODEV_DIM as _CODEV_DIM
from .codev import _CODEV_FLAG as _CODEV_FLAG
from .codev import _CODEV_SKIP as _CODEV_SKIP
from .codev import _codev_glass as _codev_glass
from .codev import _codev_tokens as _codev_tokens
from .codev import read_codev as read_codev
from .lenses import _CATALOG_SUFFIXES as _CATALOG_SUFFIXES
from .lenses import _SILICA as _SILICA
from .lenses import Element as Element
from .lenses import _coatings as _coatings
from .lenses import _pick as _pick
from .lenses import _same_glass as _same_glass
from .lenses import _size as _size
from .lenses import cemented as cemented
from .lenses import elements as elements
from .lenses import glass_name as glass_name
from .lenses import group_numbers as group_numbers
from .lenses import lens_numbers as lens_numbers
from .lenses import read_lens_file as read_lens_file
from .model import _FLAT as _FLAT
from .model import MIRROR_PROBLEM as MIRROR_PROBLEM
from .model import LensFile as LensFile
from .model import LensFileError as LensFileError
from .model import Surface as Surface
from .model import _decode as _decode
from .model import _float as _float
from .model import _plain as _plain
from .model import _scale as _scale
from .model import _trim as _trim
from .record import _check_geometry as _check_geometry
from .record import _group_record as _group_record
from .record import _outline as _outline
from .record import _outline_from as _outline_from
from .record import _shape as _shape
from .record import _yaml_number as _yaml_number
from .record import import_lens as import_lens
from .record import json_safe as json_safe
from .record import lens_record as lens_record
from .record import record_yaml as record_yaml
from .zemax import _UNIT_MM as _UNIT_MM
from .zemax import _ZEMAX_TYPES as _ZEMAX_TYPES
from .zemax import _zemax_text as _zemax_text
from .zemax import read_zemax as read_zemax
