"""Scene description: a YAML file of sources and elements, expanded into surfaces.

Conventions: lengths in mm, the table is the xy plane, z is up.
An element's `axis` is its optical axis (for a mirror, its normal). `yaw_deg` is the
angle of the axis from +x about z; `pitch_deg` tilts it up out of the table plane.

The scene layer is this package; every name is re-exported here, so `optomech.scene` is its one entry point and
all validation lives in it (errors say what to change):
  values.py        SceneError, single-value checks, frames from an axis, sag
  spectra.py       Spectrum and ModeField, and the scene's forms of them
  model.py         Scene, Source, Element, Surface, Aperture, Variable, Target, Optimize
  phase.py         gratings and phase plates (orders, blaze, Zernike terms), acousto-optic cells
  polarization.py  polarizers, waveplates, Faraday rotators, polarizing cubes, a source's polarization
  elements.py      an element entry into its surfaces (lenses, mirrors, splitters, filters, detectors)
  lens_specs.py    lens prescriptions, curvatures and outline checks
  reflectors.py    mirror and splitter substrates, curvature, power and phase
  apodizer.py      a filter's transmission_profile: graded transmission across its face (soft apertures)
  prism.py         prisms: a convex outline extruded, its faces placed in the element frame
  targets.py       the optimize block: variables and targets
  source_specs.py  source validation and ray launches
  spectral_checks.py  dispersion, spectra and mode fields across the scene
  build.py         scene_from_dict, load_scene, obstacles and scene-wide checks
  sequential.py    ordered lens prescriptions for design and bench export
  derive.py        Nominal: copies of a built scene that differ from it only in poses (the tolerance copies)
"""

from __future__ import annotations

from .apodizer import (  # noqa: F401
    _TRANSMISSION_PROFILE_FORM,
    PROFILE_FORMS,
    PROFILE_SAMPLES_MAX,
    TransmissionProfile,
    _transmission_profile,
)
from .build import (  # noqa: F401
    _SOURCE_KEYS,
    _SOURCE_TYPES,
    COUPLING_MODELS,
    GHOST_ORDER_MAX,
    LINE_SHAPES,
    MAX_RELATIVE_LINEWIDTH,
    WAVE_MIN_RAYS,
    _build_obstacle,
    _build_source,
    _check_dispersion_ranges,
    _check_mode_fields,
    _check_spectra,
    _coupling_model,
    _ghost_order,
    _linewidth,
    _min_child_power,
    check_rays,
    load_scene,
    scene_from_dict,
    set_rays,
)
from .coatings import PlateCoating, plate_table  # noqa: F401
from .derive import POSE_KEYS, Nominal, _clone, _same  # noqa: F401
from .elements import (  # noqa: F401
    _APERTURE_FORMS,
    _ASPHERE,
    _GRATING_CHOICES,
    _GROUP,
    _PARAMS,
    _PBS_KEYS,
    _PLACEMENT,
    _POLARIZATION_CHOICES,
    _PRISM_CHOICES,
    _SINGLET,
    _aperture,
    _ar_coating,
    _build_element,
    _fractions,
    _lens_prescription,
    _split_phase,
    splitter_phase_range,
)
from .model import (  # noqa: F401
    C_MM_MHZ,
    POLARIZATION_TYPES,
    POLARIZING_KINDS,
    Aperture,
    DerivedSurfaces,
    Element,
    Optimize,
    Scene,
    Source,
    Surface,
    Target,
    Variable,
    surface_sag,
    surface_sag_xy,
)
from .phase import (  # noqa: F401
    ORDERS_MAX,
    ZERNIKE_MAX,
    _aom_surface,
    _blaze,
    _check_total,
    _orders,
    _phase_surface,
    _poly_mul,
    _reflects,
    _whole,
    acoustic_period_mm,
    axicon_angle,
    noll,
    zernike_terms,
)
from .polarization import (  # noqa: F401
    _ANGLE_MEANS,
    _POLARIZATION_FORMS,
    _RETARDANCE,
    _SP_FRACTIONS,
    _angle,
    _polarization_surface,
    _polarizing,
    _ratio,
    _source_polarization,
    _sp_phase,
    _sp_sides,
    pbs_shares,
)
from .prism import _PROFILE_FORM, _ground, _prism, _profile, place_face, prism_corners, prism_frame  # noqa: F401
from .sequential import load_prescription, prescription_from_dict, validate_geometry  # noqa: F401
from .spectra import (  # noqa: F401
    _SPECTRUM_FORMS,
    AOI_DEFAULT,
    N_EFF_DEFAULT,
    ModeField,
    Spectrum,
    _check_sum,
    _mode_field,
    _ramp,
    _spectrum,
    _spectrum_curve,
    _value_at,
)
from .targets import (  # noqa: F401
    _ANGLES,
    _COORDS,
    BEAM_MEASURES,
    MEASURES,
    POLARIZATION_MEASURES,
    POLARIZATION_VARIES,
    WAVE_MEASURES,
    _build_optimize,
    _build_target,
    _build_variable,
    needs_field,
)
from .values import (  # noqa: F401
    CAD_MISSING,
    CAD_MODULES,
    FLAT_WORDS,
    SceneError,
    Vec,
    _axis,
    _check_keys,
    _coefficients,
    _cross,
    _curvature,
    _is_number,
    _norm,
    _number,
    _offset,
    _positive,
    _turned,
    _vec,
    frame_from_axis,
    is_flat_radius,
    sag,
    toroid_reaches,
    toroid_sag,
)

# Public schema access for clients validating a partial scene.
build_target = _build_target
element_keys = frozenset(_PLACEMENT | {"flip"} | set().union(*(allowed for allowed, _ in _PARAMS.values())))
