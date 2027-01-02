"""Packed table columns, ray status codes and scalar queries for the C++ tracer.

The corresponding native layout is in native/core/physics.h. Packing adds a leading scene
axis to each table so a single kernel call can process several scenes.
"""

import math

from .._native import native

KIND = {"refract": 0, "mirror": 1, "split": 2, "detector": 3, "monitor": 4, "ideal": 5, "absorber": 6, "edge": 7,
        "filter": 8, "phase": 9, "phase_mirror": 10, "polarizer": 11, "waveplate": 12, "faraday": 13, "pbs": 14}
(_REFRACT, _MIRROR, _SPLIT, _DETECTOR, _MONITOR, _IDEAL, _ABSORBER, _EDGE, _FILTER, _PHASE, _PHASE_R, _POLARIZER,
 _WAVEPLATE, _FARADAY, _PBS) = range(15)
SHAPE = {None: -1, "rectangle": 0, "ellipse": 1, "circle": 2, "annulus": 3, "polygon": 4}

# Surface float columns: origin (3), R row-major (9, R[i, j] at R0 + 3 i + j, columns are the local axes), ...
# WY weighs the local y terms of the surface: 1 for a surface of revolution, 0 for a cylinder curved along local x
# only (its sag depends on x alone). With 1 every product it enters is exact, so it changes no bit of the others.
# A phase surface (kinds phase, phase_mirror: a grating, a phase plate): the order of its traced order j at PH_M + j
# (j < I_NORD <= NORD_MAX), the design wavelength in mm of a phase given as an optical path (PH_WL0; 0: a phase in
# radians, which acts at each ray's own wavelength) and the charge of a vortex term (PH_VORTEX); the slope of a
# radial (axicon) term c r in rad / mm at PH_AXICON (c < 0: towards the axis). A blazed grating
# (I_BLAZE 1): the tangent of its facet angle (BL_TAN, signed: positive favours the positive orders; the facet depth is
# that times the local period) and its peak efficiency for light polarized along the grooves (BL_S) and across them
# (BL_P). An acousto-optic cell (I_BLAZE BRAGG, _bragg) uses the same three columns: its interaction length in mm
# (BR_L), its first-order efficiency at the Bragg angle (BR_ETA) and its crystal's index (BR_N).
O, R0, C, K1, APRAD, STOPRAD, EDGE0, EDGE1, REFL, TRANS, FOCAL, AP0, AP1, BR2, WY = (
    0, 3, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
NORD_MAX = 8
PH_M = 25
PH_WL0, PH_VORTEX, BL_TAN, BL_S, BL_P = 33, 34, 35, 36, 37
BR_L, BR_ETA, BR_N = BL_TAN, BL_S, BL_P
# A mirror's, split's or filter's reflectance (j = 0) and transmittance (j = 1) where it is a spectrum that moves with
# the angle of incidence (scene.Spectrum with an n_eff; pack_spectra): 1 / n_eff^2 at SPEC + 2 j and
# sqrt(1 - sin^2(design angle) / n_eff^2) at SPEC + 2 j + 1.
SPEC = 38
# Polarization elements (scene.POLARIZING_KINDS): POL_C, POL_S the cosine and sine of a polarizer's transmission axis
# or a waveplate's fast axis in local x, y (from x toward y), or of a Faraday rotator's turn, or of a plain split's
# reflection phase (its r against its t: 0, 1 for the lossless i); POL_X a polarizer's
# Tmin / Tmax (1 / extinction ratio, 0 for an ideal one) or a waveplate's retardance as an optical path in mm
# ((order + retardance) x design wavelength); PBS_TS, PBS_TP, PBS_RS, PBS_RP a polarizing beamsplitter's power
# fractions (scene.pbs_shares).
POL_C, POL_S, POL_X, PBS_TS, PBS_TP, PBS_RS, PBS_RP = 42, 43, 44, 45, 46, 47, 48
PH_AXICON = 49
# A coating that treats s and p light apart (I_SP 1; scene.Surface.sp_coated): its p light's spectra that move with
# the angle of incidence as SPEC holds the s light's (j = 2 reflectance, 3 transmittance; _spectral), and the cosine
# and sine of the phase of its reflected p amplitude against its reflected s one (SP_C, SP_S).
SPEC_P, SP_C, SP_S = 50, 54, 55
# A graded-transmission filter (an apodizer; I_PROF > 0, _profile): its profile's 1/e^2 radius (unused by a table)
# at PR_W and its second number at PR_B (a super-Gaussian's order, an inverse Gaussian's floor).
PR_W, PR_B = 56, 57
# A toroidal face (I_TOR 1; scene.Surface.curvature_y, _toroid_terms): the curvature of its sweep, 1 / the radius of
# the circle its local x-z profile (C, K1 and the asphere terms) is swept about an axis parallel to local x on.
CY = 58
# The tilted back of a plate intersects its cylindrical barrel in an ellipse. AP_COS projects
# local x onto the round aperture. EDGE_X,Y are the axial rim slopes in the front frame.
AP_COS, EDGE_X, EDGE_Y = 59, 60, 61
STOP_X, STOP_Y = 62, 63  # physical half lengths of a rectangular mirror, independently of its coating aperture
NF = 64
# Surface int columns. A phase surface's polynomial phase is in the asphere array (it has no asphere terms of its
# own): I_NPHASE is its degree + 1 (0: none), its coefficients in the order of _phase. I_NORD: its traced orders.
# I_NSPEC + j: the samples of that spectrum (pack_spectra; 0: the fraction is the index table's, the same at every
# angle). I_BLAZE: 1 for a blazed grating (its efficiencies from the facet, _blaze), BRAGG for an acousto-optic cell
# (_bragg), else 0.
I_KIND, I_SHAPE, I_NASPH, I_NPOLY, I_NPHASE, I_NORD, I_NSPEC, I_BLAZE = 0, 1, 2, 3, 4, 5, 6, 8
BRAGG = 2
# I_NSPEC_P + j: those of the p light's spectra (j = 0, 1) of a coating that treats s and p apart (I_SP 1; else 0).
# I_SP >= 2 counts angular intervals of a two-sided complex film in the eight spectral rows.
I_NSPEC_P, I_SP = 9, 11
# I_PROF: a filter's transmission profile (PROFILE; 0 none), I_NPROF the samples of a table one, whose radii (mm) are
# in the asphere array at 0 .. n - 1 and its transmission at n .. 2 n - 1 (a filter has no asphere or phase terms).
I_PROF, I_NPROF = 12, 13
PROFILE = {"gaussian": 1, "super_gaussian": 2, "inverse_gaussian": 3, "table": 4}
# I_TOR: 1 for a toroidal face (CY; its sag is _toroid_terms', solved by Newton's method as an asphere's), else 0.
I_TOR = 14
I_SPEC_OFFSET = 15  # first column of this coating in the scene's eight spectral rows
NI = 16
# Body float columns: centre (3), the local axes in world coordinates (9, component j of axis i at B_AX + 3 i + j),
# half sizes (3), round, bore radius, bore offset along local z from the centre, bore end (nan: open), bounding radius
# squared, coincident front optical surface index + 1 (0: none). If a scene has convex blockers, rows also have a
# plane count at NB (0 for ordinary bodies), then that many (unit world normal, offset from body centre) rows of four.
B_C, B_AX, B_H, B_ROUND, B_BORE, B_BOREZ, B_BOREEND, B_BR2, B_FRONT = 0, 3, 12, 15, 16, 17, 18, 19, 20
NB = 21
# The spatial index of a scene (packing.pack_index; _nearest_indexed): a bounding volume hierarchy whose nodes are
# boxes along the world axes, in depth-first order. Node floats: the box's low corner (X_LO, 3) and high corner (X_HI,
# 3). Node ints: X_FIRST and X_COUNT, the node's run in the object list (X_COUNT 0: an inner node, whose first child is
# the next node), and X_SKIP, the node after its subtree. An object in the list is a surface below the scene's own
# surface count n, else body (object - n).
X_LO, X_HI, NX = 0, 3, 6
X_FIRST, X_COUNT, X_SKIP, NXI = 0, 1, 2, 3

# Ray status after `interact`.
# GHOST: a refracted ray whose Fresnel reflection goes on as a child (a ghost ray, see _interact_ray).
# EVANESCENT: a ray none of whose diffraction orders at a phase surface propagates: it stops there. DIFFRACTED: a ray
# that goes on in a phase surface's first propagating order while more of its orders propagate (children, made by
# `orders`).
(CONTINUES, ESCAPED, BLOCKED, RING, EDGE_STOP, DETECTED, FROM_BEHIND, MONITORED, ABSORBED, SPLIT, GHOST, EVANESCENT,
 DIFFRACTED) = range(13)

_INF, _PI, _TWO_PI = math.inf, math.pi, 2 * math.pi
NEWTON_TOL = 1e-9
ASPHERE_SAMPLES = 64
ASPHERE_BISECTIONS = 60


# Columns of the index table: the index before and after the surface, and the reflectance of its coating (BARE where
# the surface is bare glass at that wavelength: the Fresnel equations decide); then the power fractions a mirror,
# split or filter surface reflects (NT_REFL) and transmits (NT_TRANS) at that wavelength; for a phase surface the
# same two columns hold the efficiency of its first traced order (NT_EFF1) and of its second (NT_EFF2), and NT_EFFX on
# those of its third and later (eff_column; unused on a blazed grating, whose facet sets them). NT_WL: the vacuum
# wavelength itself, in mm, on every surface (what a phase surface turns a phase into a path with). NT_FACET: the index
# of a blazed transmission grating's teeth (its blaze material). NT_REFL_P, NT_TRANS_P: the fractions of p light of
# a coating that treats s and p apart (I_SP 1), whose NT_REFL and NT_TRANS are then those of s light.
NTAB_COLS, BARE = 6 + NORD_MAX - 2 + 2, -1.0
NT_REFL, NT_TRANS, NT_WL = 3, 4, 5
NT_FILM = 6  # offset of this wavelength in a splitter plate stack (overlaps phase orders)
NT_REFL_P, NT_TRANS_P = 6 + NORD_MAX - 2, 7 + NORD_MAX - 2
NT_EFF1, NT_EFF2, NT_EFFX, NT_FACET = NT_REFL, NT_TRANS, 6, 0


# Single-surface queries use the same functions as the batched trace.
_surface = native._surface
_asphere_terms = native._asphere_terms
_asphere_span = native._asphere_span
_asphere_slope = native._asphere_slope
_asphere_bracket = native._asphere_bracket
_asphere_root = native._asphere_root
_normal_world = native._normal_world
_tir = native._tir


# The packing (packing.py), re-exported. Imported last: packing.py imports the column layout above from here, so
# either module may be imported first.
from .packing import (  # noqa: E402, F401
    _bound_r2,
    _fraction,
    _near_extent,
    _sag_bound,
    eff_column,
    index_table,
    pack_geometry,
    pack_index,
    pack_spectra,
    phase_coefficients,
    phase_degree,
    split_phase,
    stack,
)
