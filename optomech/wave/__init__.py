"""Wave optics on the ray trace: every ray of a wave source carries a Gaussian beamlet.

A wave source's field in its launch plane is written as a sum of Gaussian beamlets, one per ray
(Gaussian beam decomposition). The tracer carries each beamlet's centre along its ray, and four
neighbouring rays, offset in position and direction at launch, give the ray's local transfer
matrix from the launch plane to a detector. That matrix is in canonical coordinates on the two
planes (position in the plane, and the direction cosines along the plane), so it carries the
beamlet's complex curvature Q and amplitude through every surface the ray meets. The field at a
detector is then the sum of its beamlets: Gaussian beam propagation, diffraction at focus and the
overlap with a fibre mode all follow from it.

A beam is cut into beamlets in one of two ways, chosen per source when it is launched:
- 'position': beamlets side by side across the launch plane, for a beam that is wide where it
  meets the optics (a laser).
- 'angle': beamlets that all pass through the waist, one per direction, for a beam that leaves a
  small waist (a fibre tip) and is wide at the first optic.
For a Gaussian beam both sum to the exact field. A beamlet follows its ray to first order, so the
optics' aberrations are resolved down to the beamlet size where it meets them; beamlets are sized
per detector to stay as small as they can over the path to it.

Lengths are mm. Fields are scalar and paraxial about each detector's axis, and taken in air at the
detector.

optomech.wave is the one entry point: it re-exports every name of its modules, each building on those above it.
- matrices: the 2 x 2 complex algebra of Q, A + B Q and sqrt det on the Gouy branch
- launch: a wave source cut into rays and beamlets (Launch), beamlet widths and starts, path-key constants
- beamlets: Beamlets at a detector, groups, subsets, paths and copies, tilt and expansion errors
- field: the field on points of the plane (compiled sums), irradiance, grids, intensity
- power: the exact field power from pair overlaps (compiled _pair_kernel, PAIR_SLICES), shares, launch shares,
  and the products of paths a port sees, weighed by a linewidth's degree of coherence (port_products)
- edge: what a cut beam's field lacks (edge_power, edge_share) and held_power
- moments: second moments, ISO 11146 windows, principal axes, caustic, beam()
- coupling: fibre mode overlaps and coupling, its residuals, port power and visibility
- phases: branch signs, the line foci a ray crossed (count_foci), focus signs, reflection phase
- attach: each hit's beamlet at a detector, arrivals across seams, beam pieces and cut edges
- paraxial: the cheap fibre coupling (the default, `coupling: {model: paraxial}`): each Gaussian source's beam along
  its chief ray, overlapped with the mode in closed form, times the Marechal factor of the rays' wavefront error.
  Kept as a module (wave.paraxial), its names not re-exported: they mirror coupling's
"""

from __future__ import annotations

from . import paraxial as paraxial
from .attach import _SEED_STEPS as _SEED_STEPS
from .attach import SEAM as SEAM
from .attach import SEAM_PHASE as SEAM_PHASE
from .attach import SEAM_POWER as SEAM_POWER
from .attach import _arrivals as _arrivals
from .attach import _copy_free_paths as _copy_free_paths
from .attach import _expansion_residuals as _expansion_residuals
from .attach import _other_path as _other_path
from .attach import _power_match as _power_match
from .attach import _seam_maps as _seam_maps
from .attach import _spread_error as _spread_error
from .attach import attach as attach
from .beamlets import MAX_PATHS as MAX_PATHS
from .beamlets import Beamlets as Beamlets
from .beamlets import PathBudgetError as PathBudgetError
from .beamlets import _beamlet_radius as _beamlet_radius
from .beamlets import _coherence as _coherence
from .beamlets import _copy_rows as _copy_rows
from .beamlets import _tilt_error as _tilt_error
from .beamlets import check_path_budget as check_path_budget
from .beamlets import check_path_count as check_path_count
from .beamlets import components as components
from .beamlets import expansion_error as expansion_error
from .beamlets import groups as groups
from .beamlets import launch_support as launch_support
from .beamlets import path_count as path_count
from .beamlets import paths as paths
from .beamlets import subset as subset
from .coupling import HIGHER_MODES as HIGHER_MODES
from .coupling import RESIDUALS_PER_SOURCE as RESIDUALS_PER_SOURCE
from .coupling import ProjectionError as ProjectionError
from .coupling import _port as _port
from .coupling import coupling as coupling
from .coupling import coupling_residuals as coupling_residuals
from .coupling import group_indices as group_indices
from .coupling import mode_overlaps as mode_overlaps
from .coupling import mode_radius as mode_radius
from .coupling import mode_share as mode_share
from .coupling import port_power as port_power
from .coupling import port_residuals as port_residuals
from .coupling import total_coupling as total_coupling
from .coupling import visibility as visibility
from .edge import _copies as _copies
from .edge import edge_power as edge_power
from .edge import edge_share as edge_share
from .edge import held_power as held_power
from .edge import mode_power as mode_power
from .field import _field_power as _field_power
from .field import _field_sum as _field_sum
from .field import _grid as _grid
from .field import field as field
from .field import field_at as field_at
from .field import intensity as intensity
from .field import irradiance as irradiance
from .launch import _GOLDEN as _GOLDEN
from .launch import COPY_SEED as COPY_SEED
from .launch import DIFFERENTIAL as DIFFERENTIAL
from .launch import MIN_FIELD_POWER as MIN_FIELD_POWER
from .launch import NEIGHBOURS as NEIGHBOURS
from .launch import OVERLAP as OVERLAP
from .launch import PATH_MODULUS as PATH_MODULUS
from .launch import PATH_MULTIPLIER as PATH_MULTIPLIER
from .launch import TILT_TARGET as TILT_TARGET
from .launch import TRUNCATION as TRUNCATION
from .launch import WIDTHS as WIDTHS
from .launch import FieldError as FieldError
from .launch import Launch as Launch
from .launch import _found as _found
from .launch import beamlet_start as beamlet_start
from .launch import beamlet_widths as beamlet_widths
from .launch import footprint as footprint
from .launch import gaussian_beam as gaussian_beam
from .launch import launch as launch
from .launch import sunflower as sunflower
from .launch import sunflower_area as sunflower_area
from .matrices import _C as _C
from .matrices import _F as _F
from .matrices import _eye as _eye
from .matrices import _free_space as _free_space
from .matrices import _inverse as _inverse
from .matrices import _inverse_each as _inverse_each
from .matrices import _regular as _regular
from .matrices import _sqrt_gouy as _sqrt_gouy
from .matrices import _transfer as _transfer
from .matrices import sqrt_det as sqrt_det
from .moments import ALIGNED as ALIGNED
from .moments import ISO_FAR as ISO_FAR
from .moments import ISO_WINDOW as ISO_WINDOW
from .moments import ROUND as ROUND
from .moments import Caustic as Caustic
from .moments import Moments as Moments
from .moments import _iso_window as _iso_window
from .moments import _mixing as _mixing
from .moments import _turn as _turn
from .moments import _turned_grid as _turned_grid
from .moments import beam as beam
from .moments import caustic as caustic
from .moments import iso_window as iso_window
from .moments import moments as moments
from .moments import principal_angle as principal_angle
from .phases import FOCUS_MARGIN as FOCUS_MARGIN
from .phases import _branch_signs as _branch_signs
from .phases import _flood_signs as _flood_signs
from .phases import _focus_signs as _focus_signs
from .phases import _reflection_phase as _reflection_phase
from .phases import count_foci as count_foci
from .power import _KEPT_SHARES as _KEPT_SHARES
from .power import _LAUNCH_SHARES as _LAUNCH_SHARES
from .power import PAIR_SLICES as PAIR_SLICES
from .power import POWER_CUT as POWER_CUT
from .power import _add as _add
from .power import _candidates as _candidates
from .power import _copy_sum as _copy_sum
from .power import _gouy_root as _gouy_root
from .power import _launch_key as _launch_key
from .power import _launch_shares as _launch_shares
from .power import _near as _near
from .power import _overlap_one as _overlap_one
from .power import _pair_kernel as _pair_kernel
from .power import _pair_overlaps as _pair_overlaps
from .power import _pair_sum as _pair_sum
from .power import _pair_terms as _pair_terms
from .power import _pol_dot as _pol_dot
from .power import _power_or_zero as _power_or_zero
from .power import beamlet_shares as beamlet_shares
from .power import degree_of_coherence as degree_of_coherence
from .power import field_power as field_power
from .power import kept_shares as kept_shares
from .power import launch_shares as launch_shares
from .power import path_delays as path_delays
from .power import path_products as path_products
from .power import port_products as port_products
