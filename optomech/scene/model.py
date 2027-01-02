"""The built scene: Scene and what it holds (Source, Element, Surface, Aperture, and the optimize block's Variable,
Target and Optimize), with the sag of a built surface. Plain data; scene/build.py and its helpers make and check it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .coatings import PlateCoating
from .spectra import ModeField, Spectrum
from .values import SceneError, Vec, sag, toroid_sag

if TYPE_CHECKING:
    from ..mechanics.shapes import Shape
    from ..rays.bundle import RayBundle
    from .aiming import PupilAim
    from .fiber_ports import FiberPort

# Element types that act on polarization, and the surface kind of each (with a polarizing beamsplitter's, `pbs`): a
# scene with one traces polarization (Scene.polarized).
POLARIZATION_TYPES = {"polarizer": "polarizer", "waveplate": "waveplate", "faraday_rotator": "faraday"}
POLARIZING_KINDS = ("polarizer", "waveplate", "faraday", "pbs")


def traces_polarization(sources, surfaces) -> bool:
    """Whether these sources and surfaces make a scene trace polarization (Scene.polarized; the one rule, also for
    the check of an optimize target before the scene exists)."""
    return (any(s.polarization_given for s in sources)
            or any(s.kind in POLARIZING_KINDS or s.sp_coated or s.film is not None for s in surfaces))


# The speed of light in mm MHz (mm per microsecond): a source's coherence length is C_MM_MHZ / its linewidth in MHz.
C_MM_MHZ = 299792.458

@dataclass(frozen=True)
class Aperture:
    """The opening of a surface in its local x, y (x in the table plane, y up for a level axis), in mm.

    circle: (radius,); rectangle and ellipse: (half width, half height); annulus: (inner radius, outer radius),
    light passes through the hole; polygon: the corner points, in order."""
    shape: str  # circle | rectangle | ellipse | annulus | polygon
    size: tuple[float, ...] = ()
    points: tuple[tuple[float, float], ...] = ()

    @property
    def radius(self) -> float:
        """Distance from the axis to the furthest point of the opening."""
        if self.shape == "polygon":
            return max(math.hypot(*p) for p in self.points)
        if self.shape in ("rectangle",):
            return math.hypot(*self.size)
        return max(self.size)

    @property
    def hole_radius(self) -> float:
        return self.size[0] if self.shape == "annulus" else 0.0

    def outline(self, steps: int = 64) -> list[tuple[float, float]]:
        """The outer edge as a closed list of points (the last is not repeated)."""
        if self.shape == "polygon":
            return list(self.points)
        if self.shape == "rectangle":
            w, h = self.size
            return [(w, h), (-w, h), (-w, -h), (w, -h)]
        a, b = (self.size[0], self.size[0]) if self.shape == "circle" else \
            (self.size[1], self.size[1]) if self.shape == "annulus" else self.size
        return [(a * math.cos(2 * math.pi * i / steps), b * math.sin(2 * math.pi * i / steps)) for i in range(steps)]

    def describe(self) -> str:
        if self.shape == "circle":
            return f"{2 * self.size[0]:g} mm aperture"
        if self.shape in ("rectangle", "ellipse"):
            return f"{2 * self.size[0]:.4g} x {2 * self.size[1]:.4g} mm {self.shape}"
        if self.shape == "annulus":
            return f"{2 * self.size[1]:g} mm annulus with a {2 * self.size[0]:g} mm hole"
        return f"{len(self.points)}-sided polygon aperture"

@dataclass
class Surface:
    name: str
    element: str
    # refract | mirror | split | filter | detector | monitor | absorber | ideal | edge | phase | phase_mirror |
    # polarizer | waveplate | faraday | pbs
    kind: str
    origin: Vec
    frame: tuple[Vec, Vec, Vec]  # rows: local x, y, z axes in world coordinates
    aperture_radius: float
    curvature: float = 0.0
    conic: float = 0.0
    material_before: str | float = "air"  # on the -z side
    material_after: str | float = "air"  # on the +z side
    # Mirrors, splits and filters: power fractions, a number or a Spectrum (by wavelength; kernels.index_table).
    reflectance: float | Spectrum = 1.0
    transmittance: float | Spectrum | None = None  # splits and filters; None means 1 - reflectance
    # A non-circular opening; None means a circle of aperture_radius. aperture_radius is then the
    # distance from the axis to its furthest point.
    aperture: Aperture | None = None
    # Even asphere: A4, A6, ... added to the conic sag as A4 r^4 + A6 r^6 + ... (r in mm).
    asphere: tuple[float, ...] = ()
    focal_length: float = 0.0  # ideal lens only
    # Outer radius of an opaque ring around the aperture (an objective's barrel); 0 for none.
    stop_radius: float = 0.0
    # Lens edge only: the cylinder of aperture_radius around the local z axis (or, with a rectangle aperture, the four
    # sides of that box), between these two local z.
    edge_span: tuple[float, float] | None = None
    # Wedged plates: rear z offset per mm of front x,y on the rim, and projection of the tilted
    # rear x coordinate onto the circular barrel cross-section for aperture and bezel tests.
    edge_slope: tuple[float, float] = (0., 0.)
    aperture_cos: float = 1.
    # A cylinder: curved along local x only (the sag is that of the profile at x; local y runs along the cylinder
    # axis). curvature, conic and asphere then describe that profile.
    cylinder: bool = False
    # A toroid: the profile in local x-z (curvature, conic, asphere) swept about the axis parallel to local x through
    # z = 1 / curvature_y, so curved by curvature_y along local y at the vertex (kernels._toroid_terms). None: not one.
    curvature_y: float | None = None
    # Refracting surfaces only: an anti-reflection coating's residual reflectance (power fraction, any angle and
    # polarization), used inside its band (None: at every wavelength). None means bare: Fresnel reflection.
    coating_reflectance: float | None = None
    coating_band_nm: tuple[float, float] | None = None
    # Phase surfaces (kinds phase and phase_mirror: gratings and phase plates, flat): the phase as terms (i, j, c) of
    # c x^i y^j in local x, y (rad, x and y in mm) and a vortex charge (charge atan2(y, x)); the orders traced (up to
    # kernels.NORD_MAX: the first that propagates goes on, every later one is a child) and the power fraction of each
    # (a number or a Spectrum; None on a blazed grating); the design wavelength of a phase that acts as an optical path
    # (None: a phase in radians at every wavelength).
    phase_terms: tuple[tuple[int, int, float], ...] = ()
    phase_vortex: float = 0.0
    # an axicon's radial term c r (rad, r in mm; c < 0 deflects towards the axis)
    phase_axicon: float = 0.0
    orders: tuple[float, ...] = ()
    efficiencies: tuple = ()
    # A blazed grating (kernels._blaze): the tangent of its facet angle (signed: positive favours the positive orders;
    # None: not blazed), its peak efficiency for light polarized along the grooves and across them, and the material
    # of a transmission grating's teeth.
    blaze_tan: float | None = None
    blaze_peaks: tuple[float, float] = (1.0, 1.0)
    blaze_material: str | float | None = None
    # An acousto-optic cell (kernels._bragg; element type aom): its interaction length (mm), first-order efficiency at
    # the Bragg angle and crystal index; None: not one.
    bragg: tuple[float, float, float] | None = None
    # Also a waveplate's: the wavelength its retardance is given at (always set on a waveplate).
    design_wavelength_nm: float | None = None
    # Polarization (kinds polarizer, waveplate, faraday, pbs). Angles in the
    # surface's local x, y, from x toward y. pol_axis_deg: a polarizer's transmission axis, a waveplate's fast axis.
    # extinction_ratio: a polarizer's Tmax / Tmin (its Tmax is `transmittance`), a pbs's Tp / Ts; inf is ideal.
    # reflected_extinction_ratio: a pbs's Rs / Rp. A waveplate's retardance at wavelength lambda is
    # 2 pi (waveplate_order + retardance_waves) design_wavelength_nm / lambda. rotation_deg: a Faraday rotator's turn
    # of E from local x toward local y for light along +z (the same turn in the lab frame for light along -z).
    pol_axis_deg: float = 0.0
    extinction_ratio: float = math.inf
    reflected_extinction_ratio: float = math.inf
    retardance_waves: float = 0.0
    waveplate_order: int = 0
    # A plain splitter (kind split from a beamsplitter): the phase of its reflected amplitude relative to its
    # transmitted one, deg (r = sqrt(R) exp(i phase), t = sqrt(T)); 90 is the lossless value (splitter_phase_range).
    split_phase_deg: float = 90.0
    rotation_deg: float = 0.0
    # A coating that treats s and p light apart (mirrors, splits and filters; `reflectance: {s: ..., p: ...}` in the
    # scene): `reflectance` and `transmittance` above are then those of s light and these of p light (a number or a
    # Spectrum; transmittance_p None means 1 - reflectance_p where `transmittance` is None too), and sp_phase_deg the
    # phase of the reflected p amplitude against the reflected s one. reflectance_p None: s and p alike (sp_coated).
    reflectance_p: float | Spectrum | None = None
    transmittance_p: float | Spectrum | None = None
    sp_phase_deg: float = 0.0
    # A graded filter (kind filter; scene.apodizer): its power transmission across its face, times `transmittance`
    # (None: the same everywhere).
    profile: Any = None
    # Monitor readout in the surface frame. Propagation is always bidirectional.
    monitor_direction: str = "both"
    film: PlateCoating | None = None
    # A readout selection within a two-way monitor, applied after deciding automatic polarization.
    monitor_selection: str | None = None
    stop_size: tuple[float, float] | None = None  # rectangular rim's outer half lengths in mm

    @property
    def sp_coated(self) -> bool:
        """Whether its coating treats s and p light apart (reflectance_p given): a scene with one traces polarization
        (Scene.polarized)."""
        return self.reflectance_p is not None


@dataclass
class Source:
    name: str
    type: str  # collimated | point | gaussian | rays
    position: Vec
    frame: tuple[Vec, Vec, Vec]
    wavelength_nm: float
    rays: int
    power: float
    diameter: float = 0.0
    half_angle_deg: float = 0.0
    body: tuple[float, float, float] | None = None  # generic laser box: length along the beam, width, height
    waist_diameter: float = 0.0  # gaussian: 1/e^2 intensity diameter at the waist, mm
    waist_position: float = 0.0  # gaussian: where the waist is along the axis from `position`, mm (negative: behind)
    diffraction: bool = False  # collimated: carry the field, so detectors see the diffraction of a flat-top beam
    # The Jones vector (Ex, Ey) along the source's local x (horizontal) and y, unit length, for time dependence
    # exp(-i omega t) (the phase grows with the optical path, exp(i k L), as in wave.py): right circular is
    # (1, -i) / sqrt(2). None: unpolarized (traced, where the scene is polarized, as two incoherent copies along x
    # and y). polarization_given: the scene names it (`polarization: unpolarized` included), which turns
    # polarization on for the scene (Scene.polarized).
    polarization: tuple[complex, complex] | None = None
    polarization_given: bool = False
    # Finite temporal coherence (`linewidth_mhz` or `linewidth_nm` in the scene): the FWHM of the source's line in
    # MHz and its shape (gaussian or lorentzian). None: fully coherent, as before. It weighs the interference of the
    # source's paths at a detector (wave.power.port_products); nothing else reads it.
    linewidth_mhz: float | None = None
    line_shape: str = "gaussian"
    # The medium the source sits in (`medium` in the scene): a material name or a constant index; None: air. Its rays
    # start with that index, so a source inside a lens traces from there.
    medium: str | float | None = None
    # A `rays` source's own rays, in its frame (x, y across its axis, z along it): each ray's offset from `position`
    # (mm), its direction (unit) and its share of the source's power (summing to 1); the first is the chief ray.
    given: tuple[tuple[float, ...], ...] | np.ndarray | None = None
    bundle: RayBundle | None = field(default=None, repr=False, compare=False)
    preview_pupil: np.ndarray | None = field(default=None, repr=False, compare=False)
    spectral_parent: str | None = None  # physical source shared by the wavelength channels
    bundle_name: str | None = None
    bundle_rows: np.ndarray | None = field(default=None, repr=False, compare=False)
    aim: PupilAim | None = None
    fiber_port: FiberPort | None = None
    # LP01 fibre launch. Undo the receiver's shortest rotation
    # onto the detector plane instead of projecting x across the ray.
    reciprocal_basis: bool = False

    @property
    def coherence_length_mm(self) -> float | None:
        """c / linewidth (mm, the FWHM in frequency): about lambda^2 / (linewidth in wavelength). None: coherent."""
        return None if self.linewidth_mhz is None else C_MM_MHZ / self.linewidth_mhz

    @property
    def wave(self) -> bool:
        """Whether the tracer carries this source's field (Gaussian beamlets), not only its rays."""
        return self.type == "gaussian" or self.diffraction


@dataclass
class Element:
    name: str
    type: str
    position: Vec
    axis: Vec
    part: str | None
    surfaces: list[Surface] = field(default_factory=list)
    mount: dict | None = None  # optic_mount, post, post_holder and optional base part numbers
    pixel_um: float | None = None  # detectors: pixel pitch, so the report can speak in pixels
    edge: Surface | None = None  # lenses: the ground rim between the two faces, which stops what reaches it
    mode_field: ModeField | None = None  # detectors: a single-mode fibre face; the report gives the coupling
    # Lenses, mirrors and beamsplitters with a clear aperture: light passes within it, and the rim out to the
    # outer diameter is an opaque bezel (the surfaces' stop ring).
    clear_aperture: float | None = None
    # Flat optics (a mirror, a plate beamsplitter, a filter, a grating, a phase plate, a polarization part) given
    # inline with `thickness`: the body along the axis, in mm, as a catalog record's `mechanical.thickness` (None: not
    # given; mechanics.optic_thickness reads it).
    body_thickness: float | None = None
    cube_side: float | None = None  # side in mm, independent of the diagonal's aperture
    # Mounted elements with a base: the way the base points from the post (deg from +x about z); None: chosen
    # (mechanics._place_bases).
    base_deg: float | None = None
    # How the surfaces stand on the element's pose, as the builder placed them (scene.derive moves an element by
    # these, with the builder's own functions): each surface's offset along the axis from the position (a lens's
    # faces; None: every surface at the position) and the turn of the frame about the axis (a cylinder's
    # cylinder_deg, a grating's groove_deg; None: the frame of the axis as it is).
    face_z: tuple[float, ...] | None = field(default=None, repr=False, compare=False)
    turn_deg: float | None = field(default=None, repr=False, compare=False)
    # A prism or cube: each surface's origin and frame rows in the element frame, which place_face
    # puts in the world.
    face_local: tuple | None = field(default=None, repr=False, compare=False)
    footprint: tuple[float, float] | None = None  # rectangular mirror's full width and height in its face frame
    mount_locks: tuple[str, ...] | None = None  # None for manual hardware, otherwise the locked roles
    # Explicit mount settings leave the installation datum intact. Optics
    # and tracing always see the adjusted position, axis and surface frames.
    install_position: Vec | None = None
    install_axis: Vec | None = None
    adjustment: dict[str, float] = field(default_factory=dict)
    lens_flipped: bool = False
    fiber_port: FiberPort | None = None

    @property
    def outer_radius(self) -> float:
        """The radius of the glass: out to the bezel where there is a clear aperture."""
        s = self.surfaces[0]
        return math.hypot(*self.footprint) / 2 if self.footprint else (
            s.stop_radius if self.clear_aperture else s.aperture_radius)

    @property
    def diameter(self) -> float:
        return 2 * self.outer_radius

    @property
    def aperture(self) -> Aperture:
        s = self.surfaces[0]
        return s.aperture or Aperture("circle", (s.aperture_radius,))


@dataclass
class Variable:
    """A number the optimizer may change, as a shift from its value in the file."""
    of: tuple[str, ...]  # the source or element; several names move together
    vary: str  # x | y | z | along_axis | yaw_deg | pitch_deg
    lo: float  # allowed shift, mm or degrees
    hi: float


@dataclass
class Target:
    """What a beam should measure at a detector."""
    at: str
    measure: str
    target: tuple[float, ...]
    tolerance: float  # how close counts as met; errors are weighed in units of it
    source: str | None = None  # only the light of this source
    reference: str | None = None  # wavefront only: focus | plane


@dataclass
class Optimize:
    variables: list[Variable]
    targets: list[Target]
    avoid_collisions: bool = False
    objective: dict | None = None
    constraints: tuple[dict, ...] = ()


@dataclass
class Scene:
    name: str
    sources: list[Source]
    elements: list[Element]
    table: dict | None = None  # {'part': breadboard, 'corner': [x, y]}; table top is z = 0
    optimize: Optimize | None = None
    # Keep-outs and opaque fixtures: boxes {name, center, size, yaw_deg or axes} or built convex solids.
    obstacles: list[dict] = field(default_factory=list)
    # `fresnel: {ghost_order: N}`: the Fresnel reflections a ray may take and be traced as a ghost ray, where the
    # commands trace the scene (trace, view, the MCP trace). None leaves ghost tracing off.
    ghost_order: int | None = None
    # `children: {min_power: X}`: a split, a ghost reflection or a second diffraction order makes a new ray only where
    # it carries more than X times the power of the ray it comes from; None: not set (only rays of no power are not
    # made, trace.trace).
    min_child_power: float | None = None
    # `coupling: {model}`: how a coupling into a single-mode fibre is computed (wave.paraxial). 'paraxial' (the
    # default): each Gaussian source's beam along its chief ray, overlapped with the mode in closed form, times the
    # Marechal factor of the rays' higher-order wavefront error; no traced field. 'field': the traced field's overlap.
    # 'unread' (never from a scene file; without_couplings): a trace of the scene that reads no coupling, which then
    # traces no chief rays for one.
    coupling_model: str = "paraxial"
    cages: dict[str, list[str]] = field(default_factory=dict)
    cage_centers: dict[str, tuple[float, float]] = field(default_factory=dict)
    # An explicit replacement of all tracing blockers. An empty list disables every blocker.
    trace_blockers: list | None = field(default=None, repr=False, compare=False)
    # A copy made by scene.derive.Nominal.copy: the Nominal it was made from (its traced surfaces and the packing it
    # shares); None for a scene built from its data.
    nominal: Any = field(default=None, repr=False, compare=False)
    extra_blockers: list[Shape] = field(default_factory=list, repr=False, compare=False)
    # An optional scalar propagation measurement for the noninteractive report.
    physical_field: dict | None = None
    # Installed trials use the actuated nominal supports for blocking, collisions and export.
    hardware_reference: Scene | None = field(default=None, repr=False, compare=False)
    # Bench traces use reference geometry. Only studies apply the thermal block.
    has_thermal: bool = False

    def detector_direction(self, detector: str, direction: str) -> tuple[Element, str]:
        """Validate a measurement against the crossings this detector or monitor records."""
        el = next((e for e in self.elements if e.name == detector and e.type in ("detector", "monitor")), None)
        if el is None:
            raise SceneError(f"'{detector}' is not a detector or monitor. Choose one in this scene")
        surface = el.surfaces[0]
        recorded = "forward" if el.type == "detector" else surface.monitor_selection or surface.monitor_direction
        if direction not in ("forward", "backward", "both"):
            raise SceneError("direction must be forward, backward or both")
        if recorded != "both" and direction not in ("both", recorded):
            raise SceneError(f"'{detector}' records only {recorded} hits. Choose direction {recorded} or both")
        return el, recorded if direction == "both" else direction

    def with_direction(self, detector: str, direction: str, *, configure: bool = False) -> Scene:
        """Select a direction before assigning beamlets, retaining the scene's polarization decision.
        With configure=True, model a physically one-way readout for a scalar diffraction pupil."""
        el, effective = self.detector_direction(detector, direction)
        if el.type == "detector" or el.surfaces[0].monitor_direction == effective:
            return self
        surface = el.surfaces[0]
        selected = (replace(surface, monitor_direction=effective, monitor_selection=None) if configure
                    else replace(surface, monitor_selection=effective))
        monitor = replace(el, surfaces=[selected])
        return replace(self, elements=[monitor if e is el else e for e in self.elements], nominal=None)

    def without_couplings(self) -> Scene:
        """The scene for a trace that reads no fibre coupling (an optimizer whose targets measure none): a paraxial
        coupling's chief traces (wave.paraxial) are then not launched, and rays_traced does not count them."""
        return replace(self, coupling_model="unread") if self.paraxial_coupling else self

    @property
    def paraxial_coupling(self) -> bool:
        """Whether a fibre coupling here is the paraxial one (wave.paraxial): the scene asks for it (the default), has
        a fibre face and a Gaussian source, and no flat-top source whose field is traced (`diffraction`), which has no
        one Gaussian beam to stand for it."""
        return (self.coupling_model == "paraxial" and any(s.type == "gaussian" for s in self.sources)
                and not any(s.diffraction for s in self.sources)
                and any(e.mode_field is not None for e in self.elements))

    @property
    def surfaces(self) -> list[Surface]:
        return [s for e in self.elements for s in e.surfaces]

    @property
    def polarized(self) -> bool:
        """Whether polarization is traced: a source names its
        `polarization`, or an element acts on it (a polarizer, a waveplate, a Faraday rotator, a polarizing
        beamsplitter, a mirror, splitter or filter whose coating treats s and p apart: Surface.sp_coated). Otherwise
        light is unpolarized at every face and the trace is the one without polarization."""
        return traces_polarization(self.sources, self.surfaces)

    @property
    def traced_surfaces(self) -> list[Surface]:
        """What the tracer tests rays against: the optical surfaces, then the lens edges.
        Surface indices in a TraceResult refer to this list. Of a copy made by scene.derive, a DerivedSurfaces
        list that names its Nominal."""
        rows = self.surfaces + [e.edge for e in self.elements if e.edge is not None]
        if self.nominal is None:
            return rows
        out = DerivedSurfaces(rows)
        out.nominal = self.nominal
        return out


class DerivedSurfaces(list):
    """The traced surfaces of a copy made by scene.derive.Nominal.copy, naming the Nominal: packing
    (engine/packing.py) may start from the nominal's arrays, where every surface but its pose is the nominal's own
    (checked there, row by row, once a list: `verdict`)."""
    nominal: Any = None
    verdict: bool | None = None

def surface_sag(s: Surface, r: float) -> float:
    """Sag at radius r: of a cylinder, its profile at x = r (the most it reaches at that distance from the axis); of a
    toroid, the larger in size of its sags at (r, 0) and (0, r), its extremes on that circle (of a saddle, whose
    curves bend opposite ways, the smaller one is left out)."""
    if s.curvature_y is not None:
        return max(toroid_sag(s.curvature, s.curvature_y, r, 0.0, s.conic, s.asphere),
                   toroid_sag(s.curvature, s.curvature_y, 0.0, r, s.conic, s.asphere), key=abs)
    return sag(s.curvature, r, s.conic, s.asphere)


def surface_sag_xy(s: Surface, x: float, y: float) -> float:
    """Sag at the local point (x, y): a cylinder's depends on x alone; a toroid's is toroid_sag."""
    if s.curvature_y is not None:
        return toroid_sag(s.curvature, s.curvature_y, x, y, s.conic, s.asphere)
    return sag(s.curvature, abs(x) if s.cylinder else math.hypot(x, y), s.conic, s.asphere)
