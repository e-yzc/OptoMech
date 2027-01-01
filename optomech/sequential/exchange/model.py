"""Sequential exchange. A surface owns the medium and distance following it."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace

from ...parts import materials
from ...parts.lensfile.lenses import glass_name
from ...scene.values import SceneError
from ..model import Lens, Prescription
from .dispersion import buchdahl_index
from .materials import glass_catalog, qualified_glass


@dataclass
class Face:
    radius: float = math.inf
    thickness: float = 0.0
    material: str | float | None = None
    semi_diameter: float | None = None
    stop: bool = False
    conic: float = 0.0
    asphere: list[float] = field(default_factory=list)  # A4, A6, ...
    comment: str = ""
    coating: str = ""
    a2: float = 0.0
    mirror: bool = False
    abbe: float | None = None
    transmittance: float | None = None
    reflectance: float | None = None
    coordinate_break: bool = False
    decenter_mm: list[float] = field(default_factory=lambda: [0.0, 0.0])
    tilt_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # With radius_y present, radius and conic specify the x meridian.
    radius_y: float | None = None
    conic_y: float = 0.0
    inner_radius: float = 0.0
    spider_vanes: int = 0
    spider_width: float = 0.0
    spider_offset_mm: list[float] = field(default_factory=lambda: [0.0, 0.0])

    @property
    def extended(self) -> bool:
        return self.radius_y is not None or self.inner_radius != 0 or self.spider_vanes != 0

    @property
    def transformed(self) -> bool:
        return any(self.decenter_mm) or any(self.tilt_deg)

    def index(self, wavelength_nm: float) -> float:
        """Index after transmission. Mirrors and coordinate breaks retain the incident index."""
        if self.material is None:
            return 1.0
        if self.abbe is not None:
            return buchdahl_index(float(self.material), self.abbe, wavelength_nm)
        if isinstance(self.material, str):
            name, known = glass_name(self.material)
            if not name or not known:
                raise SceneError(f"unknown glass {self.material}")
            bounds = materials.valid_range_um(name)
            if bounds and not bounds[0] <= wavelength_nm / 1000 <= bounds[1]:
                raise SceneError(f"{wavelength_nm} nm outside the dispersion range of {name}")
            return float(materials.refractive_index(name, wavelength_nm / 1000))
        return float(self.material)

    @property
    def catalog(self) -> str | None:
        return glass_catalog(self.material) if isinstance(self.material, str) else None


@dataclass
class System:
    name: str
    entrance_pupil_mm: float | None
    wavelengths_nm: list[float]
    surfaces: list[Face]
    primary: int = 1
    wavelength_weights: list[float] = field(default_factory=list)
    fields_deg: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0]])
    field_weights: list[float] = field(default_factory=list)
    aiming: str = "paraxial"
    optimize: dict | None = None
    image_fno: float | None = None
    aiming_reference: str = "stop"
    import_warnings: list[str] = field(default_factory=list, compare=False)
    tolerancing: dict | None = None

    def __post_init__(self):
        if self.aiming_reference not in ("stop", "marginal"):
            raise SceneError("aiming_reference must be stop or marginal")
        if not isinstance(self.import_warnings, list) or not all(isinstance(w, str) for w in self.import_warnings):
            raise SceneError("import_warnings must be a list of messages")
        if self.aiming not in ("paraxial", "iterative"):
            raise SceneError("aiming must be paraxial or iterative")
        if self.optimize is not None and not isinstance(self.optimize, dict):
            raise SceneError("surface optimize must be a mapping")
        self.wavelength_weights = self.wavelength_weights or [1.0] * len(self.wavelengths_nm)
        self.field_weights = self.field_weights or [1.0] * len(self.fields_deg)
        if type(self.primary) is not int or not 1 <= self.primary <= len(self.wavelengths_nm):
            raise SceneError("missing wavelengths or invalid primary wavelength index")
        if not self.fields_deg or any(len(f) != 2 for f in self.fields_deg):
            raise SceneError("expected angular fields [x, y] in degrees")
        for values, weights in ((self.fields_deg, self.field_weights), (self.wavelengths_nm, self.wavelength_weights)):
            if len(weights) != len(values) or any(w < 0 for w in weights) or not any(weights):
                raise SceneError("expected one nonnegative weight per entry and a positive total")
        numbers = [
            *self.wavelengths_nm,
            *self.wavelength_weights,
            *self.field_weights,
            *(v for pair in self.fields_deg for v in pair),
        ]
        if self.entrance_pupil_mm is not None:
            numbers.append(self.entrance_pupil_mm)
        if any(v <= 0 for v in self.wavelengths_nm) or (
            self.entrance_pupil_mm is not None and self.entrance_pupil_mm <= 0
        ):
            raise SceneError("wavelengths and entrance pupil must be positive")
        if len(self.surfaces) < 3 or sum(s.stop for s in self.surfaces) > 1:
            raise SceneError("expected object, optical surfaces, image and at most one stop")
        for i, s in enumerate(self.surfaces):
            if not isinstance(s.stop, bool) or not isinstance(s.asphere, list):
                raise SceneError(f"surface {i}: expected a boolean stop and a list of coefficients")
            if not isinstance(s.mirror, bool) or not isinstance(s.coordinate_break, bool):
                raise SceneError(f"surface {i}: mirror and coordinate_break must be booleans")
            if len(s.decenter_mm) != 2 or len(s.tilt_deg) != 3:
                raise SceneError(f"surface {i}: expected decenter_mm [x,y] and tilt_deg [x,y,z]")
            numbers.extend([*s.decenter_mm, *s.tilt_deg])
            if s.extended and (not i or s.coordinate_break):
                raise SceneError(f"surface {i}: object and coordinate breaks cannot carry biconics or masks")
            if s.radius_y is not None:
                if (isinstance(s.radius_y, bool) or s.radius_y == 0 or math.isnan(s.radius_y)
                        or s.a2 or s.asphere or i == len(self.surfaces) - 1):
                    raise SceneError(f"surface {i}: expected an interior biconic with nonzero radii and no polynomial")
            elif s.conic_y:
                raise SceneError(f"surface {i}: conic_y requires radius_y")
            if s.inner_radius < 0 or (s.inner_radius and (not s.semi_diameter or s.inner_radius >= s.semi_diameter)):
                raise SceneError(f"surface {i}: expected 0 <= inner_radius < semi_diameter")
            if (type(s.spider_vanes) is not int or not 0 <= s.spider_vanes <= 4096
                    or len(s.spider_offset_mm) != 2 or s.spider_width < 0
                    or bool(s.spider_vanes) != bool(s.spider_width)
                    or (not s.spider_vanes and any(s.spider_offset_mm))):
                raise SceneError(f"surface {i}: expected 1 to 4096 spider_vanes, positive spider_width and [x,y] offset")
            numbers.extend([s.conic_y, s.inner_radius, s.spider_width, *s.spider_offset_mm])
            if i == 0 and s.transformed:
                raise SceneError("surface 0: object transform is unsupported")
            if s.mirror or s.coordinate_break:
                if i in (0, len(self.surfaces) - 1) or s.material is not None:
                    raise SceneError(
                        f"surface {i}: only interior surfaces may reflect or break coordinates, retaining the incident medium"
                    )
            if s.coordinate_break and (
                s.stop
                or s.mirror
                or s.coating
                or s.semi_diameter
                or s.conic
                or s.asphere
                or s.a2
                or s.transmittance is not None
                or not math.isinf(s.radius)
            ):
                raise SceneError(f"surface {i}: coordinate break cannot carry optical parameters")
            if s.abbe is not None:
                if not isinstance(s.material, (float, int)) or s.material <= 1 or s.abbe <= 0:
                    raise SceneError(f"surface {i}: a model glass needs numeric material Nd > 1 and positive abbe Vd")
                numbers.append(s.abbe)
            t, r = s.transmittance, s.reflectance
            if t is not None or r is not None:
                if t is None or r is None or min(t, r) < 0 or t + r > 1 or s.coating:
                    raise SceneError(
                        f"surface {i}: supply nonnegative transmittance and reflectance totaling at most one without a coating name"
                    )
                numbers.extend([t, r])
            if (
                isinstance(s.radius, bool)
                or s.radius == 0
                or math.isnan(s.radius)
                or (s.semi_diameter is not None and s.semi_diameter <= 0)
            ):
                raise SceneError(f"surface {i}: invalid radius or aperture")
            if i or s.thickness != math.inf:
                numbers.append(s.thickness)
            numbers.extend([s.conic, s.a2, *s.asphere])
            if s.semi_diameter is not None:
                numbers.append(s.semi_diameter)
            if isinstance(s.material, str):
                if s.material.upper() in ("MIRROR", "REFL", "AIR"):
                    raise SceneError(f"surface {i}: use null for air or mirror: true for a mirror")
                if not re.fullmatch(r"[A-Za-z0-9_+.-]+", s.material):
                    raise SceneError(f"surface {i}: invalid glass name")
                if (qualified := qualified_glass(s.material)) is not None:
                    s.material = qualified
            elif s.material is not None:
                if s.material <= 0:
                    raise SceneError(f"surface {i}: invalid refractive index")
                numbers.append(s.material)
            if i in (0, len(self.surfaces) - 1) and s.stop:
                raise SceneError("object and image cannot be the aperture stop")
        if not all(not isinstance(n, bool) and math.isfinite(n) for n in numbers):
            raise SceneError("nonfinite prescription value")
        for value in [self.name, *(v for s in self.surfaces for v in (s.comment, s.coating))]:
            if not isinstance(value, str) or not value.isprintable():
                raise SceneError("expected single-line prescription text")
        if self.image_fno is not None:
            from ..surface_paraxial import focal

            if (type(self.image_fno) not in (int, float) or not math.isfinite(self.image_fno)
                    or self.image_fno <= 0):
                raise SceneError("imageFNO must be finite and positive")
            if any(s.transformed or s.coordinate_break or s.radius_y is not None for s in self.surfaces):
                raise SceneError("imageFNO requires a centered, rotationally symmetric system")
            wave = self.wavelengths_nm[self.primary - 1]
            self.entrance_pupil_mm = abs(focal(self, "effective_focal_length_mm", wave)) / self.image_fno
            if not math.isfinite(self.entrance_pupil_mm) or not self.entrance_pupil_mm > 0:
                raise SceneError("imageFNO produced an invalid entrance pupil")
        if self.optimize is not None:
            from ..surface_optimize import validate

            self.require_basic_faces("surface optimization")
            validate(self)

    def require_basic_faces(self, operation: str) -> None:
        for i, face in enumerate(self.surfaces):
            if face.extended:
                raise SceneError(f"surface {i}: {operation} does not support biconics, annuli or spider vanes")

    def configured(self, overrides: dict) -> System:
        """Apply independent per-surface changes, e.g. {2: {"thickness": 12}}."""
        if not isinstance(overrides, dict):
            raise SceneError("surface overrides must map surface numbers to settings")
        copied = deepcopy(self)
        seen = set()
        for key, changes in overrides.items():
            if type(key) not in (int, str) or not re.fullmatch(r"0|[1-9][0-9]*", str(key)) or len(str(key)) > 16:
                raise SceneError(f"invalid surface number {key!r}")
            i = int(key)
            if i >= len(self.surfaces) or i in seen:
                raise SceneError(f"duplicate or nonexistent surface {i}")
            seen.add(i)
            if not isinstance(changes, dict) or not changes or {"mirror", "coordinate_break"} & changes.keys():
                raise SceneError(f"surface {i}: specify settings without changing the surface type")
            try:
                copied.surfaces[i] = replace(copied.surfaces[i], **deepcopy(changes))
            except TypeError as exc:
                raise SceneError(f"surface {i}: {exc}") from None
        try:
            return replace(copied)
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise SceneError(f"invalid configuration: {exc}") from None

    def frames(self):
        """(origin, local-to-world rotation) for each row except object, including breaks.

        Local z is the nominal propagation axis. A break changes the downstream
        frame. An optical face's own decenter and tilt affect that face only.
        """
        import numpy as np

        origin, axes = np.zeros(3), np.eye(3)
        for s in self.surfaces[1:]:
            a, b, c = map(math.radians, s.tilt_deg)
            ca, cb, cc = map(math.cos, (a, b, c))
            sa, sb, sc = map(math.sin, (a, b, c))
            rotation = axes @ np.array(
                [
                    [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
                    [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
                    [-sb, cb * sa, cb * ca],
                ]
            )
            vertex = origin + axes[:, :2] @ s.decenter_mm
            yield vertex, rotation
            if s.coordinate_break:
                origin, axes = vertex, rotation
            origin = origin + axes[:, 2] * s.thickness

    def absolute_faces(self) -> list[Face]:
        """Fold persistent coordinate breaks into per-surface placements in a common frame."""
        if not any(s.coordinate_break for s in self.surfaces):
            return self.surfaces
        faces = [self.surfaces[0]]
        z = -faces[0].thickness
        for face, (xyz, r) in zip(self.surfaces[1:], self.frames(), strict=True):
            if face.coordinate_break:
                continue
            # XYZ Euler angles for Rz @ Ry @ Rx, including the pole where roll and yaw coincide.
            cb = math.hypot(r[0, 0], r[1, 0])
            b = math.atan2(-r[2, 0], cb)
            if cb > 1e-14:
                a, c = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
            else:
                a, c = math.atan2(-r[1, 2], r[1, 1]), 0.0
            faces[-1] = replace(faces[-1], thickness=float(xyz[2] - z))
            faces.append(replace(face, decenter_mm=xyz[:2].tolist(), tilt_deg=list(map(math.degrees, (a, b, c)))))
            z = xyz[2]
        return faces

    def data(self):
        data = {"kind": "sequential-surfaces", **asdict(self)}
        for row in data["surfaces"]:
            if row["radius_y"] is None:
                del row["radius_y"], row["conic_y"]
            if not row["inner_radius"]:
                del row["inner_radius"]
            if not row["spider_vanes"]:
                del row["spider_vanes"], row["spider_width"], row["spider_offset_mm"]
        if self.aiming == "paraxial":
            del data["aiming"]
        if self.image_fno is None:
            del data["image_fno"]
        if self.aiming_reference == "stop":
            del data["aiming_reference"]
        if self.tolerancing is None:
            del data["tolerancing"]
        if not self.import_warnings:
            del data["import_warnings"]
        if self.optimize is None:
            del data["optimize"]
        return data

    @classmethod
    def from_native(cls, spec: Prescription):
        if spec._barrel_inputs:
            raise SceneError("surface conversion cannot preserve barrel constraints, use sequential gap_after variables")
        surfaces = [Face(thickness=math.inf)]
        for i, lens in enumerate(spec.lenses):
            surfaces.extend(
                [
                    Face(
                        lens.r1,
                        lens.thickness,
                        lens.material,
                        lens.diameter / 2,
                        i == 0,
                        lens.conic1,
                        list(lens.asphere1),
                        lens.name,
                    ),
                    Face(lens.r2, lens.gap_after, None, lens.diameter / 2, False, lens.conic2, list(lens.asphere2)),
                ]
            )
        return cls(spec.name, spec.entrance_pupil_mm, list(spec.wavelengths_nm), [*surfaces, Face()],
                   fields_deg=[list(f) for f in spec.fields_deg] or [[0., 0.]],
                   field_weights=list(spec.field_weights))

    def native(self) -> Prescription:
        """Convert to the restricted singlet YAML representation."""
        self.require_basic_faces("singlet YAML")
        if self.image_fno is not None:
            raise SceneError("singlet YAML cannot preserve imageFNO")
        if self.aiming != "paraxial" or self.aiming_reference != "stop" or self.optimize is not None:
            raise SceneError("singlet YAML cannot represent surface aiming or optimization settings")
        obj, *faces, image = self.surfaces
        if obj != Face(thickness=math.inf) or image != Face():
            raise SceneError("singlet YAML needs a plane object at infinity and a plain image plane")
        if not self.entrance_pupil_mm:
            raise SceneError("singlet YAML needs an entrance pupil diameter")
        if self.primary != 1 or any(w != 1 for w in self.wavelength_weights):
            raise SceneError("singlet YAML needs unit wavelength weights and first wavelength primary")
        if any(
            s.mirror or s.coordinate_break or s.transformed or s.abbe is not None or s.transmittance is not None
            for s in faces
        ):
            raise SceneError("singlet YAML cannot represent mirrors, transforms, model glasses or coatings")
        if any(s.a2 for s in faces):
            raise SceneError("singlet YAML cannot represent an A2 term")
        if len(faces) % 2 or not faces[0].stop or any(s.coating for s in faces):
            raise SceneError("singlet YAML needs uncoated singlets with the stop on the first face")
        lenses = []
        for i in range(0, len(faces), 2):
            a, b = faces[i : i + 2]
            if not a.material or b.material or not a.semi_diameter or a.semi_diameter != b.semi_diameter:
                raise SceneError(f"surface {i + 1}: expected air-spaced singlet with equal face apertures")
            material = a.material
            if isinstance(material, str):
                mapped, known = glass_name(material)
                if not mapped or not known:
                    raise SceneError(f"unknown glass {material}")
                material = mapped
            lenses.append(
                Lens(
                    a.comment or f"lens_{i // 2 + 1}",
                    a.radius,
                    b.radius,
                    a.thickness,
                    2 * a.semi_diameter,
                    material,
                    b.thickness,
                    a.conic,
                    b.conic,
                    tuple(a.asphere),
                    tuple(b.asphere),
                )
            )
        axial = self.fields_deg == [[0., 0.]] and self.field_weights == [1.]
        return Prescription(self.name, tuple(lenses), tuple(self.wavelengths_nm), self.entrance_pupil_mm,
                            fields_deg=() if axial else tuple((x, y) for x, y in self.fields_deg),
                            field_weights=() if axial else tuple(self.field_weights))
