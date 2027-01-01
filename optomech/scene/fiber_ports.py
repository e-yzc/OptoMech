"""Resolve an FC installation into a mechanical plate and a refracted optical port."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..parts import catalog
from ..parts.fiber import FiberEnd, mounted_fiber_end
from .elements import _build_element
from .model import Element, Scene, Source
from .values import SceneError, Vec, _axis, _check_keys, _number, _offset, _positive


@dataclass
class FiberPort:
    plate: Element
    part: str
    end: FiberEnd
    tip: Vec
    cable: dict | None

    @property
    def plate_axis(self) -> Vec:
        return self.plate.axis

    @property
    def position(self) -> Vec:
        return self.plate.position

    @property
    def mount(self) -> dict | None:
        return self.plate.mount

    def report(self) -> dict:
        return dict(part=self.part, fiber=self.end.part_number, stop_mm=self.position, tip_mm=self.tip,
                    plate_axis=self.plate_axis, ferrule_axis=self.end.axis, normal=self.end.normal,
                    launch_axis=self.end.launch_axis, facet_transmission=self.end.transmission,
                    **({"cable": self.cable["part"]} if self.cable else {}))


def _port(spec: dict, wavelengths: list[float], launch: bool) -> FiberPort:
    who = f"fibre port '{spec.get('name')}'"
    for k in ("part", "fiber", "name"):
        if not isinstance(spec.get(k), str):
            raise SceneError(f"{who}: expected '{k}' as text")
    config = spec["fiber_end"]
    if not isinstance(config, dict):
        raise SceneError(f"{who}: fiber_end must be a mapping")
    _check_keys(config, {"fiber_index", "angle_deg", "clock_deg", "tip_offset_mm"}, {"fiber_index"}, who)
    axis = _axis(spec, who)
    if launch:
        axis = (-axis[0], -axis[1], -axis[2])
    pn = spec["part"]
    plate = _build_element({**{k: spec[k] for k in ("name", "position", "part", "fiber", "base_deg", "mount")
                               if k in spec}, "axis": axis})
    angle = _number(config, "angle_deg", who, 0.)
    cable = spec.get("cable")
    offset = 0.
    try:
        adapter = catalog.load_part(pn, "fiber_mount")["mechanical"]
        end = mounted_fiber_end(spec["fiber"], pn, wavelengths[0], axis, fiber_index=_positive(config, "fiber_index", who),
                                angle_deg=angle, clock_deg=_number(config, "clock_deg", who, -90.))
        if "cable" in spec:
            if not isinstance(cable, dict) or not isinstance(cable.get("part"), str):
                raise SceneError(f"{who}: cable requires a part number")
            _check_keys(cable, {"part", "length_mm", "route_mm", "bend_radius_mm"}, {"part"}, who)
            record = catalog.load_part(cable["part"], "fiber_cable")
            mech, optical = record["mechanical"], record["optical"]
            if mech["connector"] != adapter["connector"] or mech["key_width"] > adapter["key_width"]:
                raise SceneError(f"{who}: incompatible cable connector or key")
            if optical["fiber"] != end.part_number or optical["polish_angle_deg"] != angle:
                raise SceneError(f"{who}: incompatible cable fiber or polish angle")
            lo, hi = optical["wavelength_range_nm"]
            if any(not lo <= nm <= hi for nm in wavelengths):
                raise SceneError(f"{who}: cable requires wavelengths between {lo} and {hi} nm")
            offset = -mech["tip_from_stop"]
    except (catalog.CatalogError, ValueError) as exc:
        raise SceneError(f"{who}: {exc}") from None
    tip = _offset(plate.position, end.axis, _number(config, "tip_offset_mm", who, offset))
    port = FiberPort(plate, pn, end, tip, cable)
    if cable:
        from ..mechanics.fiber import validate_cable

        validate_cable(port)
    return port


def fiber_source(spec: dict, defaults: dict) -> Source:
    from .build import _SOURCE_KEYS, _build_source, _part_numbers

    who = "FC source"
    _check_keys(spec, (_SOURCE_KEYS - {"body", "medium"}) | {"part", "fiber", "fiber_end", "mount", "base_deg", "cable"},
                {"wavelength_nm", "position"}, who)
    if spec.get("type") != "gaussian":
        raise SceneError("FC launch requires type: gaussian")
    port = _port(spec, [_positive(spec, "wavelength_nm", who)], True)
    if "mount" in spec:
        port.plate.mount = {**defaults, **_part_numbers(spec["mount"], who)}
    beam = {k: v for k, v in spec.items() if k in _SOURCE_KEYS - {"yaw_deg", "pitch_deg"}}
    beam.update(position=port.tip, axis=port.end.launch_axis, waist_diameter=port.end.waist_diameter_mm,
                polarization_basis="lp01")
    src = _build_source(beam)
    src.power *= port.end.transmission
    src.fiber_port = port
    return src


def fiber_receiver(spec: dict, sources: list[Source]) -> Element:
    port = _port(spec, [s.wavelength_nm for s in sources], False)
    sensor = {k: v for k, v in spec.items() if k not in ("yaw_deg", "pitch_deg", "fiber_end", "cable")}
    el = _build_element({**sensor, "position": port.tip, "axis": port.end.acceptance_axis})
    assert el.mode_field is not None
    el.mode_field = replace(el.mode_field, projection=port.end.waist_diameter_mm / port.end.mfd_mm)
    el.fiber_port = port
    return el


def hardware_scene(scene: Scene) -> Scene:
    """Plate poses for placement and CAD only. A spectral launch owns a single connector."""
    if not any(e.fiber_port for e in scene.elements) and not any(s.fiber_port for s in scene.sources):
        return scene
    plates = [replace(e.fiber_port.plate, mount=e.mount, mount_locks=e.mount_locks, fiber_port=e.fiber_port)
              if e.fiber_port else e for e in scene.elements]
    names = {e.name for e in plates}
    for s in scene.sources:
        if s.fiber_port and s.spectral_parent in (None, s.name) and s.name not in names:
            plates.append(replace(s.fiber_port.plate, fiber_port=s.fiber_port))
    return replace(scene, elements=plates)
